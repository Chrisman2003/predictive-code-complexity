import gc
import hashlib
import json
import os
import random
import re
import shutil
from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import cycle
import numpy as np
import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from src.pipelines.transformer_pipeline.analytics.plotting import plot_ablation_mae
from src.pipelines.transformer_pipeline.analytics.reporting import write_ablation_json, write_ablation_table
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.inference.predictor import TransformerPredictor, predict
from src.pipelines.transformer_pipeline.models.checkpoint import load_resume_config
from src.pipelines.transformer_pipeline.training.distributed import broadcast_object
from src.pipelines.transformer_pipeline.training.trainer import TransformerTrainer
from src.pipelines.transformer_pipeline.training.tuner import find_resume_checkpoint
from src.pipelines.transformer_pipeline.validation.config import AblationConfig
from src.validation.metrics import bootstrap_interval, compute_metrics, t_interval


TEXT_ABLATIONS = {
    "title_only": "Description removed",
    "description_only": "Title removed",
    "no_code": "Code blocks, logs and inline code removed",
    "shuffled_words": "Word order randomized",
    "mismatched_stories": "Each story replaced by another one (no usable input)",
}
RANDOM_ABLATIONS = ("shuffled_words", "mismatched_stories")
CODE_MARKUP = re.compile(r"\{(code|noformat)[^}]*\}.*?\{\1\}|\{\{.*?\}\}|```.*?```|`[^`\n]+`", re.DOTALL) # Jira and Markdown


def ablate_text(stories, name, rng):
    """Removes one kind of information from every story.

    Stories that would become empty stay unchanged, e.g. issues that consist only of a title.

    Args:
        stories: List of story texts formatted as title, blank line, description.
        name: Key of TEXT_ABLATIONS.
        rng: Seeded random generator used by the random edits.

    Returns:
        List of edited story texts in the same order.
    """
    if name == "mismatched_stories":
        return rng.sample(stories, len(stories))

    edited = []
    for story in stories:
        if name == "title_only":
            text = story.split("\n\n", 1)[0]
        elif name == "description_only":
            text = story.split("\n\n", 1)[-1]
        elif name == "no_code":
            text = CODE_MARKUP.sub(" ", story)
        elif name == "shuffled_words":
            words = story.split()
            text = " ".join(rng.sample(words, len(words)))
        else:
            raise ValueError(f"Unsupported text ablation: {name}")
        edited.append(text if text.strip() else story)
    return edited


@contextmanager
def ablate_component(model, name, block=None):
    """Temporarily disables one component of a trained model and restores it afterwards.

    Args:
        model: Trained TransformerArchitecture.
        name: 'uniform_pooling' (all tokens weigh the same), 'no_adapters' (pretrained backbone without LoRA) or 'skip_blocks' (one transformer block passes its input through).
        block: Transformer block to bypass, only used by 'skip_blocks'.
    """
    if name == "uniform_pooling":
        strategy = model.pooler.strategy
        model.pooler.strategy = "mean"
        yield
        model.pooler.strategy = strategy
    elif name == "no_adapters":
        adapters = [m for m in model.modules() if isinstance(m, BaseTunerLayer)]
        for module in adapters:
            module.enable_adapters(False)
        yield
        for module in adapters:
            module.enable_adapters(True)
    elif name == "skip_blocks":
        def pass_through(module, args, kwargs, output):
            hidden = args[0] if args else kwargs["hidden_states"]
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        handle = block.register_forward_hook(pass_through, with_kwargs=True)
        yield
        handle.remove()
    else:
        raise ValueError(f"Unsupported component ablation: {name}")


def summarize_runs(name, description, runs, baseline_runs):
    """Averages the runs of one ablation and compares them with the baseline.

    The MAE difference gets a 95% confidence interval. Retrained runs differ by their seed, so it covers the
    seeds. Runs of one trained model provide the error of every story, so it covers the choice of stories.

    Args:
        name: Ablation name.
        description: Short explanation of what was changed.
        runs: List of dictionaries with 'validation' and 'test' metrics, one per seed.
        baseline_runs: Baseline runs in the same seed order, or a single run that is compared with every run.

    Returns:
        Dictionary with averaged metrics per split, the MAE difference to the baseline (positive = worse than the baseline) and the resulting contribution.
    """
    row = {"name": name, "description": description, "n_runs": len(runs)}
    for split in ("validation", "test"):
        maes = [run[split]["mae"] for run in runs]
        deltas = [mae - base[split]["mae"] for mae, base in zip(maes, cycle(baseline_runs))] # Paired by seed
        baseline_mae = np.mean([base[split]["mae"] for base in baseline_runs])
        if "errors" in runs[0][split]:
            story_deltas = np.mean([run[split]["errors"] for run in runs], axis=0) - baseline_runs[0][split]["errors"]
            interval = bootstrap_interval(np.mean, story_deltas)
        else:
            interval = t_interval(deltas)
        row[split] = {
            **{key: float(np.mean([run[split][key] for run in runs])) for key in runs[0][split] if key not in ("mae_ci", "errors")},
            "mae_std": float(np.std(maes, ddof=1 if len(runs) > 1 else 0)), # Sample standard deviation; 0.0 for a single run
            "mae_per_run": maes,
            "delta_mae": float(np.mean(deltas)),
            "delta_mae_ci": interval,
            "delta_mae_pct": float(100.0 * np.mean(deltas) / baseline_mae),
        }

    interval = row["test"]["delta_mae_ci"]
    if interval == [0.0, 0.0]:
        row["contribution"] = "none"
    elif interval is None or interval[0] <= 0.0 <= interval[1]:
        row["contribution"] = "unclear"
    else:
        row["contribution"] = "helps" if interval[0] > 0.0 else "hurts"
    return row


class TrainingAblator:
    """Retrains a tuned configuration with one design choice changed at a time.

    Answers whether a design choice helps the model learn better. The baseline is retrained with the
    same seeds, so both sides of every comparison differ only in the ablated component. Finished runs are
    stored in the summary file and reused, and an interrupted run continues from its last epoch.
    """
    def __init__(self, model_cfg, train_cfg, ablation_cfg, train_data, val_data, test_data, output_dir, source_weights, dist_cfg, dist_ctx):
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.ablation_cfg = ablation_cfg
        self.val_data = val_data
        self.test_data = test_data
        self.output_dir = output_dir
        self.source_weights = source_weights
        self.dist_cfg = dist_cfg
        self.dist_ctx = dist_ctx
        self.tokenizer = build_tokenizer(model_cfg.model_name)
        self.train_ds = make_dataset(*train_data, model_cfg, tokenizer=self.tokenizer)
        self.val_ds = make_dataset(*val_data, model_cfg, tokenizer=self.tokenizer)
        self.data_id = hashlib.sha256(json.dumps([train_data, val_data, test_data]).encode()).hexdigest()[:12]
        self.work_dir = os.path.join(output_dir, f"unfinished_run_{self.data_id}") # Deleted after every run
        self.completed_runs = {}

    def _has_effect(self, overrides):
        """Checks whether an ablation changes anything for the baseline configuration.

        Args:
            overrides: Dictionary of replaced TrainingConfig values.

        Returns:
            False if the values equal the baseline's or belong to a feature the baseline does not use.
        """
        cfg = self.train_cfg
        for key, value in overrides.items():
            if value == getattr(cfg, key):
                continue
            if key in ("target_transform", "regression_loss") and cfg.head_type != "regression":
                continue
            if key in ("llrd_factor", "freeze_epochs") and cfg.fine_tune == "fullfreeze":
                continue
            return True
        return False

    def _run_id(self, model_cfg, train_cfg):
        """Identifies a run by everything that influences its result, so only identical runs are reused.

        Args:
            model_cfg: Model configuration including the seed.
            train_cfg: Training configuration of the run.

        Returns:
            Short hexadecimal hash.
        """
        model = {k: v for k, v in asdict(model_cfg).items() if k not in ("run_dir", "resume_path")}
        identity = [model, asdict(train_cfg), self.data_id, self.dist_ctx.strategy, self.dist_ctx.world_size]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]

    def _train_and_score(self, model_cfg, train_cfg):
        """Trains one configuration and evaluates its best epoch on the validation and test set.

        Args:
            model_cfg: Model configuration including the seed.
            train_cfg: Training configuration of the run.

        Returns:
            Dictionary with the seed, best epoch, and 'validation' and 'test' metrics.
        """
        is_main = self.dist_ctx.is_main
        model_cfg.resume_path = broadcast_object(find_resume_checkpoint(model_cfg, train_cfg) if is_main else None, self.dist_ctx)
        model, metrics = TransformerTrainer.run_training(
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            train_ds=self.train_ds,
            val_ds=self.val_ds,
            dist_cfg=self.dist_cfg,
            dist_ctx=self.dist_ctx,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

        run = None
        if is_main:
            best_path = os.path.join(self.work_dir, "checkpoints", "best_model.pt")
            predictor = TransformerPredictor.from_checkpoint(best_path, device=self.dist_ctx.device, tokenizer=self.tokenizer)
            run = {
                "seed": model_cfg.seed,
                "best_epoch": metrics["best_epoch"],
                "validation": predictor.evaluate(*self.val_data),
                "test": predictor.evaluate(*self.test_data),
            }
            del predictor
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(self.work_dir)
        return broadcast_object(run, self.dist_ctx)

    def _save_progress(self, rows):
        """Writes all results so far, so an interrupted ablation can be continued."""
        if self.dist_ctx.is_main:
            write_ablation_json(self.output_dir, "training", self.source_weights, self.model_cfg, self.train_cfg, rows, self.completed_runs)

    def run(self):
        """Trains the baseline and every applicable ablation with all configured seeds.

        Returns:
            List of summary rows, starting with the baseline.
        """
        summary_path = os.path.join(self.output_dir, "ablation_summary.json")
        if self.dist_ctx.is_main and os.path.exists(summary_path):
            with open(summary_path, encoding="utf-8") as f:
                self.completed_runs = json.load(f)["completed_runs"]
        self.completed_runs = broadcast_object(self.completed_runs, self.dist_ctx)

        variants = {"baseline": {}}
        for name, overrides in self.ablation_cfg.training.items():
            if self._has_effect(overrides):
                variants[name] = overrides
            elif self.dist_ctx.is_main:
                print(f"[*] Skipping '{name}': no effect on this configuration.")

        rows, baseline_runs = [], []
        for name, overrides in variants.items():
            train_cfg = replace(self.train_cfg, **overrides)
            runs = []
            for seed in range(self.ablation_cfg.num_seeds):
                model_cfg = replace(self.model_cfg, seed=seed, run_dir=self.work_dir, resume_path=None)
                run_id = self._run_id(model_cfg, train_cfg)
                reused = run_id in self.completed_runs
                if self.dist_ctx.is_main:
                    print(f"--- Training Ablation | {name} | seed={seed} | {'reusing finished run' if reused else 'training'} ---")
                if not reused:
                    self.completed_runs[run_id] = self._train_and_score(model_cfg, train_cfg)
                    self._save_progress(rows)
                runs.append(self.completed_runs[run_id])
            if name == "baseline":
                baseline_runs = runs
            changes = [f"{key}: {getattr(self.train_cfg, key)} -> {value}" for key, value in overrides.items()]
            rows.append({**summarize_runs(name, ", ".join(changes) or "Unchanged configuration", runs, baseline_runs), "config": overrides})
            self._save_progress(rows)
        return rows


class InferenceAblator:
    """Evaluates one trained model with a single input or component removed at a time.

    Answers whether the trained model relies on that input or component. Nothing is retrained.
    """
    def __init__(self, predictor, ablation_cfg, val_data, test_data):
        self.predictor = predictor
        self.model = predictor.model
        self.ablation_cfg = ablation_cfg
        self.data = {"validation": val_data, "test": test_data}

    def _score(self, text_ablation=None, seed=0, max_length=None):
        """Evaluates the model on the validation and test set, optionally with edited inputs.

        Args:
            text_ablation: Optional key of TEXT_ABLATIONS applied to every story.
            seed: Seed of the random edits.
            max_length: Optional shorter token limit.

        Returns:
            Dictionary with 'validation' and 'test' metrics, including the absolute error of every story.
        """
        model_cfg = replace(self.predictor.model_cfg, max_length=max_length or self.predictor.max_length)
        run = {}
        for split, (stories, points) in self.data.items():
            if text_ablation:
                stories = ablate_text(stories, text_ablation, random.Random(seed))
            preds = predict(self.model, stories, model_cfg, tokenizer=self.predictor.tokenizer)
            run[split] = {**compute_metrics(points, preds), "errors": np.abs(np.subtract(points, preds))}
        return run

    def _run_ablation(self, name):
        """Evaluates one configured ablation.

        Args:
            name: Entry of AblationConfig.inference.

        Returns:
            List of (name, description, runs) tuples: one per transformer block for 'skip_blocks', otherwise one.
            Empty if the model does not have the component.
        """
        if name in TEXT_ABLATIONS:
            seeds = range(self.ablation_cfg.num_seeds if name in RANDOM_ABLATIONS else 1)
            stories = self.data["test"][0]
            changed = sum(a != b for a, b in zip(stories, ablate_text(stories, name, random.Random(0)))) / len(stories)
            description = f"{TEXT_ABLATIONS[name]} ({changed:.0%} of test stories changed)"
            return [(name, description, [self._score(name, seed) for seed in seeds])]

        if name == "short_context":
            limit = self.ablation_cfg.short_context_tokens
            if limit >= self.predictor.max_length:
                return []
            return [(name, f"Only the first {limit} instead of {self.predictor.max_length} tokens", [self._score(max_length=limit)])]

        if name == "skip_blocks":
            results = []
            for i, block in enumerate(self.model._get_blocks()):
                with ablate_component(self.model, name, block):
                    results.append((f"skip_block_{i + 1}", f"Transformer block {i + 1} bypassed", [self._score()]))
            return results

        if name == "uniform_pooling" and self.model.pooling not in ("self-attentive", "qformer"):
            return []
        if name == "no_adapters" and not self.model.uses_adapters:
            return []
        description = {"uniform_pooling": "Learned pooling replaced by the token average", "no_adapters": "LoRA adapters disabled"}[name]
        with ablate_component(self.model, name):
            return [(name, description, [self._score()])]

    def run(self):
        """Evaluates the unmodified model and every applicable ablation.

        Returns:
            List of summary rows, starting with the baseline.
        """
        print("--- Inference Ablation | baseline ---")
        baseline_runs = [self._score()]
        rows = [summarize_runs("baseline", "Unmodified model", baseline_runs, baseline_runs)]
        for name in self.ablation_cfg.inference:
            results = self._run_ablation(name)
            print(f"--- Inference Ablation | {name}{'' if results else ' | skipped: not part of this model'} ---")
            rows.extend(summarize_runs(*result, baseline_runs) for result in results)
        return rows


def run_ablation(mode, weights_path, val_data, test_data, train_data=None, ablation_cfg=None, run_dir=None, dist_cfg=None, dist_ctx=None):
    """Runs a training or inference ablation and writes the summary, table and plot.

    Args:
        mode: 'training' (retrain without a component) or 'inference' (remove it from the trained model).
        weights_path: Trained checkpoint supplying the baseline configuration and, for inference, the weights.
        val_data: Tuple of (stories, points) for validation.
        test_data: Tuple of (stories, points) for testing.
        train_data: Tuple of (stories, points) for training, only used by mode 'training'.
        ablation_cfg: Optional ablation configuration.
        run_dir: Optional root directory of the results. Defaults to the run directory of the checkpoint.
        dist_cfg: Distributed training configuration, only used by mode 'training'.
        dist_ctx: Active distributed context, only used by mode 'training'.

    Returns:
        Tuple of (output directory, summary rows sorted by their test MAE difference with the baseline first).
    """
    ablation_cfg = ablation_cfg if ablation_cfg is not None else AblationConfig()
    if run_dir is None:
        parent = os.path.dirname(os.path.abspath(weights_path))
        run_dir = os.path.dirname(parent) if os.path.basename(parent) == "checkpoints" else parent
    output_dir = os.path.join(run_dir, "ablation", mode)

    if mode == "training":
        saved_model_cfg, saved_train_cfg = load_resume_config(weights_path)
        model_cfg, train_cfg = ModelConfig(**saved_model_cfg), TrainingConfig(**saved_train_cfg)
        ablator = TrainingAblator(model_cfg, train_cfg, ablation_cfg, train_data, val_data, test_data, output_dir, weights_path, dist_cfg, dist_ctx)
        rows = ablator.run()
    else:
        predictor = TransformerPredictor.from_checkpoint(weights_path)
        rows = InferenceAblator(predictor, ablation_cfg, val_data, test_data).run()
        write_ablation_json(output_dir, mode, weights_path, predictor.model_cfg, predictor.train_cfg, rows)

    rows = [rows[0]] + sorted(rows[1:], key=lambda row: row["test"]["delta_mae"], reverse=True)
    if dist_ctx is None or dist_ctx.is_main:
        write_ablation_table(output_dir, mode, weights_path, rows)
        plot_ablation_mae(rows, mode, os.path.join(output_dir, "plots", "ablation_mae.png"))
    return output_dir, rows
