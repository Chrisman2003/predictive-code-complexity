import gc
import glob
import hashlib
import json
import math
import os
from dataclasses import asdict, replace
import optuna
import torch
from src.pipelines.transformer_pipeline.analytics.reporting import default_run_dir
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.models.checkpoint import load_resume_config
from src.pipelines.transformer_pipeline.training.trainer import TransformerTrainer, fit
from src.pipelines.transformer_pipeline.training.distributed import broadcast_object


class HyperparameterTuner:
    """Optuna-backed hyperparameter tuner supporting TPE and exhaustive Grid Search.

    Supports optional median pruning between epochs and multi-GPU trial synchronization. Every
    study is stored in a SQLite database, so interrupted tuning can always be resumed. The database is kept until cleanup() is called, so a crash
    during the final training does not discard the finished trials.
    """
    def __init__(
        self,
        train_dataset,
        val_dataset,
        base_model_cfg,
        base_train_cfg,
        tuning_space,
        pretrained=True,
        model_config=None,
        dist_cfg=None,
        dist_ctx=None,
    ):
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.base_model_cfg = base_model_cfg
        self.base_train_cfg = base_train_cfg
        self.tuning_space = tuning_space # Injected Search Space
        self.pretrained = pretrained
        self.model_config = model_config
        self.dist_cfg = dist_cfg
        self.dist_ctx = dist_ctx
        self.output_dir = self.tuning_space.tuning_dir or self.base_model_cfg.run_dir or os.path.join("results", "tuning")
        self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        self.storage, self.sqlite_path = None, None # Set on the coordinator rank

    def _suggest_params(self, trial, search_space):
        """Samples one hyperparameter configuration for the given Optuna trial.

        TPE draws from the full continuous and discrete ranges, while Grid Search picks from their
        finite grid values. TPE skips the head width when the sampled head has no hidden layers.

        Args:
            trial: Active Optuna trial instance proposing hyperparameters.
            search_space: Dictionary mapping parameter names to FloatRange, IntRange or Choices.

        Returns:
            Dictionary mapping each hyperparameter name to its sampled value.
        """
        sampled = {}
        for key, dimension in search_space.items():
            if self.tuning_space.sampler == "grid":
                sampled[key] = trial.suggest_categorical(key, dimension.grid_values())
            elif key != "mlp_head_width" or sampled["mlp_head_depth"] > 0:
                sampled[key] = dimension.suggest(trial, key)
        return sampled

    def _study_fingerprint(self, search_space):
        """Identifies a study by everything that influences its trial results.

        Prevents an interrupted study from being continued with different settings or data. The
        trial budget is left out on purpose, so a study can be extended by raising n_trials.

        Args:
            search_space: Dictionary mapping active parameter names to FloatRange, IntRange or Choices.

        Returns:
            Short hexadecimal hash used in the database filename.
        """
        ignored = {"run_dir", "resume_path", "epochs", "patience", *search_space} # Paths and values replaced in every trial
        configs = {**asdict(self.base_model_cfg), **asdict(self.base_train_cfg)}
        space = self.tuning_space
        identity = [
            "val_mae_points", # Objective: scores of studies ranked by another metric are not comparable
            {k: v for k, v in configs.items() if k not in ignored},
            search_space,
            [space.sampler, space.tune_epochs, space.tune_patience, space.use_pruner],
            [[list(ds.user_stories), list(ds.story_points)] for ds in (self.train_dataset, self.val_dataset)],
        ]
        return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def _build_study(self, search_space, current_seed):
        """Creates or reloads the SQLite-backed Optuna study with the configured sampler and pruner.

        Marks any leftover running trials from an interrupted
        process as failed and re-queues interrupted grid points so no combination is skipped.

        Args:
            search_space: Dictionary mapping active parameter names to FloatRange, IntRange or Choices.
            current_seed: Deterministic seed for sampler initialization.

        Returns:
            Tuple of (study, storage, sqlite_path).

        Raises:
            ValueError: If the configured sampler name is not 'tpe' or 'grid'.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler_name = self.tuning_space.sampler
        if sampler_name == "tpe":
            sampler = optuna.samplers.TPESampler(seed=current_seed)
        elif sampler_name == "grid":
            grid = {key: dimension.grid_values() for key, dimension in search_space.items()}
            sampler = optuna.samplers.GridSampler(grid, seed=current_seed)
        else:
            raise ValueError(f"Unsupported tuner sampler: {sampler_name}")

        if self.tuning_space.use_pruner:
            pruner = optuna.pruners.MedianPruner()
        else:
            pruner = optuna.pruners.NopPruner()

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        db_filename = f"{self.tuning_space.study_name}_{self._study_fingerprint(search_space)}.db"
        sqlite_path = os.path.join(self.checkpoints_dir, db_filename)
        storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.abspath(sqlite_path)}")
        study = optuna.create_study(
            study_name=self.tuning_space.study_name,
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            storage=storage,
            load_if_exists=True,
        )

        for stale in study.trials:
            if stale.state == optuna.trial.TrialState.RUNNING:
                study.tell(stale.number, state=optuna.trial.TrialState.FAIL)

        if sampler_name == "tpe" and study.trials:
            study.sampler = optuna.samplers.TPESampler(seed=current_seed + len(study.trials)) # Avoid replaying startup samples after resume

        if sampler_name == "grid":
            finished_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            completed_keys = {
                tuple(sorted(t.params.items()))
                for t in study.trials
                if t.state in finished_states
            }
            queued_keys = set()
            for t in study.trials:
                if t.state == optuna.trial.TrialState.FAIL and set(t.params.keys()) == set(search_space.keys()):
                    key = tuple(sorted(t.params.items()))
                    if key not in completed_keys and key not in queued_keys:
                        study.enqueue_trial(dict(t.params)) # Re-queue interrupted grid point so it is not skipped
                        queued_keys.add(key)

        return study, storage, sqlite_path

    def cleanup(self):
        """Removes the temporary SQLite database once the final training has finished.

        Does nothing on worker ranks.
        """
        storage, sqlite_path = self.storage, self.sqlite_path
        if storage is not None and hasattr(storage, "engine"):
            storage.engine.dispose()
        if not sqlite_path:
            return
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = f"{sqlite_path}{suffix}"
            if os.path.exists(candidate):
                os.remove(candidate)
        print(f"[*] Cleaned up temporary Optuna SQLite DB: {sqlite_path}")

    def _write_summary(self, study, current_seed):
        """Writes a JSON summary containing study metadata, best parameters, and all trial results.

        Args:
            study: Completed Optuna study instance.
            current_seed: Deterministic seed used for the tuning run.
        """
        summary_path = os.path.join(self.output_dir, "tuning_summary.json")
        trials_data = [
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": dict(t.params),
            }
            for t in study.trials
        ]
        n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
        summary = {
            "study_name": self.tuning_space.study_name,
            "sampler": self.tuning_space.sampler,
            "use_pruner": self.tuning_space.use_pruner,
            "seed": current_seed,
            "fine_tune": self.base_train_cfg.fine_tune,
            "n_trials_total": len(study.trials),
            "n_complete": n_complete,
            "n_pruned": n_pruned,
            "best_trial_number": study.best_trial.number,
            "best_val_mae": float(study.best_value),
            "best_config": dict(study.best_params),
            "trials": trials_data,
        }
        os.makedirs(self.output_dir, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[*] Saved tuning summary to {summary_path}")

    def _run_worker_loop(self, current_seed):
        """Executes trial evaluations broadcast from the coordinator rank until tuning completes.

        Args:
            current_seed: Deterministic seed shared across all distributed ranks.

        Returns:
            Dictionary containing the winning configuration and best validation MAE.

        Raises:
            RuntimeError: If the coordinator rank aborts the tuning run.
        """
        while True:
            action, trial_num, payload = broadcast_object(None, self.dist_ctx, src=0)
            if action == "DONE":
                return payload
            if action == "ABORT":
                raise RuntimeError("Optuna tuning aborted on rank 0.")

            def worker_epoch_callback(epoch, val_mae):
                prune = broadcast_object(False, self.dist_ctx, src=0)
                if prune:
                    raise optuna.TrialPruned()

            try:
                self._evaluate_config(
                    payload,
                    f"trial_{trial_num}",
                    current_seed,
                    epoch_callback=worker_epoch_callback,
                )
            except optuna.TrialPruned:
                continue

    def execute_tuning(self, current_seed=0):
        """Runs Optuna hyperparameter optimization and returns the winning configuration.

        Dispatches worker ranks into a synchronized evaluation loop under distributed training.
        Preserves the SQLite database so interrupted tuning can resume and a crash during the
        final training does not repeat any trials; cleanup() deletes it afterwards.

        Args:
            current_seed: Deterministic seed controlling sampling and per-trial initialization.

        Returns:
            Dictionary containing 'best_config' (dict) and 'best_val_mae' (float).
        """
        if self.dist_ctx is not None and self.dist_ctx.is_distributed and not self.dist_ctx.is_main:
            return self._run_worker_loop(current_seed)

        search_space = self.tuning_space.get_search_space(self.base_train_cfg.fine_tune)
        study, storage, sqlite_path = self._build_study(search_space, current_seed)
        self.storage, self.sqlite_path = storage, sqlite_path

        finished_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        finished = sum(1 for t in study.trials if t.state in finished_states)
        sampler_name = self.tuning_space.sampler
        if sampler_name == "tpe":
            total_budget = self.tuning_space.n_trials
            n_to_run = max(0, total_budget - finished)
        else:
            total_budget = math.prod(len(v.grid_values()) for v in search_space.values())
            n_to_run = 0 if finished >= total_budget else None

        pruner_label = "MedianPruner" if self.tuning_space.use_pruner else "disabled"
        print(f"--- Optuna Tuning | sampler={sampler_name} | budget={total_budget} | pruner={pruner_label} | seed={current_seed} ---")
        if finished > 0:
            print(f"[*] Resuming study from {finished}/{total_budget} finished trials.")

        def objective(trial):
            cfg = self._suggest_params(trial, search_space)
            broadcast_object(("RUN", trial.number, cfg), self.dist_ctx, src=0)

            def epoch_callback(epoch, val_mae):
                trial.report(val_mae, step=epoch)
                prune = bool(self.tuning_space.use_pruner and trial.should_prune())
                prune = broadcast_object(prune, self.dist_ctx, src=0)
                if prune:
                    print(f"Trial {trial.number + 1}/{total_budget} pruned at epoch {epoch + 1} (val_mae={val_mae:.4f})")
                    raise optuna.TrialPruned()

            score = self._evaluate_config(
                cfg,
                f"trial_{trial.number}",
                current_seed,
                epoch_callback=epoch_callback,
            )
            print(f"Trial {trial.number + 1}/{total_budget} | Config: {cfg} | Val MAE: {score:.4f}")
            return score

        try:
            if n_to_run is None or n_to_run > 0:
                study.optimize(objective, n_trials=n_to_run)
        except BaseException:
            broadcast_object(("ABORT", -1, None), self.dist_ctx, src=0)
            if storage is not None and hasattr(storage, "engine"):
                storage.engine.dispose()
            raise

        best_config = dict(study.best_params)
        best_score = float(study.best_value)
        self._write_summary(study, current_seed)

        print(f"\n[+] FINAL WINNER: {best_config} (Val MAE: {best_score:.4f})")
        result = {"best_config": best_config, "best_val_mae": best_score}
        broadcast_object(("DONE", -1, result), self.dist_ctx, src=0)
        return result

    def _evaluate_config(self, cfg, trial_id, current_seed, epoch_callback=None):
        """Trains a single trial configuration and returns its best validation MAE.

        Applies trial-specific epoch and patience caps, invokes an optional per-epoch callback
        for pruning, and releases model memory and CUDA cache after the trial ends.

        Args:
            cfg: Candidate hyperparameter dictionary for this trial.
            trial_id: Identifier used to segregate trial checkpoint directories.
            current_seed: Deterministic seed used to initialize the trial run.
            epoch_callback: Optional callable invoked at the end of each epoch with (epoch, val_mae).

        Returns:
            Lowest validation MAE (story points) achieved during the trial.
        """
        trial_model_cfg = replace(
            self.base_model_cfg,
            seed=current_seed,
            run_dir=self.output_dir,
            resume_path=None,
        )
        trial_train_cfg = replace(
            self.base_train_cfg,
            epochs=self.tuning_space.tune_epochs,
            patience=self.tuning_space.tune_patience,
            **cfg,
        )

        model = None
        try:
            model, metrics = TransformerTrainer.run_training(
                model_cfg=trial_model_cfg,
                train_cfg=trial_train_cfg,
                train_ds=self.train_dataset,
                val_ds=self.val_dataset,
                pretrained=self.pretrained,
                model_config=self.model_config,
                dist_cfg=self.dist_cfg,
                dist_ctx=self.dist_ctx,
                epoch_callback=epoch_callback,
                is_tuning_trial=True,
            )
            return metrics["val_mae"]
        finally:
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def find_resume_checkpoint(model_cfg, train_cfg):
    """Finds the checkpoint of an interrupted training that used exactly this configuration.

    Args:
        model_cfg: Model configuration with a resolved run_dir.
        train_cfg: Training configuration of the run.

    Returns:
        Path of the newest matching checkpoint, or None if training must start from the beginning.
    """
    wanted_model = {k: v for k, v in asdict(model_cfg).items() if k not in ("run_dir", "resume_path")}
    pattern = os.path.join(model_cfg.run_dir, "checkpoints", "checkpoint_latest*.pt")
    for path in sorted(glob.glob(pattern), reverse=True):
        if load_resume_config(path) == (wanted_model, asdict(train_cfg)):
            return path
    return None


def tune_and_fit(
    train_stories,
    train_points,
    val_stories,
    val_points,
    model_cfg,
    train_cfg,
    tuning_space,
    run_tuning=False,
    tokenizer=None,
    pretrained=True,
    model_config=None,
    dist_cfg=None,
    dist_ctx=None,
    test_stories=None,
    test_points=None,
    test_data_path=None,
):
    """Optionally runs Optuna hyperparameter tuning before training the final model.

    Updates the training configuration in place with the winning trial's parameters and then
    performs a full training run using the same output directory under results/. Continues an
    interrupted final training if its checkpoint matches the winning configuration.

    Args:
        train_stories: Training user story texts.
        train_points: Training story point labels.
        val_stories: Validation user story texts.
        val_points: Validation story point labels.
        model_cfg: Model and execution configuration.
        train_cfg: Training hyperparameters (updated in place when tuning runs).
        tuning_space: Search space boundaries and Optuna execution options.
        run_tuning: Whether to execute tuning prior to final training. Defaults to False.
        tokenizer: Optional pre-built tokenizer to reuse across trials and final training.
        pretrained: Whether to load pretrained backbone weights. Defaults to True.
        model_config: Optional Hugging Face backbone config override.
        dist_cfg: Optional distributed training configuration.
        dist_ctx: Optional active distributed runtime context.
        test_stories: Optional held-out test story texts for tables.md reporting.
        test_points: Optional held-out test story point labels for tables.md reporting.
        test_data_path: Optional path string recorded in tables.md.

    Returns:
        Tuple of (trained_model, metrics_dict) from the final training run.

    Raises:
        ValueError: If checkpoint resumption is combined with hyperparameter tuning.
    """
    if not run_tuning:
        return fit(
            train_stories=train_stories,
            train_points=train_points,
            val_stories=val_stories,
            val_points=val_points,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            tokenizer=tokenizer,
            pretrained=pretrained,
            model_config=model_config,
            dist_cfg=dist_cfg,
            dist_ctx=dist_ctx,
            test_stories=test_stories,
            test_points=test_points,
            test_data_path=test_data_path,
        )

    if model_cfg.resume_path:
        raise ValueError("--resume cannot be combined with --tune.")

    run_dir = model_cfg.run_dir or default_run_dir(model_cfg.model_name, model_cfg.seed)
    model_cfg.run_dir = broadcast_object(run_dir, dist_ctx, src=0) # Share one results/ dir across tuning and final fit

    tok = tokenizer if tokenizer is not None else build_tokenizer(model_cfg.model_name)
    train_ds = make_dataset(train_stories, train_points, model_cfg, tokenizer=tok)
    val_ds = make_dataset(val_stories, val_points, model_cfg, tokenizer=tok)

    tuner = HyperparameterTuner(
        train_dataset=train_ds,
        val_dataset=val_ds,
        base_model_cfg=model_cfg,
        base_train_cfg=train_cfg,
        tuning_space=tuning_space,
        pretrained=pretrained,
        model_config=model_config,
        dist_cfg=dist_cfg,
        dist_ctx=dist_ctx,
    )
    tune_res = tuner.execute_tuning(current_seed=model_cfg.seed)

    best = tune_res["best_config"]
    for key, value in best.items():
        if hasattr(train_cfg, key):
            setattr(train_cfg, key, value)

    if dist_ctx is None or dist_ctx.is_main:
        print(f"[*] Tuning finished | best val MAE {tune_res['best_val_mae']:.4f} | config: {best}")
    is_main = dist_ctx is None or dist_ctx.is_main
    model_cfg.resume_path = broadcast_object(find_resume_checkpoint(model_cfg, train_cfg) if is_main else None, dist_ctx, src=0)
    result = fit(
        train_stories=train_stories,
        train_points=train_points,
        val_stories=val_stories,
        val_points=val_points,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer=tok,
        pretrained=pretrained,
        model_config=model_config,
        dist_cfg=dist_cfg,
        dist_ctx=dist_ctx,
        test_stories=test_stories,
        test_points=test_points,
        test_data_path=test_data_path,
    )
    tuner.cleanup() # Only after the final training, so a crash there keeps all finished trials
    return result


HyperparameterTuner.tune_and_fit = staticmethod(tune_and_fit)
