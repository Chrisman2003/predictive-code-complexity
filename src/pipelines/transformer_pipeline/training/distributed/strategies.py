import os
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_optimizer_state_dict, set_model_state_dict, set_optimizer_state_dict
from src.pipelines.transformer_pipeline.training.distributed.context import barrier


def unwrap_model(model):
    """Returns the underlying architecture module from a distributed wrapper.

    Args:
        model: Model instance, potentially wrapped in DistributedDataParallel or FSDP2.

    Returns:
        Underlying model exposing architecture methods and attributes directly.
    """
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def _is_strict(model):
    """Adapter (LoRA / QLoRA) checkpoints hold only adapters and head, so they load non-strictly."""
    return not getattr(unwrap_model(model), "uses_adapters", False)


def _trim(model, state_dict):
    """Drops weights the model does not need to persist (e.g. the frozen backbone of adapter runs)."""
    trim = getattr(unwrap_model(model), "trim_state_dict", None)
    return trim(state_dict) if trim is not None else state_dict


def wrap_model(model, ctx, dist_cfg=None):
    """Places a model on the rank's target device and applies DDP or FSDP2 wrapping.

    For FSDP2, shards each transformer block individually before sharding the root module.
    Must be invoked prior to optimizer construction so optimizer parameter groups reference
    the final sharded parameters.

    Args:
        model: Instantiated TransformerArchitecture module.
        ctx: Active DistributedContext.
        dist_cfg: Optional DistributedConfig supplying DDP/FSDP2 options.

    Returns:
        Device-placed model, wrapped with DDP or FSDP2 when running distributed.
    """
    model = model.to(ctx.device)
    if not ctx.is_distributed:
        return model

    if ctx.strategy == "ddp":
        find_unused = getattr(dist_cfg, "ddp_find_unused_parameters", True) if dist_cfg is not None else True
        return DistributedDataParallel(
            model,
            device_ids=[ctx.local_rank],
            output_device=ctx.local_rank,
            find_unused_parameters=find_unused,
        )

    if ctx.strategy == "fsdp":
        if getattr(model, "fine_tuning", None) == "qlora":
            raise ValueError("QLoRA (4-bit backbone) cannot be sharded with FSDP; use --distributed ddp.")
        reshard = getattr(dist_cfg, "fsdp_reshard_after_forward", True) if dist_cfg is not None else True
        mesh = init_device_mesh("cuda", (ctx.world_size,))
        for block in model._get_blocks():
            fully_shard(block, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard)
        return model

    raise ValueError(f"Unsupported distributed strategy: {ctx.strategy}")


def build_distributed_samplers(train_ds, val_ds, ctx, seed):
    """Builds distributed data samplers for training and validation splits when distributed.

    Args:
        train_ds: Training dataset instance.
        val_ds: Validation dataset instance.
        ctx: Active DistributedContext.
        seed: Deterministic seed for distributed training shuffles.

    Returns:
        Tuple of (train_sampler, val_sampler), or (None, None) in single-process mode.
    """
    if not ctx.is_distributed:
        return None, None
    train_sampler = DistributedSampler(
        train_ds,
        num_replicas=ctx.world_size,
        rank=ctx.rank,
        shuffle=True,
        seed=seed,
    )
    val_sampler = DistributedSampler(
        val_ds,
        num_replicas=ctx.world_size,
        rank=ctx.rank,
        shuffle=False,
        drop_last=False,
    )
    return train_sampler, val_sampler


def get_full_model_state_dict(model, ctx):
    """Collects an unsharded CPU model state dictionary suitable for serialization on rank 0.

    In FSDP2 mode, all ranks participate in gathering sharded parameters to rank 0.

    Args:
        model: Active model (plain, DDP, or FSDP2).
        ctx: Active DistributedContext.

    Returns:
        Full CPU state dictionary on rank 0 (empty dict on non-main ranks under FSDP2).
    """
    if ctx.is_distributed and ctx.strategy == "fsdp":
        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        return _trim(model, get_model_state_dict(model, options=opts))
    if not ctx.is_main:
        return {}
    return {k: v.detach().cpu() for k, v in _trim(model, unwrap_model(model).state_dict()).items()}


def get_full_state_dicts(model, optimizer, ctx):
    """Collects full unsharded model and optimizer state dictionaries for checkpointing.

    Must be called collectively by all ranks when using FSDP2.

    Args:
        model: Active model (plain, DDP, or FSDP2).
        optimizer: Active optimizer bound to `model`.
        ctx: Active DistributedContext.

    Returns:
        Tuple of (model_state_dict, optimizer_state_dict) populated on rank 0.
    """
    if ctx.is_distributed and ctx.strategy == "fsdp":
        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        model_sd = _trim(model, get_model_state_dict(model, options=opts))
        optim_sd = get_optimizer_state_dict(model, optimizer, options=opts)
        return model_sd, optim_sd
    if not ctx.is_main:
        return {}, {}
    model_sd = {k: v.detach().cpu() for k, v in _trim(model, unwrap_model(model).state_dict()).items()}
    return model_sd, optimizer.state_dict()


def load_full_model_state_dict(model, path, ctx):
    """Loads a full model state dictionary from disk across all distributed ranks.

    Under FSDP2, reads on rank 0 and broadcasts/reshards parameters across all workers.

    Args:
        model: Active model (plain, DDP, or FSDP2).
        path: Filesystem path to the saved model weights file.
        ctx: Active DistributedContext.
    """
    barrier(ctx)
    if ctx.is_distributed and ctx.strategy == "fsdp":
        loaded = torch.load(path, map_location="cpu") if ctx.is_main else {}
        if isinstance(loaded, dict) and "model_state_dict" in loaded:
            loaded = loaded["model_state_dict"]
        opts = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=_is_strict(model))
        set_model_state_dict(model, loaded, options=opts)
        return
    loaded = torch.load(path, map_location=ctx.device)
    if isinstance(loaded, dict) and "model_state_dict" in loaded:
        loaded = loaded["model_state_dict"]
    unwrap_model(model).load_state_dict(loaded, strict=_is_strict(model))


def load_full_checkpoint(model, optimizer, path, ctx):
    """Loads a full training checkpoint (model, optimizer, and metadata) across all ranks.

    Reads the checkpoint file on rank 0 for FSDP2 and scatters sharded states to every rank,
    or loads directly on each rank for DDP and single-process runs.

    Args:
        model: Active model (plain, DDP, or FSDP2).
        optimizer: Active optimizer bound to `model`.
        path: Filesystem path to the saved training checkpoint.
        ctx: Active DistributedContext.

    Returns:
        Metadata dictionary (epoch, current_step, best metrics, early_stopping_counter),
        or None if the checkpoint file does not exist.
    """
    exists = os.path.exists(path)
    if ctx.is_distributed:
        flag = [exists]
        torch.distributed.broadcast_object_list(flag, src=0)
        exists = flag[0]
    if not exists:
        return None

    if ctx.is_distributed and ctx.strategy == "fsdp":
        checkpoint = torch.load(path, map_location="cpu") if ctx.is_main else {}
        model_sd = checkpoint.get("model_state_dict", {})
        optim_sd = checkpoint.get("optimizer_state_dict", {})
        set_model_state_dict(
            model,
            model_sd,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=_is_strict(model)),
        )
        set_optimizer_state_dict(
            model,
            optimizer,
            optim_state_dict=optim_sd,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
        )
        meta = {k: v for k, v in checkpoint.items() if k not in ("model_state_dict", "optimizer_state_dict")} if ctx.is_main else None
        payload = [meta]
        torch.distributed.broadcast_object_list(payload, src=0)
        return payload[0]

    checkpoint = torch.load(path, map_location=ctx.device)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=_is_strict(model))
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {k: v for k, v in checkpoint.items() if k not in ("model_state_dict", "optimizer_state_dict")}
