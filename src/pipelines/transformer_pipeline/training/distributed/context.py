import os
import torch
import torch.distributed as dist


class DistributedContext:
    """Holds runtime metadata for single-process or multi-process distributed execution."""
    def __init__(self, strategy="none", rank=0, local_rank=0, world_size=1, device="cpu"):
        self.strategy = strategy
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = device

    @property
    def is_distributed(self):
        return self.strategy != "none" and self.world_size > 1

    @property
    def is_main(self):
        return self.rank == 0


def setup_distributed(dist_cfg=None):
    """Initializes the PyTorch distributed process group from torchrun environment variables.

    Resolves rank, local rank, world size, and target CUDA device, and initializes an NCCL
    process group. Falls back cleanly to a single-process context when distributed strategy
    is 'none' or WORLD_SIZE <= 1.

    Args:
        dist_cfg: Optional DistributedConfig selecting 'none', 'ddp', or 'fsdp'.

    Returns:
        DistributedContext describing the active process topology and device placement.
    """
    strategy = getattr(dist_cfg, "strategy", "none") if dist_cfg is not None else "none"
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if strategy == "none" or world_size <= 1:
        if strategy != "none" and world_size <= 1:
            print(f"[!] --distributed {strategy} requested with a single process; use --gpus N (N > 1) for multi-GPU training. Running single-process.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return DistributedContext(strategy="none", rank=0, local_rank=0, world_size=1, device=device)

    if strategy not in ("ddp", "fsdp"):
        raise ValueError(f"Unsupported distributed strategy: {strategy}")

    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA (NCCL backend).")

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=torch.device(device))

    return DistributedContext(
        strategy=strategy,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed(ctx):
    """Destroys the active distributed process group if initialized.

    Args:
        ctx: Active DistributedContext returned during distributed setup.
    """
    if ctx is not None and ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx):
    """Synchronizes all distributed worker processes at a collective barrier.

    Args:
        ctx: Active DistributedContext.
    """
    if ctx is not None and ctx.is_distributed and dist.is_initialized():
        dist.barrier()


def all_reduce_sum(value, ctx):
    """Sums a scalar numeric value across all ranks and returns the global total.

    Args:
        value: Local scalar float or integer value to aggregate.
        ctx: Active DistributedContext.

    Returns:
        Global summed value as a Python float.
    """
    if ctx is None or not ctx.is_distributed:
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float64, device=ctx.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def gather_tensor(tensor, ctx):
    """Concatenates 1D tensors of potentially unequal lengths from all ranks.

    Args:
        tensor: Local CPU or device tensor to gather across workers.
        ctx: Active DistributedContext.

    Returns:
        Concatenated CPU tensor containing entries from every rank in rank order.
    """
    local_cpu = tensor.detach().cpu()
    if ctx is None or not ctx.is_distributed:
        return local_cpu
    gathered = [None for _ in range(ctx.world_size)]
    dist.all_gather_object(gathered, local_cpu)
    return torch.cat(gathered, dim=0)


def gather_objects(obj, ctx):
    """Collects one picklable Python object from every rank.

    Args:
        obj: Local object to share with all workers.
        ctx: Active DistributedContext.

    Returns:
        List of the objects in rank order (a single-element list outside distributed runs).
    """
    if ctx is None or not ctx.is_distributed:
        return [obj]
    gathered = [None for _ in range(ctx.world_size)]
    dist.all_gather_object(gathered, obj)
    return gathered


def broadcast_object(obj, ctx, src=0):
    """Broadcasts a picklable Python object from the source rank to all workers.

    Args:
        obj: Object to broadcast (significant on `src` rank).
        ctx: Active DistributedContext.
        src: Source rank index. Defaults to 0.

    Returns:
        The broadcasted object, identical on every rank.
    """
    if ctx is None or not ctx.is_distributed:
        return obj
    payload = [obj]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]
