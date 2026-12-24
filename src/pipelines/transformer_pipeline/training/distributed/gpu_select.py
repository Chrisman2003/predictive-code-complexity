import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional


# A GPU counts as idle when it runs no compute processes, its utilization is below this
# percentage, and less than this fraction of its memory is in use.
IDLE_UTILIZATION_PCT = 10
IDLE_MEMORY_FRACTION = 0.05
POLL_INTERVAL_SECONDS = 30


@dataclass
class GpuStatus:
    """Snapshot of one GPU's load as reported by nvidia-smi."""
    index: int
    uuid: str
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_pct: int
    num_processes: int

    @property
    def memory_fraction(self) -> float:
        return self.memory_used_mib / self.memory_total_mib if self.memory_total_mib else 1.0

    @property
    def is_idle(self) -> bool:
        return (
            self.num_processes == 0
            and self.utilization_pct < IDLE_UTILIZATION_PCT
            and self.memory_fraction < IDLE_MEMORY_FRACTION
        )


def _nvidia_smi(args: List[str]) -> Optional[List[List[str]]]:
    """Runs an nvidia-smi CSV query and returns its rows, or None when nvidia-smi is unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return [[field.strip() for field in line.split(",")] for line in out.splitlines() if line.strip()]


def _to_int(value: str) -> int:
    """Parses an nvidia-smi numeric field, mapping '[N/A]' and similar to 0."""
    try:
        return int(float(value))
    except ValueError:
        return 0


def query_gpus() -> Optional[List[GpuStatus]]:
    """Returns the load of every GPU on this node, or None if nvidia-smi cannot be queried."""
    rows = _nvidia_smi(["--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu"])
    if rows is None:
        return None

    procs: Dict[str, int] = {}
    for row in _nvidia_smi(["--query-compute-apps=gpu_uuid,pid"]) or []:
        if row and row[0]:
            procs[row[0]] = procs.get(row[0], 0) + 1

    gpus = []
    for index, uuid, name, mem_used, mem_total, util in (r for r in rows if len(r) == 6):
        gpus.append(GpuStatus(
            index=_to_int(index),
            uuid=uuid,
            name=name,
            memory_used_mib=_to_int(mem_used),
            memory_total_mib=_to_int(mem_total),
            utilization_pct=_to_int(util),
            num_processes=procs.get(uuid, 0),
        ))
    return gpus


def select_gpus(num_gpus, poll_interval=POLL_INTERVAL_SECONDS):
    """Picks `num_gpus` idle GPUs on this node and exposes only them via CUDA_VISIBLE_DEVICES.

    Only idle GPUs are ever selected. When fewer than `num_gpus` idle GPUs are available, the
    call waits and retries every `poll_interval` seconds until enough become free. Must run
    before CUDA is initialized in this process; torchrun workers inherit the resulting
    environment. A CUDA_VISIBLE_DEVICES set by the user is respected as-is.

    Args:
        num_gpus (int): Number of idle GPUs the run needs.
        poll_interval (int): Seconds to wait before re-checking GPU availability.

    Returns:
        Optional[List[int]]: The selected nvidia-smi GPU indices, or None if selection was skipped.

    Raises:
        RuntimeError: If `num_gpus` exceeds the total number of GPUs on this node.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(f"[*] Using GPUs from CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
        return None

    while True:
        gpus = query_gpus()
        if not gpus:
            return None

        if num_gpus > len(gpus):
            raise RuntimeError(f"{num_gpus} GPU(s) requested but this node only has {len(gpus)}.")

        idle = [g for g in gpus if g.is_idle]
        if len(idle) >= num_gpus:
            ranked = sorted(idle, key=lambda g: (g.utilization_pct, g.memory_fraction, g.index))
            chosen = sorted(ranked[:num_gpus], key=lambda g: g.index)
            # Match CUDA's device numbering to nvidia-smi's so the printed indices are the real ones.
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g.index) for g in chosen)
            print(f"[*] Selected GPU(s) {os.environ['CUDA_VISIBLE_DEVICES']}: "
                  + ", ".join(f"{g.index}={g.name}" for g in chosen))
            return [g.index for g in chosen]

        print(f"[*] Waiting for {num_gpus} idle GPU(s) ({len(idle)}/{len(gpus)} currently idle); "
              f"retrying in {poll_interval}s...", flush=True)
        time.sleep(poll_interval)
