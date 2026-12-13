"""Minimal multi-GPU DDP helpers shared across training and evaluation entrypoints.

With a single visible GPU (or ``--device cpu``) every function here is a no-op.
When multiple GPUs are visible and ``device == "cuda"``, :func:`maybe_relaunch`
re-execs the command under ``torch.distributed.run`` with one worker per GPU.
"""

from __future__ import annotations

import datetime
import os
import socket
import sys

import torch


def n_visible_gpus() -> int:
    """Number of GPUs visible to this process (honors ``CUDA_VISIBLE_DEVICES``)."""
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def under_torchrun() -> bool:
    """Return True inside a torchrun worker (``LOCAL_RANK`` is set)."""
    return "LOCAL_RANK" in os.environ


def _free_port() -> int:
    """Bind an ephemeral localhost TCP port for torchrun rendezvous."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def maybe_relaunch(device: str = "cuda") -> bool:
    """Re-exec under ``torch.distributed.run`` if >1 GPU is visible and ``device == 'cuda'``."""
    if under_torchrun() or device != "cuda" or n_visible_gpus() <= 1:
        return False
    from torch.distributed.run import main as torchrun_main

    torchrun_main(
        [
            f"--nproc_per_node={n_visible_gpus()}",
            "--master-addr=127.0.0.1",
            f"--master-port={_free_port()}",
            sys.argv[0],
            *sys.argv[1:],
        ]
    )
    return True


def init() -> tuple[int, int, int]:
    """Join the NCCL process group under torchrun, or return ``(0, 1, 0)`` single-process."""
    if not under_torchrun():
        return 0, 1, 0
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
        timeout=datetime.timedelta(hours=3),
    )
    return dist.get_rank(), dist.get_world_size(), local_rank


def device(requested: str, local_rank: int) -> str:
    """Resolve bare ``'cuda'`` to ``cuda:{local_rank}`` under torchrun."""
    return f"cuda:{local_rank}" if requested == "cuda" and under_torchrun() else requested


def is_dist() -> bool:
    """Return True when running inside an initialized distributed group."""
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if is_dist() else 1


def rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if is_dist() else 0


def is_main() -> bool:
    """Return True on rank 0 (and always True in single-process mode)."""
    import torch.distributed as dist

    return (not is_dist()) or dist.get_rank() == 0


def barrier() -> None:
    if is_dist():
        import torch.distributed as dist

        dist.barrier()


def cleanup() -> None:
    if is_dist():
        import torch.distributed as dist

        dist.destroy_process_group()


def all_reduce_(tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
    """In-place all-reduce (``sum`` or ``max``) across workers."""
    if is_dist():
        import torch.distributed as dist

        red = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX}[op]
        dist.all_reduce(tensor, op=red)
    return tensor


def gather_objects(obj) -> list:
    """All-gather a picklable object across all workers."""
    if not is_dist():
        return [obj]
    import torch.distributed as dist

    out: list = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def shard(n: int, rank: int | None = None, world: int | None = None) -> int:
    """Return this worker's even shard of ``n`` items."""
    if not is_dist():
        return n
    import torch.distributed as dist

    r = dist.get_rank() if rank is None else rank
    w = dist.get_world_size() if world is None else world
    return n // w + (1 if r < n % w else 0)
