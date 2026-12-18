"""Multi-GPU DDP utilities seamlessly supporting 2x24GB torchrun, 1-GPU, and CPU."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class DistContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def init_distributed(device_arg: str = "auto") -> DistContext:
    """Initialize DDP automatically when launched via `torchrun`, else single GPU or CPU."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        use_cuda = torch.cuda.is_available() and device_arg != "cpu"
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            torch.set_float32_matmul_precision("high")
        else:
            device = torch.device("cpu")
        return DistContext(True, rank, local_rank, world_size, device)

    use_cuda = (device_arg == "auto" and torch.cuda.is_available()) or device_arg == "cuda"
    device = torch.device("cuda:0" if use_cuda else "cpu")
    if use_cuda:
        torch.set_float32_matmul_precision("high")
    return DistContext(False, 0, 0, 1, device)


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.distributed and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int = 0) -> None:
    s = seed + rank * 1009
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def all_reduce_mean(val: float, ctx: DistContext) -> float:
    if not ctx.distributed:
        return val
    t = torch.tensor(val, device=ctx.device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / ctx.world_size).item())


def barrier(ctx: DistContext) -> None:
    if ctx.distributed:
        dist.barrier()


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    m = model.module if hasattr(model, "module") else model
    m = m._orig_mod if hasattr(m, "_orig_mod") else m
    return m
