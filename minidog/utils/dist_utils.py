import os
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from typing import Tuple


def default_device() -> torch.device:
    """CUDA if available, else Apple's GPU (MPS), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_distributed() -> Tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        # NCCL's default collective timeout is 10 minutes. Periodic eval runs a full
        # sampling + VAE-decode pass that takes ~12 min here and longer under GPU
        # contention, so ranks waiting at the post-eval collective can trip the
        # watchdog and abort the whole job. PG_TIMEOUT_MIN overrides the margin.
        timeout_min = int(os.environ.get("PG_TIMEOUT_MIN", "45"))
        if torch.cuda.is_available():
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=timeout_min))
            local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            # no NCCL without CUDA; gloo only synchronizes CPU tensors, so several processes
            # are supported on the CPU but not on Apple's GPU
            device = default_device()
            if world_size > 1 and device.type != "cpu":
                raise RuntimeError(f"multi-process training needs CUDA; on {device.type} run a single process "
                                   "(python -m ... instead of torchrun)")
            dist.init_process_group(backend="gloo", timeout=timedelta(minutes=timeout_min))
    else:
        rank = 0
        world_size = 1
        device = default_device()
    return rank, world_size, device


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier():
    """dist.barrier() when a process group exists; a no-op for a single process without one."""
    if dist.is_initialized():
        dist.barrier()


def local_rank_of(rank: int) -> int:
    n = torch.cuda.device_count()
    return int(os.environ.get("LOCAL_RANK", rank % n if n else 0))


class SingleProcessModel(torch.nn.Module):
    """Stands in for DistributedDataParallel when training runs as one process without a
    process group (e.g. on Apple's GPU): the same .module and no_sync() interface, no gradient
    synchronization to do."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @contextmanager
    def no_sync(self):
        yield


def empty_device_cache(device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


@contextmanager
def main_process_first(rank: int):
    """
    Context manager that ensures main process (rank 0) runs first.
    Useful for downloading models/data where only one process should download.

    Usage:
        with main_process_first(rank):
            model = load_model()  # rank 0 downloads, others wait then load from cache
    """
    is_main = rank == 0
    if not is_main and dist.is_initialized():
        dist.barrier()
    yield
    if is_main and dist.is_initialized():
        dist.barrier()


def synchronize_gradients(model: torch.nn.Module):
    """
    In a distributed setting, to enable jvp, we need to call model.module instead of model directly.
    If so, we synchronize gradients across all processes.
    """
    if not isinstance(model, DistributedDataParallel):
        return

    torch.cuda.synchronize()
    for param in model.module.parameters():
        if param.requires_grad and param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= dist.get_world_size()
