"""Cap this process's PyTorch CUDA allocator at the budget set by guarded_infer.py (PEDASSIST_VRAM_BUDGET_MB).

With the cap, an allocation beyond the budget raises torch.OutOfMemoryError inside the job instead of the driver
spilling into shared system memory. Without the variable (plain guarded_run.py, 13 GB ceiling) a default budget of
11.5 GB applies, which leaves the Windows desktop's ~1.1 GB plus context headroom under the 13 GB watchdog.
"""
import os

import torch


def apply():
    budget = float(os.environ.get("PEDASSIST_VRAM_BUDGET_MB", 11.5 * 1024))
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), 0)
    return budget


def peaks():
    return {"torch_peak_allocated_mb": torch.cuda.max_memory_allocated() // 2**20,
            "torch_peak_reserved_mb": torch.cuda.max_memory_reserved() // 2**20}
