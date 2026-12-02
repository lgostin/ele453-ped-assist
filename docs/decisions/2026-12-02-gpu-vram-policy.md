# GPU memory limits on the workstation, and the resource tools (2026-12-02)

**Status:** decided by Daniel on 2 December 2026, at the review of `integration/final-2026-12-02`.

## Decision

The limits are whole-GPU dedicated VRAM on the 16 GB RTX 5080 workstation.

| workload | sustained | hard maximum |
|---|---|---|
| training and fine-tuning (every model) | 13 GB | 13 GB |
| integration and other validation runs | 13 GB | 13 GB |
| automatic annotation **inference** (`data/autoannot/scripts/guarded_infer.py`), only with exclusive heavy GPU access | 14 GB | 15 GB |

**The annotation exception** was authorised earlier on 2 December 2026 for the annotation tool's inference jobs
(LLMDet and the Qwen3-VL signal classifier). It holds only while that job has the GPU to itself:
- it holds the guard's machine-wide heavy-job lock;
- the guard's preflight finds no other CUDA compute process;
- no light guarded job is alive. `guarded_infer.py` falls back to 13 GB when one is, because the other job's
  watchdog would stop at 13 GB.

It does not apply to training, to any other model or script, or to another machine. On a smaller GPU the limits
scale down as `CLAUDE.md` says. `guarded_infer.py` refuses a ceiling above 15 GB; its default, the guard's and
`site.example.json`'s stay 13 GB, so the exception has to be asked for with `--max-vram-gb`.

## The three resource tools stay separate

They overlap in purpose but are kept as they are; they are not consolidated:

| tool | owner | what it does |
|---|---|---|
| `scripts/resource_monitor.py` | project rule (`CLAUDE.md`) | logs RAM, GPU memory and paging for one run, writes the peaks; refuses to start beside another CUDA process |
| `scripts/guarded_run.py` | Model 3 audit | Windows Job Object memory cap, heavy-job lock, VRAM watchdog; used by the annotation tool |
| `models/signals/monitor_resources.py` | Model 2 (PR #8) | resource log for the Model 2 verification and fine-tune runs |

## Why

The 13 GB limit leaves room for the desktop (about 1.1 GB) and for other work on a shared GPU. Annotation inference
was measured at a 10.1 GB peak including the desktop. The higher ceiling only gives the larger annotation model
headroom while nothing else is on the GPU, and `guarded_infer.py` also caps PyTorch's allocator below the ceiling, so
an over-allocation fails inside the job instead of spilling into shared system memory.
