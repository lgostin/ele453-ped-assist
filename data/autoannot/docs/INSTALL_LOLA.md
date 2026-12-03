# Model 2 signal annotation tool: install and run (release m2_annot_v1, 2026-12-02)

> In the repository, the tool folder is `data\autoannot\`: run every command below from there. The same files
> are also shipped as a standalone package (`lola_m2_annot_v1.zip`), which adds a `vendor\` folder with the guard,
> the labelme launcher and the recording decoder. In a checkout, `site.json` points at the repository copies of
> those files instead (see `site.example.json`).

An experimental annotation tool. It proposes pedestrian-signal boxes, track identities and state intervals on our
development recordings. You then verify them per track, and only frames you verified are exported to YOLO.
Everything runs locally and no image leaves your machine.

**The tool contains no recordings, frames or credentials.** You need:
- your own copy of the iPhone spatial recordings, with the same session folder names;
- about 25 GB of free disk for the environment and models, plus space for decoded frames: about 0.5 MB per frame,
  so about 310 MB per minute of video at 10 fps.

## 1. Requirements

**GPU**
- RTX 5060 Ti **16 GB** (validated on an RTX 5080 16 GB).
- The 8 GB 5060 Ti is not supported. LLMDet-large needs about 8.5 GB and Qwen3-VL-4B about 8.6 GB of GPU memory at
  bf16, before the desktop's share.
- NVIDIA driver ≥ 570 (Blackwell, CUDA 12.8 wheels). Tested with 616.92.

**RAM**
- At least 48 GB recommended. Each GPU job is capped at 16 GB committed memory; the measured peak is 12.9 GB.
- The guard only starts a GPU job when at least 14 GB + 16 GB = 30 GB is free and RAM use is under 75 %.
- With 32 GB the GPU stages will be refused. Do not edit the guard. Tell Daniel, because the limits are a project
  decision.

**Software**
- Windows 10/11 and Python 3.11 (python.org installer, with the `py` launcher).
- About 9.6 GB of model downloads from Hugging Face. Both models are public, Apache-2.0, and need no account.

**RTX 5060 Ti vs RTX 5080**
- Same architecture (sm_120) and same 16 GB, so the same wheels and memory limits apply.
- It has about 43 % of the 5080's shader cores and 47 % of its memory bandwidth. Expect each GPU stage to take about
  2–2.5× as long. The self-test (step 3) measures the factor on your machine.
- On the 5080 a 60 s window took 8 min after decoding: detection 1.0 min, flow tracking (CPU) 2.3 min,
  classification 4.4 min. Expect about 15–20 min per minute of video on the 5060 Ti.
- VRAM ceiling: the package uses the guard's standard 13 GB whole-GPU limit (`max_vram_gb` in `site.json`). The peak
  was 10.1 GB, including about 1.1 GB for the desktop. Close GPU-heavy applications (games, video editors, browsers
  with hardware video) before a run. The guard refuses to start if another CUDA compute process is running.

## 2. Install (PowerShell, in `data\autoannot` or the unpacked package folder)

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The installer creates and fetches the following inside the tool folder (all git-ignored):

| What | Contents |
|---|---|
| `.venv` | the tool's environment, pinned in `requirements.txt`: torch 2.11.0+cu128, transformers 5.25.1, … |
| `tools\labelme-5.5.0\venv` | an isolated labelme, pinned in `requirements-labelme.txt` |
| `cache\` | pip, Hugging Face and temporary files; nothing goes to your user profile |
| models | fetched at their exact revisions, with the large weight files checked by SHA-256 (`scripts\fetch_models.py`; resumable, just run it again) |

| Model | Revision |
|---|---|
| `iSEE-Laboratory/llmdet_large` | `bec37f296f05b22f6c6b39bc05a6c611239f4e31` |
| `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |

Then edit `site.json`, which the installer copied from `site.example.json`. Set `data_root` to the folder that holds
the session folders (`20261130-151440`, …). Leave the other entries as they are unless you know why.

In a repository checkout, also set `prepared_root` and `acquisition_handoff` (only the public benchmark scripts use
them), and check that `guard`, `labelme_launcher` and `decoder_dir` exist (the self-test reports them).

**Never put a Hugging Face token or any other credential into this folder.** None is needed.

## 3. Smoke test

```powershell
.\.venv\Scripts\python.exe scripts\selftest.py          # environment, paths, models, review logic (synthetic images)
.\.venv\Scripts\python.exe scripts\selftest.py --gpu    # + both models on the GPU under the guard, timed
```

- Every line should be PASS. The report is in `cache\selftest\selftest_report.json`.
- The `--gpu` run prints your speed factor against the RTX 5080.
- Then run a 10 s real window as the end-to-end smoke test, and check that `frames\` holds about 100 frames and
  `mr\interval_summary.json` exists:

```powershell
.\.venv\Scripts\python.exe scripts\lola_signals.py --session 20261201-171451 --start 410 --end 420
```

## 4. Choose video intervals

```powershell
.\.venv\Scripts\python.exe scripts\lola_signals.py --list
```

This lists the development sessions found under `data_root`, with their durations.
- **Only development sessions are accepted** (`configs\dev_sessions.json`). The tool refuses held-out sessions and
  every 2 December recording. Do not add sessions yourself; ask Daniel.
- **Use windows of at most 10 min.** Time is in seconds from the session start.
- **Good windows** contain one approach to a crossing and the crossing itself: the DON'T WALK wait, the WALK onset
  and some countdown.
- **Keep your reserved evaluation intersections out.**

## 5. Run multi-rate inference

```powershell
.\.venv\Scripts\python.exe scripts\lola_signals.py --session 20261201-171451 --start 370 --end 430
```

The output goes to `work\<session>_<start>_<end>_mr\`, or to `--out <dir>` if you give one.

| Stage | What it does | Writes |
|---|---|---|
| decode | at 10 fps | `frames\`, `frames.csv` |
| detect | LLMDet-large, full frame, every 5th frame (2 Hz) | `det\preds.jsonl` |
| track | optical flow between detections | `mr\boxes.jsonl` |
| classify | frozen classifier v1 every 0.5 s, plus bisection of state changes | `mr\states.jsonl` |
| intervals | — | `mr\intervals.csv`, `mr\frames.jsonl` |
| flags | reviewer hints | `mr\uncertainty.json` |

Each GPU stage runs as its own guarded job, one at a time. Logs are in `logs\<stage>\log.txt` and `guard.csv`.

**Options:**
- `--period 0.2` samples states every 0.2 s instead of 0.5 s. In the flashing simulation it cut the dark frames
  wrongly filled as DON'T WALK from 3–5 % to under 1 %, at about 40 % more classifier calls. Use it where you want
  per-flash labels. With the default, the review key `F` settles a flashing run as unknown.
- `--det-every`, `--fps`, `--tiles` and `--min-score` are documented in `docs\LOLA_SIGNALS.md`. Leave them at their
  defaults unless Daniel agrees, because the defaults are the provisional validated configuration.

## 5a. Your seven dropped development WALK windows

These are the seven development intervals that the F2 tracker could not recover, listed in `exp/m2-f1-f2`,
`results/m2_f2/f2_manifest.json` (`not_recovered`):

| Window | Walk | WALK onset |
|---|---|---|
| `walk5_03m07` | walk5 | 03:07 |
| `walk7_03m31` | walk7 | 03:31 |
| `walk7_05m36` | walk7 | 05:36 |
| `walk13_00m49` | walk13 | 00:49 |
| `walk14_02m00` | walk14 | 02:00 (the WALK part) |
| `walk17_01m37` | walk17 | 01:37 |
| `walk17_03m40` | walk17 | 03:40 |

**How the windows are defined** (`configs\m2_dev_windows.json`):
- Each window runs from 10 s before the onset to 20 s after it (30 s): the end of the DON'T WALK wait, the WALK onset,
  and the start of the WALK / countdown phase.
- The tool reads each walk's session id from **your own `intervals.json`** (the human-annotated WALK onsets used by
  `propose_signal_boxes.py`). The onset must be listed there.

**What the tool refuses:**
- walk4, walk6 and walk16 (your held-out intersections);
- every other 2 December session or time;
- any window not in this list.

**Setup:** `data_root` in `site.json` must be the folder that holds the 2 December session folders.

**Run all seven**, one after the other (each GPU stage is its own guarded job):

```powershell
$iv = "C:\path\to\your\intervals.json"        # EDIT: your intervals.json
$windows = "walk5_03m07","walk7_03m31","walk7_05m36","walk13_00m49","walk14_02m00","walk17_01m37","walk17_03m40"
foreach ($w in $windows) {
  .\.venv\Scripts\python.exe scripts\lola_signals.py --window $w --intervals $iv
  if ($LASTEXITCODE) { Write-Host "stopped at $w"; break }
}
```

- Each window goes to `work\<window>_<session>_mr\`, for example `work\walk7_03m31_20261202-093816_mr\`.
- **Time:** about 10–15 min per window on the RTX 5060 Ti was estimated for 40 s windows; the 30 s windows should take
  about three quarters of that (not measured).
- **If the run stops:** fix the cause (see section 6) and start the same loop again. Finished windows and stages are
  skipped.

**Then review each window** (section 7 and `REVIEW.md`):

```powershell
foreach ($w in $windows) {
  $mr = (Get-ChildItem work -Directory -Filter "${w}_*_mr" | Select-Object -First 1).FullName + "\mr"
  .\.venv\Scripts\python.exe scripts\run_review.py tracks --dir $mr
}
.\.venv\Scripts\python.exe scripts\run_review.py baseline --dir <one window's mr folder>   # timed from-scratch sample, one window is enough
.\.venv\Scripts\python.exe scripts\run_review.py stats    --dir <each window's mr folder>
.\.venv\Scripts\python.exe scripts\run_review.py export   --dir <each window's mr folder> --to work\verified_yolo_f2_windows
```

**These outputs are private:** frames, proposals and verified labels stay on your machine and never go into git or
the package. Only `review_stats.json` (counts and times) is meant to be sent to Daniel.

## 5b. Experimental classifier candidate D (opt-in, not the default)

`--classifier v2d-candidate` classifies with candidate D instead of the frozen v1: the same crop with a magenta box
round the target, and a prompt that points at the box. Everything else is v1 (same model, revision, decoding and
state mapping).

**What we know so far:**
- **Public images only.** On those, it halved WALK on false-positive boxes next to a WALK signal (63 % → 33 %) and
  lowered overall false WALK (4.7 % → 3.5 %), at 1.8 points of readable accuracy.
- **Not validated** on our own recordings or on flashing signals.
- Details: `configs\signal_classifier_candidate_v2D.json`.

**Output is kept apart:**
- It goes to a separate `..._mr_v2d` folder.
- The tool refuses to put v1 and candidate states in the same folder.
- The export provenance records which classifier proposed the states.

**Use v1 for your labels.** Run the candidate only if Daniel asks for a side-by-side comparison.

## 6. Resuming and recovery

- **Every stage is resumable.** Run the same command again and finished stages are skipped:
  - `frames.csv` marks decode done; frames already on disk are reused;
  - `det\summary.json` marks detection done;
  - `mr\track_summary.json` marks tracking done;
  - classification skips crops already in `mr\states.jsonl`, and the bisection rounds continue from the last
    `cls_round*.jsonl`.
- **If a stage fails or the guard stops it**, the run ends with `stage failed: see ...\log.txt`.
  - Read the last lines of that log and of `guard.csv`. Typical causes: low free RAM, another CUDA program, or the
    VRAM ceiling.
  - Fix the cause and run the same command again.
- **To redo a stage**, delete its marker and everything after it:
  - to redo tracking, delete `mr\` completely;
  - to redo detection, delete `det\` and `mr\`;
  - never delete `frames\` while a review of that window is in progress.
- **The review saves after every key** (`mr\track_review.json`). Quit with `q` at any time and start the same
  command to continue.
- **Do not run two windows at once.** The guard lock refuses a second heavy job.

## 7. Review, completeness and verified export

See `REVIEW.md`. In short:

```powershell
.\.venv\Scripts\python.exe scripts\run_review.py tracks   --dir work\<window>\mr     # tracks, intervals, completeness
.\.venv\Scripts\python.exe scripts\run_review.py baseline --dir work\<window>\mr     # timed from-scratch sample (once per window)
.\.venv\Scripts\python.exe scripts\run_review.py stats    --dir work\<window>\mr     # labour report
.\.venv\Scripts\python.exe scripts\run_review.py export   --dir work\<window>\mr --to work\verified_yolo
```

- `export` writes only frames you marked complete (`v`) in the review.
- YOLO labels use the 9-class Model 2 ontology. File names carry the `pedassist__` prefix.
- `exhaustive.json` declares the pedestrian classes and `aps_button` as fully labelled. Vehicle-signal boxes are
  dropped, because track review does not verify lamp colours.
- Unverified proposals are never exported.

## What is in the tool folder

| Path | Contents |
|---|---|
| `scripts\` | the tool. Default (v1) inference is identical to release m2_annot_v1, apart from the paths moved into `site.json` and the pinned model revisions. Added for the handoff: the review, baseline, stats and self-test tools, `--window` for the seven listed windows, and the opt-in candidate classifier `signal_classifier_v2d.py` |
| `configs\` | the frozen classifier v1 (hash-checked before every run); the experimental candidate v2D (opt-in, hash-checked); the seven Model 2 windows (`m2_dev_windows.json`); model pins and file hashes; the prompt vocabulary; the development / held-out session list; reference timings; the Model 3A export policy |
| `docs\LOLA_SIGNALS.md` | pipeline details and measured quality |
| `docs\REVIEW.md` | review instructions and what is recorded |
| `reports\` | public benchmark, profiling, optimisation and simulation summaries |

`--mode frames`, the first per-image version, needs the repository's labelme reviewer
(`models/hazards/experiments/model3_label_review.py`, branch `audit/model3-rgb-visual`) via `review_repo`.
