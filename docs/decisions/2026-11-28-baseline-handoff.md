> **Historical record** (moved from `HANDOFF.md` during the 2026-11-28 repository refactor;
> text below unchanged). It describes the two-model baseline. For the current architecture see
> `ARCHITECTURE.md`; for current paths see `README.md`. Path changes since then:
> `train/` → `models/baseline/`, `eval/` → `evaluation/benchmarks/`, `tools/` → `data/audit/`,
> `data/download.py` → `data/download/download.py`, `data/merge_datasets.py` →
> `data/preparation/merge_baseline.py`, `datasets/raw|merged` → `<data root>/baseline/raw|merged`,
> `runs/` → `artifacts/runs/`, `models/*.tflite` → `artifacts/exports/`,
> `configs/pipeline*.yaml` → `configs/runtime/{desktop,coral}.yaml`, `*.bat` → `scripts/windows/`.

# Handoff: ELE 453 pedestrian crossing assistance (status as of Sat 2026-11-28, 6:30 pm)

**For the Claude session on the RTX 5060 Ti desktop.** The previous session
worked on Lola's laptop (`laptop-9ekm59bn`, `C:\ele453project`). It couldn't
reach the desktop, so the work moves to you. Read this whole document first.

## Context

- **Project:** ELE 453/653 Image and Video Processing final project by Lola
  Gostin and Daniel Mejia. **It's due this week.** Working results matter more
  than features.
- **The system:** a camera pipeline that helps visually impaired pedestrians at
  crossings. It finds the APS pushbutton first, falls back to the pedestrian
  signal state, and announces only path-relevant hazards. The project spec is
  `Final Video and Image processing project.pdf` in this Project.
- **Hardware:** Daniel has the Coral Edge TPU. Lola's laptop has no NVIDIA GPU.
  **The desktop's RTX 5060 Ti (16 GB) is for training only.** Lola uses that
  card for other work too, so keep batch sizes reasonable and don't leave jobs
  running for no reason.
- **How to explain:** Lola is learning this material. Show every step, define
  symbols, write math so it renders, and use visuals where they help.

## Getting the code and data onto the desktop

Lola copies `C:\ele453project\ped-assist-transfer.zip` from the laptop to the
desktop (USB, network share, Sync, or similar). It contains the repo (git
history included) and `datasets/merged/` (the finished training set, about
240 MB). It does **not** contain `.venv`, the raw downloads, or the Roboflow
key.

On the desktop, after unzipping:
1. `datasets/merged/data.yaml` stores an **absolute path from the laptop**
   (`C:\ele453project\ped-assist\datasets\merged`). Edit its `path:` line to
   the new location, or training won't find the images.
2. **Make the environment.** RTX 50-series cards need PyTorch built for
   CUDA 12.8 or newer. Older builds install fine and then fail as soon as
   training starts.
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   .\.venv\Scripts\python.exe -m pytest -q      # expect 13 passed
   ```
3. If the remote shell bridge times out (about 140 s on the laptop), start long
   jobs in the background with `Start-Process` and a log file. The laptop
   setup used a `bg.ps1` wrapper for this.

## Decisions already made (don't reopen them)

1. **Public datasets only.** No Syracuse data collection. Lola may record
   unlabeled phone video for the demo.
2. **Two models.**
   - **Model A:** pretrained COCO `yolov8n.pt` (people and vehicles), with no training.
   - **Model B:** fine-tuned for `aps_button, ped_walk, ped_dont_walk, crosswalk`.
3. **PTL / ImVisible (Shanghai) is TEST ONLY.** It's never used for training.
   `eval/ptl_signal_eval.py` reports accuracy, reject rate and the **dangerous
   error** rate (WALK predicted when the truth is DON'T WALK).
4. **Safety rule in code:** the system can only speak what's in
   `ped_assist/phrases.py`. Never add a phrase meaning "clear", "safe" or
   "no cars". The tests enforce this.
5. Segmentation and OCR are dropped.

## What happened on the laptop today (data)

| Source | Status | Notes |
|---|---|---|
| Roboflow `garbage-y0auo/ped-push-button` | **used** | Actually a ~200-class US street-asset set from a car camera. Only `PED_PUSHBUTTON` → `aps_button` is kept. It had no val split, so 15% of photos were carved out, grouped by original photo (each photo has 3 augmented copies named `<orig>.rf.<hash>`). |
| Roboflow `detection-abvhl/crosswalk_traffic_lights` (Korea) | **used** | G/R pedestrian signal + zebra crossing; checked visually and correct. |
| Roboflow `uci-senior-project/pedestrian-signals` (US) | **used**, new | US walk person / orange hand; labels correct. Many images are photos of a laptop screen taken with a fisheye camera. That's a limitation to mention in the report. |
| Roboflow `it-xeoi4/crosswalk-tl4e7` | disabled | Boxes don't line up with crosswalks. |
| Ampel-Pilot (Germany) | disabled | The S3 image download returns 404 (dead link). |
| PTL / ImVisible | downloaded on the laptop | Test set only. **Not in the transfer zip** (~0.8 GB). To evaluate on the desktop, re-download it with `data/download.py --ptl` (Hugging Face mirror). The annotation CSVs come from `git clone https://github.com/samuelyu2002/ImVisible`; Windows git couldn't reach GitHub on the laptop, so check whether it can on the desktop. |

**Pushbutton size fix (important).** In the source photos the median button is
1.5% of the frame, which is **4.7 px at 320 input** and can't be detected.
`merge_datasets.py` now **crops around a button at a random 3–5× zoom**
(`zoom: [3.0, 5.0]` in `sources.yaml`, function `zoom_crop()`). That
imitates the user standing near the pole. The expected button size after
cropping is about 15–25 px at 320. **This hasn't been measured on the
merged data yet; do it first** (see "Next steps").

**Class-guess bug fixed.** The automatic class-name guesser used to treat the
single letters `r`/`g` as red/green. Sign codes like `NO PARKING_R7-1` would
have become `ped_dont_walk`. Those tokens are removed, and every source now
has an explicit `map:`.

### Merged dataset (`datasets/merged`, built 6:25 pm)

| split | images | aps_button | ped_walk | ped_dont_walk | crosswalk |
|---|---|---|---|---|---|
| train | 4270 | 1907 | 1196 | 1100 | 809 |
| val | 633 | 306 | 116 | 152 | 246 |
| test | 273 | 111 | 63 | 76 | 122 |

## What has NOT been done

- No real training run yet. On the CPU it would have taken 2–3 hours, so it
  moved to the GPU.
- The pushbutton size after zoom hasn't been measured.
- The Edge TPU export hasn't been run. It needs Linux x86-64 (WSL or Colab);
  native Windows can't do it.
- The pycoral / Coral path is untested. That's Daniel's to run.

## Next steps (in order)

1. Set up the environment (above) and confirm `torch.cuda.is_available()` is `True`.
2. **Check the zoom result.** For train labels of
   `ped_push_button__*`, class 0, print p10/median/p90 of
   `max(w, h) × 320`. Also make a contact sheet:
   `$env:SHEET_FILTER="ped_push_button"; python tools/contact_sheet.py datasets/merged out.jpg 16`
   (`contact_sheet.py` reads the merged `images/<split>/` layout) and look at
   it. If the median is still under about 12 px, train at `--imgsz 416` or 640.
3. **Quick run:** `python train/train_infra.py --epochs 3 --fraction 0.2 --device 0`.
4. **Full run:** `python train/train_infra.py --epochs 80 --device 0 --batch 32`.
   Patience 15 is already set. Record per-class AP50 on the test set (printed
   at the end).
5. **If there's time, compare** `--imgsz 320` vs `416`/`640`, and
   `--model yolov8n.pt` vs `yolov8s.pt`. Report accuracy against latency,
   because the Coral needs a small model.
6. **PTL evaluation:** run `eval/ptl_signal_eval.py` with `--csv` pointed at
   `testing_file.csv`.
7. **Demo:** `python run.py --source <phone video> --out demo.mp4` with both
   models. Get the numbers from the summary JSON.
8. **Export for Daniel** with `train/export_edgetpu.py` in WSL or Colab, then
   send him `models/*_edgetpu.tflite` and `configs/pipeline_coral.yaml`.
9. Copy `runs/infra/weights/best.pt` back to the laptop
   (`C:\ele453project\ped-assist\runs\infra\weights\`) if Lola wants to run
   demos there.

## Watch out for

- `train_infra.py` sets `fliplr=0.0` on purpose (mirroring would swap left/right cues).
- It also passes an absolute `project=` path, so weights land in
  `runs/infra/weights/best.pt`. `configs/pipeline.yaml` expects that path.
- **Partial labels:** pushbutton photos also contain unlabeled pedestrian
  signals, so they count as background during training. Mention this in the
  report as a limitation. Don't try to fix it this week.
- The Roboflow key isn't in the zip. It's in `C:\ele453project\.roboflow_key`
  on the laptop. Lola can copy it if downloads are needed. Never put it in a
  repo file or in chat output; load it into `ROBOFLOW_API_KEY` from the file.

## Numbers for the report

| Proposal metric | Source |
|---|---|
| APS/pushbutton precision, recall, mAP | `train_infra.py` test output |
| Signal state accuracy, reject rate, dangerous errors | `eval/ptl_signal_eval.py` |
| False/repeated alerts per minute | `run.py` summary on demo video |
| Latency / FPS | `run.py` summary (CPU, GPU, and Coral from Daniel) |
| Quantization effect | `yolo val` on float vs INT8 vs edgetpu `.tflite` |
| Generalization | PTL (unseen city) |
