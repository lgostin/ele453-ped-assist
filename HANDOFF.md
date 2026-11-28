# Handoff: ELE 453 pedestrian crossing assistance

You are picking up a project that was started in another Claude session. Read
this file and `README.md` before doing anything.

## Who / what / when

- **Lola Gostin** (Syracuse EE) and **Daniel Mejia**, ELE 453/653 Image and
  Video Processing final project. **Due this week.** Prefer working results
  over extra features.
- System: a camera pipeline for visually impaired pedestrians at crossings.
  It finds the APS/pushbutton first, falls back to the pedestrian signal state,
  and announces only path-relevant hazards. It runs on a laptop CPU now and on
  a Google Coral Edge TPU later.
- **Daniel has the Coral.** Lola works on a Windows laptop with no Coral. All
  of Lola's work must run without it.
- Lola is learning this material. When you explain something, show each step,
  define symbols, and write any math so it renders.

## Decisions already made (don't reopen them)

1. **No Syracuse data collection.** The project uses public datasets only.
   Lola may record a few minutes of unlabeled phone video for the demo and a
   qualitative check, but nothing from it is labeled.
2. **Two models**, not one merged model:
   - **Model A:** pretrained COCO YOLOv8n for person/car/bus/truck/motorcycle/bicycle. No training.
   - **Model B:** fine-tuned YOLOv8n for `aps_button, ped_walk, ped_dont_walk, crosswalk`.

   The reason is that merged datasets have partial labels, so an unlabeled car
   would become "background" during training.
3. **PTL / ImVisible (Shanghai) is TEST ONLY.** It has image-level labels and
   no signal boxes. `eval/ptl_signal_eval.py` uses it as a never-seen-city test
   and reports the dangerous error rate (WALK predicted when the truth is
   DON'T WALK). Never add PTL, or a Roboflow copy of it, to training.
4. **Safety rule, enforced in code:** the system can only speak the sentences
   in `ped_assist/phrases.py`. Never add a phrase meaning "clear", "safe" or
   "no cars". The tests check this.
5. Free-space segmentation and OCR are **dropped** (they were stretch goals).

## What already works (verified in the other session)

- `python -m pytest -q` → 13 alert-logic tests pass.
- `python run.py --source video.mp4 --out debug.mp4` ran end to end with
  YOLOv8n on CPU: about 15 FPS at 640×480 and 64 ms per frame. It writes
  `alerts.csv` and a summary JSON.
- `data/merge_datasets.py` was tested on the **real Ampel-Pilot SQL
  annotations** (3696 images, 4311 boxes, red→`ped_dont_walk`,
  green→`ped_walk`) with placeholder images. Block splitting was checked: none
  of the 74 blocks crosses train/val/test.
- `train/train_infra.py` and `eval/ptl_signal_eval.py` ran on dummy data (the
  scripts work; the scores were meaningless).

## Not verified yet (start here)

- **No real images were downloaded.** The other environment couldn't reach
  Roboflow, S3, Hugging Face or Google Drive.
- `data/download.py` has never run for real. The Roboflow `version: null`
  ("latest version") logic is the most likely thing to break. If it fails, set
  explicit version numbers in `data/sources.yaml`.
- `train/export_edgetpu.py` was never run. It needs Linux x86-64 (WSL or
  Colab), not native Windows.
- The pycoral backend and `configs/pipeline_coral.yaml` are untested. They're
  Daniel's to run on the Coral.

## Plan, in order

1. **Environment (Windows).** Check `python --version` (3.10–3.12 is the
   safest for ultralytics) and `nvidia-smi` for a GPU. Then:
   `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt roboflow`
   With an NVIDIA GPU, install the CUDA build of torch from pytorch.org.
   Run `python -m pytest -q`.
2. **Roboflow key.** Ask Lola for it (roboflow.com → Settings → API Keys).
   Don't commit it. Use the `ROBOFLOW_API_KEY` environment variable.
3. **Download.** Run `python data/download.py`, then `--ampel` and `--ptl`.
   The Ampel set is a split zip (.zip/.z01/.z02/.z03). On Windows, join and
   extract it with 7-Zip (`7z x ampelpilot_dataset.zip`), or use WSL `zip -s 0`.
4. **Check the sources with your own eyes.** Look at about 20 images per
   Roboflow source (you can read images). Disable any source with
   elevator/door buttons or car traffic lights (`enabled: false`). Run
   `python data/merge_datasets.py --inspect` and check every class mapping.
5. **Merge.** Run `python data/merge_datasets.py` (`--link` saves disk space if
   symlinks work). Record the per-split, per-class counts table for the report.
6. **Quick sanity train.** Run
   `python train/train_infra.py --epochs 3 --fraction 0.1`. Then the full
   training: 60 epochs on a GPU, or on Google Colab if there's no GPU. On a
   CPU, use about 20–30 epochs at `--imgsz 320`.
7. **Evaluate.** Record test mAP per class (printed by the training script).
   Run `eval/ptl_signal_eval.py` on `testing_file.csv` (accuracy, reject rate,
   dangerous error rate).
8. **Demo run.** Run `python run.py --source <phone video> --out demo.mp4`.
   Record FPS, latency, alerts per minute, and repeated alerts.
9. **Export for Daniel.** Run `train/export_edgetpu.py` for both `infra` and
   `yolov8n` in WSL or Colab. Note how many ops the compiler log says were
   mapped to the Edge TPU. Send him `models/*.tflite` and `configs/pipeline_coral.yaml`.

## Things to watch out for

- `train_infra.py` sets `fliplr=0.0` on purpose. Mirroring would swap
  left/right direction cues.
- Newer ultralytics versions nest output under `runs/detect/...` unless
  `project` is an absolute path. The script already handles this. Keep it that
  way, because `configs/pipeline.yaml` expects `runs/infra/weights/best.pt`.
- Domain gap: the training signals are German or Chinese-style. US signals use
  a walking person and an orange hand, so expect worse results on Syracuse
  video. Write this up as a limitation and don't try to fix it this week.
- The alert thresholds are in `configs/pipeline.yaml` (`alerts:`). Tune them
  on the demo video if there are too many or too few alerts.
- Don't rewrite the architecture. Small fixes only. The deadline is this week.

## Report numbers to collect

| Proposal metric | Where it comes from |
|---|---|
| APS/pushbutton precision, recall, mAP | `train_infra.py` test output (`aps_button` row) |
| Signal state accuracy + unknown/reject | `eval/ptl_signal_eval.py` |
| False/repeated alerts per minute | `run.py` summary on demo video |
| Latency, FPS | `run.py` summary (CPU now, Coral from Daniel) |
| Quantization effect | `yolo val` on float vs INT8 vs edgetpu `.tflite` |
| Generalization | PTL (unseen city) + Ampel block-split test |
