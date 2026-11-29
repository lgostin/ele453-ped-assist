# Coral Edge TPU deployment

**Owner:** pending team confirmation (Daniel has the Coral device). **Status:** the export script
and config are written but **untested**. Neither the Edge TPU export nor the pycoral path has been run.

## Export (Linux x86-64 only: WSL or Colab; native Windows cannot run the Edge TPU compiler)

```bash
python scripts/restore_baseline_weights.py
python deployment/coral/export_edgetpu.py --weights artifacts/weights/baseline/infra_yolov8n_320/best.pt --name infra
python deployment/coral/export_edgetpu.py --weights yolov8n.pt --name yolov8n
```

The script writes to `artifacts/exports/`:

| File | Meaning |
|---|---|
| `<name>_float32.tflite` | float baseline (CPU) |
| `<name>_full_integer_quant.tflite` | INT8 (CPU) |
| `<name>_full_integer_quant_edgetpu.tflite` | INT8 compiled for the Edge TPU |

Check the compiler log for how many ops were "Mapped to Edge TPU". Ops that are not mapped run on the host CPU.
To measure the quantization effect, run `yolo val model=<file> data=<data root>/baseline/merged/data.yaml split=test imgsz=320` on each file.

## Run on the Coral host

```bash
pip install tflite-runtime        # plus libedgetpu1-std; pycoral needs Python <= 3.9
python run.py --config configs/runtime/coral.yaml --source 0 --speech espeak
```

`configs/runtime/coral.yaml` expects the exported files in `artifacts/exports/`. Copy them there on the device.
