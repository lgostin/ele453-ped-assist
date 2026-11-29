@echo off
REM Step 5: imgsz / model-size comparison. Main model in artifacts\runs\infra is untouched.
REM Runs from the repository root (two folders above this file). Logs go to artifacts\logs.
cd /d "%~dp0..\.."
if not exist artifacts\logs mkdir artifacts\logs
set PY=.venv\Scripts\python.exe
echo compare started %date% %time% > artifacts\logs\compare_status.txt
echo [1/3] yolov8n imgsz 416 >> artifacts\logs\compare_status.txt
%PY% models\baseline\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 416 --name cmp_n416 > artifacts\logs\cmp_n416.log 2>&1 || echo FAILED n416 >> artifacts\logs\compare_status.txt
echo [2/3] yolov8n imgsz 640 >> artifacts\logs\compare_status.txt
%PY% models\baseline\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 640 --name cmp_n640 > artifacts\logs\cmp_n640.log 2>&1 || echo FAILED n640 >> artifacts\logs\compare_status.txt
echo [3/3] yolov8s imgsz 320 >> artifacts\logs\compare_status.txt
%PY% models\baseline\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 320 --model yolov8s.pt --name cmp_s320 > artifacts\logs\cmp_s320.log 2>&1 || echo FAILED s320 >> artifacts\logs\compare_status.txt
echo DONE %date% %time% >> artifacts\logs\compare_status.txt
