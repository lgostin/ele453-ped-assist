@echo off
REM Step 5: imgsz / model-size comparison. Main model in runs\infra is untouched.
cd /d C:\ele453project\ped-assist
set PY=.venv\Scripts\python.exe
echo compare started %date% %time% > logs\compare_status.txt
echo [1/3] yolov8n imgsz 416 >> logs\compare_status.txt
%PY% train\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 416 --name cmp_n416 > logs\cmp_n416.log 2>&1 || echo FAILED n416 >> logs\compare_status.txt
echo [2/3] yolov8n imgsz 640 >> logs\compare_status.txt
%PY% train\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 640 --name cmp_n640 > logs\cmp_n640.log 2>&1 || echo FAILED n640 >> logs\compare_status.txt
echo [3/3] yolov8s imgsz 320 >> logs\compare_status.txt
%PY% train\train_infra.py --epochs 80 --device 0 --batch 32 --imgsz 320 --model yolov8s.pt --name cmp_s320 > logs\cmp_s320.log 2>&1 || echo FAILED s320 >> logs\compare_status.txt
echo DONE %date% %time% >> logs\compare_status.txt
