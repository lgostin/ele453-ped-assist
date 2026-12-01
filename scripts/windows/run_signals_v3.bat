@echo off
REM Model 2 retrain with the corrected class-loss mask (models/hazards/masked_loss.py, mosaic off), YOLOv8s 640,
REM same data as v2 (prepared/signals_aps_v2). Compare against yolov8s_640_masked_v2. Status: logs\v3_status.txt
cd /d "%~dp0\..\.."
if not exist logs mkdir logs
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\v3_status.txt
set P=%PED_ASSIST_DATA_ROOT%\prepared
set RUN=artifacts\runs\signals\yolov8s_640_anchor_v2
echo started %date% %time% > %ST%
echo [1/2] train >> %ST%
REM resource_monitor.py gates on 14 GB free RAM (sized for a 94 GB workstation); this 32 GB desktop runs
REM the job directly, as for the earlier Model 2 runs
%PY% -u models\signals\train.py --data %P%\signals_aps_v2\data.yaml --model yolov8s.pt --loss anchor --name yolov8s_640_anchor_v2 > logs\v3_1_train.log 2>&1 || ( echo FAILED train >> %ST% & goto :end )
echo [2/2] evaluate >> %ST%
%PY% -u models\signals\evaluate.py --weights %RUN%\weights\best.pt --view %P%\signals_aps_v2 > logs\v3_2_eval.log 2>&1 || echo FAILED eval >> %ST%
echo DONE >> %ST%
:end
echo finished %date% %time% >> %ST%
