@echo off
REM Model 2 v2: re-audit (adds UCI, imagelable-a, Combined Proj), prepare traffic_signals/yolo_v2,
REM build signals_aps_v2 (+ Combined Proj pushbuttons), train masked YOLOv8n, evaluate v2 and v1 on the v2 view.
REM v1 outputs are not touched. Progress: logs\v2_status.txt
cd /d "%~dp0\..\.."
if not exist logs mkdir logs
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\v2_status.txt
set P=%PED_ASSIST_DATA_ROOT%\prepared
echo started %date% %time% > %ST%
echo [1/6] audit (all datasets) >> %ST%
%PY% -u data\audit\audit_datasets.py > logs\v2_1_audit.log 2>&1 || ( echo FAILED audit >> %ST% & goto :end )
echo [2/6] prepare traffic_signals v2 >> %ST%
%PY% -u data\preparation\prepare_traffic_signals.py --version v2 > logs\v2_2_prepare.log 2>&1 || ( echo FAILED prepare >> %ST% & goto :end )
echo [3/6] build signals_aps_v2 >> %ST%
%PY% -u models\signals\build_dataset.py --signals %P%\traffic_signals\yolo_v2 --out %P%\signals_aps_v2 --combined > logs\v2_3_build.log 2>&1 || ( echo FAILED build >> %ST% & goto :end )
if "%1"=="nobuild" goto :end
echo [4/6] train Model 2 v2 >> %ST%
%PY% -u models\signals\train.py --data %P%\signals_aps_v2\data.yaml --name yolov8n_640_masked_v2 > logs\v2_4_train.log 2>&1 || ( echo FAILED train >> %ST% & goto :end )
echo [5/6] evaluate v2 >> %ST%
%PY% -u models\signals\evaluate.py --weights artifacts\runs\signals\yolov8n_640_masked_v2\weights\best.pt --view %P%\signals_aps_v2 > logs\v2_5_eval.log 2>&1 || echo FAILED eval v2 >> %ST%
echo [6/6] evaluate v1 weights on the v2 view >> %ST%
%PY% -u models\signals\evaluate.py --weights artifacts\weights\signals\yolov8n_640_masked\best.pt --view %P%\signals_aps_v2 --out artifacts\runs\signals\v1_on_v2view > logs\v2_6_eval_v1.log 2>&1 || echo FAILED eval v1 >> %ST%
echo DONE >> %ST%
:end
echo finished %date% %time% >> %ST%
