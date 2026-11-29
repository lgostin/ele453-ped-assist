@echo off
REM Lola's subsystems: audit + prepare Daniel's datasets, check them against data/manifests,
REM then train Model 1 (crossing context, segmentation) and Model 2 (signals + APS, masked YOLO).
REM Progress: logs\pipeline_status.txt; one log per stage in logs\.
cd /d "%~dp0\..\.."
if not exist logs mkdir logs
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\pipeline_status.txt
echo started %date% %time%  data root %PED_ASSIST_DATA_ROOT% > %ST%

echo [1/9] audit (full decode, all cores but two) >> %ST%
%PY% -u data\audit\audit_datasets.py > logs\p1_audit.log 2>&1 || ( echo FAILED audit >> %ST% & goto :end )
echo [2/9] prepare Model 2 + Model 1 data >> %ST%
%PY% -u data\preparation\prepare_traffic_signals.py > logs\p2_prepare_signals.log 2>&1 || ( echo FAILED prepare signals >> %ST% & goto :end )
%PY% -u data\preparation\prepare_crossing_context.py > logs\p2_prepare_context.log 2>&1 || ( echo FAILED prepare context >> %ST% & goto :end )
echo [3/9] verify + compare with data/manifests >> %ST%
%PY% -u data\audit\verify_prepared.py > logs\p3_verify.log 2>&1 || echo verify reported problems >> %ST%
%PY% -u data\audit\compare_manifests.py > logs\p3_compare.log 2>&1 || echo manifests differ, see p3_compare.log >> %ST%
echo [4/9] tests >> %ST%
%PY% -m pytest -q > logs\p4_tests.log 2>&1 || echo tests FAILED >> %ST%
echo [5/9] build Model 2 view (signals + pushbuttons) >> %ST%
%PY% -u models\signals\build_dataset.py > logs\p5_build_signals.log 2>&1 || ( echo FAILED build signals >> %ST% & goto :m1 )
:m1
echo [6/9] train Model 1 >> %ST%
%PY% -u models\context\train.py > logs\m1_train.log 2>&1 || echo FAILED Model 1 >> %ST%
echo [7/9] train Model 2 >> %ST%
%PY% -u models\signals\train.py > logs\m2_train.log 2>&1 || echo FAILED Model 2 >> %ST%
echo [8/9] evaluate Model 2 >> %ST%
%PY% -u models\signals\evaluate.py --weights artifacts\runs\signals\yolov8n_640_masked\weights\best.pt > logs\m2_eval.log 2>&1 || echo FAILED Model 2 eval >> %ST%
echo [9/9] evaluate Model 1 (presence per source, latency) >> %ST%
%PY% -u models\context\evaluate.py --weights artifacts\runs\context\lraspp_mbv3_all_384\best.pt > logs\m1_eval.log 2>&1 || echo FAILED Model 1 eval >> %ST%
echo DONE >> %ST%
:end
echo finished %date% %time% >> %ST%
