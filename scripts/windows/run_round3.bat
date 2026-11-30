@echo off
REM Round 3 (overnight): bigger inputs / model on the v2 data. v2 runs are kept as the baselines.
REM   Model 1: LR-ASPP at 512 px, 60 epochs (targets small, distant crosswalks)
REM   Model 2: YOLOv8s at 640 (more capacity), then YOLOv8n at 832 (tiny signal boxes)
REM Status: logs\r3_status.txt
cd /d "%~dp0\..\.."
if not exist logs mkdir logs
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\r3_status.txt
set P=%PED_ASSIST_DATA_ROOT%\prepared
set RC=artifacts\runs\context
set RS=artifacts\runs\signals
echo started %date% %time% > %ST%

echo [1/6] Model 1 train 512 px >> %ST%
%PY% -u models\context\train.py --seg seg_v2 --size 512 --epochs 60 --name lraspp_mbv3_all_512_v2 > logs\r3_1_m1_train.log 2>&1 || ( echo FAILED m1 train >> %ST% & goto :m2 )
echo [2/6] Model 1 evaluate >> %ST%
%PY% -u models\context\evaluate.py --weights %RC%\lraspp_mbv3_all_512_v2\best.pt > logs\r3_2_m1_eval.log 2>&1 || echo FAILED m1 eval >> %ST%
%PY% -u models\context\eval_seg.py --weights %RC%\lraspp_mbv3_all_512_v2\best.pt --seg seg_v2 --out %RC%\lraspp_mbv3_all_512_v2\cmp_on_seg_v2.json >> logs\r3_2_m1_eval.log 2>&1 || echo FAILED m1 eval_seg >> %ST%

:m2
echo [3/6] Model 2 train yolov8s 640 >> %ST%
%PY% -u models\signals\train.py --data %P%\signals_aps_v2\data.yaml --model yolov8s.pt --name yolov8s_640_masked_v2 > logs\r3_3_m2s_train.log 2>&1 || ( echo FAILED m2s train >> %ST% & goto :m2n )
echo [4/6] Model 2 evaluate yolov8s >> %ST%
%PY% -u models\signals\evaluate.py --weights %RS%\yolov8s_640_masked_v2\weights\best.pt --view %P%\signals_aps_v2 > logs\r3_4_m2s_eval.log 2>&1 || echo FAILED m2s eval >> %ST%

:m2n
echo [5/6] Model 2 train yolov8n 832 >> %ST%
%PY% -u models\signals\train.py --data %P%\signals_aps_v2\data.yaml --imgsz 832 --batch 24 --name yolov8n_832_masked_v2 > logs\r3_5_m2n_train.log 2>&1 || ( echo FAILED m2n train >> %ST% & goto :done )
echo [6/6] Model 2 evaluate yolov8n 832 >> %ST%
%PY% -u models\signals\evaluate.py --weights %RS%\yolov8n_832_masked_v2\weights\best.pt --view %P%\signals_aps_v2 --imgsz 832 > logs\r3_6_m2n_eval.log 2>&1 || echo FAILED m2n eval >> %ST%
:done
echo DONE >> %ST%
echo finished %date% %time% >> %ST%
