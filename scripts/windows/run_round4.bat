@echo off
REM Round 4: combine the round-3 winners. Status: logs\r4_status.txt
REM   Model 2: YOLOv8s at 832 px (both capacity and input size helped in round 3)
REM   Model 1: LR-ASPP at 640 px, 60 epochs (512 px raised presence recall over 384 px)
cd /d "%~dp0\..\.."
if not exist logs mkdir logs
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\r4_status.txt
set P=%PED_ASSIST_DATA_ROOT%\prepared
set RC=artifacts\runs\context
set RS=artifacts\runs\signals
echo started %date% %time% > %ST%
echo [1/4] Model 2 train yolov8s 832 >> %ST%
%PY% -u models\signals\train.py --data %P%\signals_aps_v2\data.yaml --model yolov8s.pt --imgsz 832 --batch 16 --name yolov8s_832_masked_v2 > logs\r4_1_m2_train.log 2>&1 || ( echo FAILED m2 train >> %ST% & goto :m1 )
echo [2/4] Model 2 evaluate >> %ST%
%PY% -u models\signals\evaluate.py --weights %RS%\yolov8s_832_masked_v2\weights\best.pt --view %P%\signals_aps_v2 --imgsz 832 > logs\r4_2_m2_eval.log 2>&1 || echo FAILED m2 eval >> %ST%
:m1
echo [3/4] Model 1 train 640 px >> %ST%
%PY% -u models\context\train.py --seg seg_v2 --size 640 --epochs 60 --batch 12 --name lraspp_mbv3_all_640_v2 > logs\r4_3_m1_train.log 2>&1 || ( echo FAILED m1 train >> %ST% & goto :done )
echo [4/4] Model 1 evaluate >> %ST%
%PY% -u models\context\evaluate.py --weights %RC%\lraspp_mbv3_all_640_v2\best.pt > logs\r4_4_m1_eval.log 2>&1 || echo FAILED m1 eval >> %ST%
%PY% -u models\context\eval_seg.py --weights %RC%\lraspp_mbv3_all_640_v2\best.pt --seg seg_v2 --out %RC%\lraspp_mbv3_all_640_v2\cmp_on_seg_v2.json >> logs\r4_4_m1_eval.log 2>&1 || echo FAILED m1 eval_seg >> %ST%
:done
echo DONE >> %ST%
echo finished %date% %time% >> %ST%
