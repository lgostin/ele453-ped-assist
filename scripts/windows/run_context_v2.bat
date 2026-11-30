@echo off
REM Model 1 v2: build seg_v2 (seg_v1 + Roboflow crosswalk sets), train LR-ASPP, evaluate. Status: logs\cv2_status.txt
cd /d "%~dp0\..\.."
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
set PY=.venv\Scripts\python.exe
set ST=logs\cv2_status.txt
echo started %date% %time% > %ST%
echo [1/3] build seg_v2 >> %ST%
%PY% -u models\context\build_seg_v2.py > logs\cv2_1_build.log 2>&1 || ( echo FAILED build >> %ST% & goto :end )
if "%1"=="nobuild" goto :end
echo [2/3] train >> %ST%
%PY% -u models\context\train.py --seg seg_v2 --name lraspp_mbv3_all_384_v2 > logs\cv2_2_train.log 2>&1 || ( echo FAILED train >> %ST% & goto :end )
echo [3/3] evaluate presence + latency >> %ST%
%PY% -u models\context\evaluate.py --weights artifacts\runs\context\lraspp_mbv3_all_384_v2\best.pt > logs\cv2_3_eval.log 2>&1 || echo FAILED eval >> %ST%
echo DONE >> %ST%
:end
echo finished %date% %time% >> %ST%
