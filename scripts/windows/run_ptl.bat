@echo off
REM Step 6: download PTL (ImVisible) test images, wait for run_compare.bat, then evaluate signal state.
REM Runs from the repository root (two folders above this file). Logs go to artifacts\logs.
cd /d "%~dp0..\.."
if not exist artifacts\logs mkdir artifacts\logs
set PY=.venv\Scripts\python.exe
if "%PED_ASSIST_DATA_ROOT%"=="" (set DATA_ROOT=%CD%\artifacts\datasets) else (set DATA_ROOT=%PED_ASSIST_DATA_ROOT%)
set CSV=%DATA_ROOT%\baseline\raw\ptl\repo\Annotations\testing_file.csv
set IMG=%DATA_ROOT%\baseline\raw\ptl\images
echo ptl started %date% %time% > artifacts\logs\ptl_status.txt
echo [1/3] downloading PTL images >> artifacts\logs\ptl_status.txt
%PY% data\download\download.py --ptl > artifacts\logs\ptl_download.log 2>&1 || ( echo FAILED download >> artifacts\logs\ptl_status.txt & goto :end )
echo [2/3] waiting for comparison runs to finish >> artifacts\logs\ptl_status.txt
:wait
findstr /c:"DONE" artifacts\logs\compare_status.txt >nul 2>&1 || ( timeout /t 30 /nobreak >nul & goto :wait )
echo [3/3] evaluating >> artifacts\logs\ptl_status.txt
%PY% evaluation\benchmarks\ptl_signal_eval.py --weights artifacts\runs\infra\weights\best.pt --images %IMG% --csv %CSV% --imgsz 320 --out artifacts\logs\ptl_infra_n320.json > artifacts\logs\ptl_eval.log 2>&1
%PY% evaluation\benchmarks\ptl_signal_eval.py --weights artifacts\runs\cmp_n416\weights\best.pt --images %IMG% --csv %CSV% --imgsz 416 --out artifacts\logs\ptl_n416.json >> artifacts\logs\ptl_eval.log 2>&1
%PY% evaluation\benchmarks\ptl_signal_eval.py --weights artifacts\runs\cmp_n640\weights\best.pt --images %IMG% --csv %CSV% --imgsz 640 --out artifacts\logs\ptl_n640.json >> artifacts\logs\ptl_eval.log 2>&1
%PY% evaluation\benchmarks\ptl_signal_eval.py --weights artifacts\runs\cmp_s320\weights\best.pt --images %IMG% --csv %CSV% --imgsz 320 --out artifacts\logs\ptl_s320.json >> artifacts\logs\ptl_eval.log 2>&1
echo DONE %date% %time% >> artifacts\logs\ptl_status.txt
:end
echo finished %date% %time% >> artifacts\logs\ptl_status.txt
