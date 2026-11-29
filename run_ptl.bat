@echo off
REM Step 6: download PTL (ImVisible) test images, wait for run_compare.bat, then evaluate signal state.
cd /d C:\ele453project\ped-assist
set PY=.venv\Scripts\python.exe
set CSV=datasets\raw\ptl\repo\Annotations\testing_file.csv
set IMG=datasets\raw\ptl\images
echo ptl started %date% %time% > logs\ptl_status.txt
echo [1/3] downloading PTL images >> logs\ptl_status.txt
%PY% data\download.py --ptl > logs\ptl_download.log 2>&1 || ( echo FAILED download >> logs\ptl_status.txt & goto :end )
echo [2/3] waiting for comparison runs to finish >> logs\ptl_status.txt
:wait
findstr /c:"DONE" logs\compare_status.txt >nul 2>&1 || ( timeout /t 30 /nobreak >nul & goto :wait )
echo [3/3] evaluating >> logs\ptl_status.txt
%PY% eval\ptl_signal_eval.py --weights runs\infra\weights\best.pt --images %IMG% --csv %CSV% --imgsz 320 --out logs\ptl_infra_n320.json > logs\ptl_eval.log 2>&1
%PY% eval\ptl_signal_eval.py --weights runs\cmp_n416\weights\best.pt --images %IMG% --csv %CSV% --imgsz 416 --out logs\ptl_n416.json >> logs\ptl_eval.log 2>&1
%PY% eval\ptl_signal_eval.py --weights runs\cmp_n640\weights\best.pt --images %IMG% --csv %CSV% --imgsz 640 --out logs\ptl_n640.json >> logs\ptl_eval.log 2>&1
%PY% eval\ptl_signal_eval.py --weights runs\cmp_s320\weights\best.pt --images %IMG% --csv %CSV% --imgsz 320 --out logs\ptl_s320.json >> logs\ptl_eval.log 2>&1
echo DONE %date% %time% >> logs\ptl_status.txt
:end
echo finished %date% %time% >> logs\ptl_status.txt
