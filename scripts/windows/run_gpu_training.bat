@echo off
REM ELE453 ped-assist: desktop GPU setup + BASELINE Model B training.
REM Runs from the repository root (two folders above this file). Logs go to artifacts\logs.
cd /d "%~dp0..\.."
if not exist artifacts\logs mkdir artifacts\logs
echo started %date% %time% > artifacts\logs\status.txt

if not exist .venv\Scripts\python.exe (
  echo [1/5] creating venv >> artifacts\logs\status.txt
  py -3.11 -m venv .venv > artifacts\logs\01_venv.log 2>&1 || python -m venv .venv >> artifacts\logs\01_venv.log 2>&1
  if not exist .venv\Scripts\python.exe ( echo FAILED venv >> artifacts\logs\status.txt & goto :end )
)
set PY=.venv\Scripts\python.exe

echo [2/5] installing torch cu128 + requirements >> artifacts\logs\status.txt
%PY% -m pip install --upgrade pip > artifacts\logs\02_pip.log 2>&1
%PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> artifacts\logs\02_pip.log 2>&1 || ( echo FAILED torch install >> artifacts\logs\status.txt & goto :end )
%PY% -m pip install -r requirements.txt >> artifacts\logs\02_pip.log 2>&1 || ( echo FAILED requirements >> artifacts\logs\status.txt & goto :end )

echo [3/5] cuda check + tests >> artifacts\logs\status.txt
%PY% -c "import torch; ok=torch.cuda.is_available(); print(torch.__version__, ok, torch.cuda.get_device_name(0) if ok else 'NO GPU'); assert ok" > artifacts\logs\03_cuda.log 2>&1 || ( echo FAILED cuda >> artifacts\logs\status.txt & goto :end )
%PY% -m pytest -q >> artifacts\logs\03_cuda.log 2>&1 || ( echo FAILED pytest >> artifacts\logs\status.txt & goto :end )

echo [4/5] quick run 3 epochs, 20pct >> artifacts\logs\status.txt
%PY% models\baseline\train_infra.py --epochs 3 --fraction 0.2 --device 0 > artifacts\logs\04_quick.log 2>&1 || ( echo FAILED quick run >> artifacts\logs\status.txt & goto :end )

echo [5/5] full run 80 epochs batch 32 >> artifacts\logs\status.txt
%PY% models\baseline\train_infra.py --epochs 80 --device 0 --batch 32 > artifacts\logs\05_full.log 2>&1 || ( echo FAILED full run >> artifacts\logs\status.txt & goto :end )
echo DONE %date% %time% >> artifacts\logs\status.txt

:end
echo finished %date% %time% >> artifacts\logs\status.txt
