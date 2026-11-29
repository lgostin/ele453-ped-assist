@echo off
REM ELE453 ped-assist: desktop GPU setup + training. Logs go to logs\
cd /d C:\ele453project\ped-assist
if not exist logs mkdir logs
echo started %date% %time% > logs\status.txt

if not exist .venv\Scripts\python.exe (
  echo [1/5] creating venv >> logs\status.txt
  py -3.11 -m venv .venv > logs\01_venv.log 2>&1 || python -m venv .venv >> logs\01_venv.log 2>&1
  if not exist .venv\Scripts\python.exe ( echo FAILED venv >> logs\status.txt & goto :end )
)
set PY=.venv\Scripts\python.exe

echo [2/5] installing torch cu128 + requirements >> logs\status.txt
%PY% -m pip install --upgrade pip > logs\02_pip.log 2>&1
%PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> logs\02_pip.log 2>&1 || ( echo FAILED torch install >> logs\status.txt & goto :end )
%PY% -m pip install -r requirements.txt >> logs\02_pip.log 2>&1 || ( echo FAILED requirements >> logs\status.txt & goto :end )

echo [3/5] cuda check + tests >> logs\status.txt
%PY% -c "import torch; ok=torch.cuda.is_available(); print(torch.__version__, ok, torch.cuda.get_device_name(0) if ok else 'NO GPU'); assert ok" > logs\03_cuda.log 2>&1 || ( echo FAILED cuda >> logs\status.txt & goto :end )
%PY% -m pytest -q >> logs\03_cuda.log 2>&1 || ( echo FAILED pytest >> logs\status.txt & goto :end )

echo [4/5] quick run 3 epochs, 20pct >> logs\status.txt
%PY% train\train_infra.py --epochs 3 --fraction 0.2 --device 0 > logs\04_quick.log 2>&1 || ( echo FAILED quick run >> logs\status.txt & goto :end )

echo [5/5] full run 80 epochs batch 32 >> logs\status.txt
%PY% train\train_infra.py --epochs 80 --device 0 --batch 32 > logs\05_full.log 2>&1 || ( echo FAILED full run >> logs\status.txt & goto :end )
echo DONE %date% %time% >> logs\status.txt

:end
echo finished %date% %time% >> logs\status.txt
