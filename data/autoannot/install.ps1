# Model 2 annotation tool: install into this folder (Windows PowerShell 5.1 or 7). Everything stays inside the folder.
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 [-Python <path to python 3.11 exe>] [-SkipModels]
param([string]$Python = "", [switch]$SkipModels)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
foreach ($d in "cache\pip", "cache\hf", "cache\tmp", "cache\torch", "work", "tools") { New-Item -ItemType Directory -Force (Join-Path $Root $d) | Out-Null }
$env:PIP_CACHE_DIR = "$Root\cache\pip"; $env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$env:TMP = "$Root\cache\tmp"; $env:TEMP = "$Root\cache\tmp"; $env:HF_HUB_DISABLE_TELEMETRY = "1"; $env:PYTHONUTF8 = "1"
if (-not $Python) { $Python = (& py -3.11 -c "import sys; print(sys.executable)").Trim() }
$ver = (& $Python -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
if ($ver -ne "3.11") { throw "Python 3.11 is required (found $ver at $Python)" }
Write-Host "Python: $Python"

Write-Host "== tool environment (.venv)"
if (-not (Test-Path "$Root\.venv\Scripts\python.exe")) { & $Python -m venv "$Root\.venv" }
& "$Root\.venv\Scripts\python.exe" -m pip install --upgrade pip
if ($LASTEXITCODE) { throw "pip upgrade failed" }
& "$Root\.venv\Scripts\python.exe" -m pip install -r "$Root\requirements.txt"
if ($LASTEXITCODE) { throw "requirements install failed" }

Write-Host "== isolated labelme 5.5.0 (tools\labelme-5.5.0\venv)"
$lm = "$Root\tools\labelme-5.5.0\venv"
if (-not (Test-Path "$lm\Scripts\python.exe")) { & $Python -m venv $lm }
& "$lm\Scripts\python.exe" -m pip install -r "$Root\requirements-labelme.txt"
if ($LASTEXITCODE) { throw "labelme install failed" }

if (-not (Test-Path "$Root\site.json")) { Copy-Item "$Root\site.example.json" "$Root\site.json"; Write-Host "created site.json: EDIT data_root" }

if (-not $SkipModels) {
  Write-Host "== models (about 9.6 GB, pinned revisions, verified)"
  & "$Root\.venv\Scripts\python.exe" -I "$Root\scripts\fetch_models.py"
  if ($LASTEXITCODE) { throw "model download or verification failed: run scripts\fetch_models.py again" }
}
Write-Host "Done. Next: edit site.json (data_root), then run:  .\.venv\Scripts\python.exe scripts\selftest.py --gpu"
