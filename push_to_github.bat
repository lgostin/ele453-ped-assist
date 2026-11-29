@echo off
REM Create a PRIVATE GitHub repo with the logged-in gh account and push this project.
cd /d C:\ele453project\ped-assist
set LOG=logs\github.log
echo started %date% %time% > %LOG%
where git >> %LOG% 2>&1 || ( echo FAILED: git not on PATH >> %LOG% & goto :end )
where gh >> %LOG% 2>&1 || ( echo FAILED: gh not on PATH >> %LOG% & goto :end )
gh auth status >> %LOG% 2>&1 || ( echo FAILED: gh not logged in >> %LOG% & goto :end )
for /f %%i in ('gh api user --jq .login') do set GHUSER=%%i
echo gh user: %GHUSER% >> %LOG%

git config user.email >nul 2>&1 || (
  git config user.name "Lola Gostin"
  git config user.email "%GHUSER%@users.noreply.github.com"
  echo set local git identity >> %LOG%
)

git add -A >> %LOG% 2>&1
git add -f results\infra_yolov8n_320\best.pt >> %LOG% 2>&1
git status --short >> %LOG% 2>&1
git commit -q -m "Desktop GPU training results, comparison/PTL scripts, proposal docs, README vs proposal" -m "Model B (yolov8n, 320) trained on RTX 5060 Ti: test mAP50 0.829. Adds run_gpu_training/run_compare/run_ptl .bat files, --name option in train_infra.py, results/infra_yolov8n_320 (metrics + best.pt), docs/proposal, and a README comparing the implementation with the proposal." -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01QuKfyAvJReEXuYBjTcicM4" >> %LOG% 2>&1 || ( echo FAILED commit >> %LOG% & goto :end )

git remote get-url origin >nul 2>&1 && (
  git push -u origin HEAD >> %LOG% 2>&1 || ( echo FAILED push >> %LOG% & goto :end )
) || (
  gh repo create ele453-ped-assist --private --description "ELE 453/653 final project: edge-accelerated pedestrian crossing assistance (Lola Gostin, Daniel Mejia)" --source . --remote origin --push >> %LOG% 2>&1 || ( echo FAILED repo create >> %LOG% & goto :end )
)
gh repo view --json url,visibility --jq ".url + \"  \" + .visibility" >> %LOG% 2>&1
echo DONE >> %LOG%
:end
echo finished %date% %time% >> %LOG%
