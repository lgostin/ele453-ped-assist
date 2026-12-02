#!/usr/bin/env python3
"""Start labelme 5.5.0 from its own venv, with its state kept inside the tool folder.

  artifacts\\tools\\labelme-5.5.0\\venv\\Scripts\\python.exe scripts\\labelme_isolated.py <candidate folder | one .json>

**Isolation:**
- **Config:** labelme writes `~/.labelmerc`, and gdown caches under `~`. The home folder (USERPROFILE / HOME) is
  redirected, for this process only, to `<tool>/home`.
- **Qt settings:** these would go to the Windows registry; here they go to `<tool>/home/labelme_settings.ini`.
- **Network:** nothing is uploaded. Only the optional AI polygon modes download model files, and boxes don't need them.
"""
import os
import sys
from pathlib import Path

TOOL = Path(sys.executable).resolve().parents[2]          # <tool>/venv/Scripts/python.exe -> <tool>
HOME = TOOL / "home"
HOME.mkdir(exist_ok=True)
os.environ["USERPROFILE"] = os.environ["HOME"] = str(HOME)

from qtpy import QtCore  # noqa: E402


class IniSettings(QtCore.QSettings):
    def __init__(self, *args):            # labelme calls QSettings("labelme", "labelme")
        super().__init__(str(HOME / "labelme_settings.ini"), QtCore.QSettings.IniFormat)


QtCore.QSettings = IniSettings
target = Path(sys.argv[1]).resolve()                   # a whole folder, or one annotation opened by the reviewer
folder = target if target.is_dir() else target.parent
sys.argv = ["labelme", str(target), "--labels", str(folder / "labels.txt"), "--flags", str(folder / "flags.txt"),
            "--nodata", "--autosave", "--output", str(folder)]
from labelme.__main__ import main  # noqa: E402

main()
