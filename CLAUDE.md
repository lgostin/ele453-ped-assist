# Project instructions

Read `HANDOFF.md` first. It has the project context, the decisions already
made, what's verified and the step-by-step plan. The deadline is this week, so
keep changes small and get results.

- Lola is on Windows. Use PowerShell syntax, and activate the venv with `.venv\Scripts\activate`.
- Run `python -m pytest -q` after any change to `ped_assist/`.
- Never add a spoken phrase that says or implies "clear", "safe" or "no cars" (see `ped_assist/phrases.py`).
- Never put the Roboflow API key in a file. Use the `ROBOFLOW_API_KEY` environment variable.
- Explain steps in full, and write math so it renders. Lola is learning this material.
