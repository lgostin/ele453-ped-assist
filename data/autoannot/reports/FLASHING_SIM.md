# Flashing DON'T WALK and the multi-rate state logic (2026-12-02)

No public flashing pedestrian-signal video is available locally, and downloading one was not authorised. So the
sampling, bisection and interval logic was tested by simulation:
- the **real** `signal_multirate.py` `sample` / `refine` / `intervals` code was run on synthetic tracks
  (`scripts/flash_sim.py`; output in `runs/flash_sim/report.json`);
- no images were used.

**Synthetic track (10 fps)**
- WALK 5 s, then flashing DON'T WALK 10 s, then steady DON'T WALK 5 s.
- The flashing is 50–60 flashes per minute, 40–60 % lit duty, random phase. 100 random tracks per condition.

**Simulated classifier**
- lit hand → dont_walk; dark → dark; WALK → walk.
- With probability *e*, a frame's answer is replaced by a random wrong state (vehicle_signal, unreadable, dark,
  dont_walk or walk).
- *e* = 0 is a perfect classifier. The Chipotle window's frame-to-frame flip rate (17 %) is consistent with *e* ≈
  0.05–0.1.

| Sampling period | *e* | Flashing visible to the reviewer | Dark frames filled as steady DON'T WALK | Non-WALK frames given WALK (whole track, 100 tracks × 150 frames) | Intervals in 10 s of flashing (median) | Classifier calls per 20 s track (median) |
|---|---|---|---|---|---|---|
| 0.5 s (default) | 0 | 100/100 | 3.2 % | 0 | 41 | 85 |
| 0.5 s | 0.05 | 100/100 | 4.8 % | 90 (0.6 %) | 42 | 91 |
| 0.5 s | 0.10 | 100/100 | 4.8 % | 250 (1.7 %) | 46 | 97 |
| 0.2 s | 0 | 100/100 | 0.2 % | 0 | 51 | 121 |
| 0.2 s | 0.05 | 100/100 | 0.5 % | 123 (0.8 %) | 52 | 128 |
| 0.2 s | 0.10 | 100/100 | 0.5 % | 246 (1.6 %) | 54 | 135 |

**Findings**
- **The earlier aliasing worry is not borne out at real flash rates.** At about 1 Hz, consecutive 0.5 s samples fall
  on opposite flash phases most of the time, so bisection finds the flashes and the run is never shown as steady.
  Aliasing would need sampling at the flash period (for example 1 s).
- **Some dark frames are still filled as DON'T WALK.** A few short dark phases fall between two lit samples. That is
  3–5 % at 0.5 s and under 1 % at 0.2 s, which costs about 40 % more classifier calls.
- **False WALK comes almost entirely from wrong classifications, not from propagation.** With a perfect classifier
  there is none. In a check at *e* = 0.10 (60 tracks), 141 of 146 false-WALK frames were the wrongly classified
  sample frames themselves. Only 5 were filled between two samples that were both wrongly WALK. Filling needs two
  agreeing samples, so one wrong answer is never spread.
- **The real cost is review effort.** Each flash becomes its own interval, about 40 per 10 s of flashing per track.
  The review tool now offers `F` (flashing run), which settles a run of at least 3 consecutive short (≤ 1 s)
  dont_walk / unknown intervals as `unknown` with one key. In a synthetic test, 20 intervals were settled with one
  key, and the steady phases before and after were untouched. Per-flash labelling stays possible.
- **Limitation.** This is a simulation of the logic. Real dark-phase readability and the classifier's "nothing_lit"
  response are measured on public unlit heads in the crop-variant report (`dark_on_unlit`).
