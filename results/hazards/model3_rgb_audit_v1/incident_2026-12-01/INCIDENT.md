# Resource incident, 2026-12-01 17:23-17:27 (Model 3A / 3B visual audit)

- Cause: `tools/audit_tools.py` `tiles_for()` (targeted `frames` command) decoded EVERY frame between the first and the
  last requested time into a Python list at full resolution (1440 x 1920 x 3 = 8.3 MB each):
  `images = list(wv.read_frames(video, t_first, last - first + 1, 1440))`. Targets spread over a whole walk meant
  tens of thousands of frames. Two such processes (day, night) ran at once, outside any resource monitor.
- Effect: system RAM 22 % -> 100 % between 17:23:16 and 17:24:13 (render_resources_day.csv), 0 GB available;
  paging up to ~505,000 pages/s; pagefile (C:\pagefile.sys) peak usage 111,743 MB; 142.19 GB written to
  PhysicalDrive3 = Samsung SSD 990 PRO 4TB (C:, system and pagefile drive) 17:24:14-17:27:34, up to 1.44 GB/s
  (disk_activity.csv). 15.9 GB on PhysicalDrive4 (<path>) over the whole 31.7 min log were the videos and caches.
- Response: resource_monitor.py --suspend suspended the monitored render job (2.0 GB, not the cause) on heavy paging;
  the night render's preflight refused to start. The two sheet processes completed and exited; no unrelated
  process was stopped. Fix: one seek and one decoded frame per tile (memory bounded by the number of tiles).
  The render was resumed under a watchdog (render_day_resumed_watch.csv), the night render ran after --check.
- After: RAM 9.6 % used, pagefile 2.4 GB in use, 0 page writes/s, no audit process left. SS<user path>Healthy / OK, wear 0 %,
  41 C, no error counters (Get-StorageReliabilityCounter); host-write totals need admin or smartmontools (not installed).
