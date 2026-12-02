"""Verification probe for guarded_run.py (small and safe): each process reports whether it runs inside a Job Object;
the grandchild tries to allocate --alloc-mb, which must fail when the job cap is lower. No system-wide pressure."""
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys

k32 = ctypes.WinDLL("kernel32")
k32.GetCurrentProcess.restype = wt.HANDLE
k32.IsProcessInJob.argtypes = [wt.HANDLE, wt.HANDLE, ctypes.POINTER(wt.BOOL)]


def in_job():
    r = wt.BOOL()
    k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(r))
    return bool(r.value)


level, alloc_mb = int(sys.argv[1]), int(sys.argv[2])
print(f"level {level} pid {os.getpid()} in_job={in_job()}", flush=True)
if level < 2:
    subprocess.run([sys.executable, __file__, str(level + 1), str(alloc_mb)], check=False)
else:
    try:
        block = bytearray(alloc_mb * 2**20)          # committed at once
        print(f"level {level}: allocated {alloc_mb} MB (NOT capped)", flush=True)
        del block
    except MemoryError:
        print(f"level {level}: MemoryError for {alloc_mb} MB (cap enforced)", flush=True)
