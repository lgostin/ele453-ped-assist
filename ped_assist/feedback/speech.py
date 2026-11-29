"""Speech output with a priority queue.

Only one message can be spoken at a time, so new alerts wait in a queue:
the most important (lowest priority number) goes next, and anything older
than `max_age_s` is dropped because it would describe a scene that no
longer exists. Speaking time is estimated from word count so offline runs
behave like a real speaker would.

Backends: "print" (default), "espeak" (Linux / Raspberry Pi), "pyttsx3", "none".
"""
from __future__ import annotations

import shutil
import subprocess
from typing import List, Optional

from ..alerts.phrases import check
from ..contracts.types import Alert


def est_duration(msg: str) -> float:
    return 0.3 + 0.33 * len(msg.split())


class Speaker:
    def __init__(self, backend: str = "print", max_age_s: float = 1.5):
        self.backend = backend
        self.max_age_s = max_age_s
        self.queue: List[Alert] = []
        self.busy_until = -1e9
        self.spoken: List[Alert] = []
        self._engine = None
        if backend == "pyttsx3":
            import pyttsx3
            self._engine = pyttsx3.init()
        if backend == "espeak" and not shutil.which("espeak"):
            print("[speech] espeak not found, falling back to print")
            self.backend = "print"

    def push(self, alerts: List[Alert]) -> None:
        for a in alerts:
            check(a.message)          # raises if the message is not whitelisted
            self.queue.append(a)

    def tick(self, t: float) -> Optional[Alert]:
        self.queue = [a for a in self.queue if t - a.t <= self.max_age_s]
        if t < self.busy_until or not self.queue:
            return None
        self.queue.sort(key=lambda a: (a.priority, a.t))
        a = self.queue.pop(0)
        # drop queued duplicates of the same key
        self.queue = [q for q in self.queue if q.key != a.key]
        self.busy_until = t + est_duration(a.message)
        self.spoken.append(a)
        self._say(a.message, t)
        return a

    def _say(self, msg: str, t: float) -> None:
        if self.backend == "print":
            print(f"[{t:7.2f}s] SAY: {msg}")
        elif self.backend == "espeak":
            subprocess.Popen(["espeak", msg], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        elif self.backend == "pyttsx3":
            self._engine.say(msg)
            self._engine.runAndWait()
