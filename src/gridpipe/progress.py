"""Terminal progress display."""

from __future__ import annotations

import shutil
import sys
import time
from typing import TextIO


def fmt_hms(seconds: float | None) -> str:
    """Format seconds as mm:ss or h:mm:ss."""
    if seconds is None:
        return "--:--"
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Progress:
    """Compact ``\r``-based bar. Disabled automatically when stderr is not a TTY."""

    def __init__(
        self,
        total: int,
        *,
        enabled: bool = True,
        stream: TextIO | None = None,
        label: str = "GridPipe",
    ) -> None:
        self.total = max(1, int(total))
        self.done = 0
        self.phase = "starting"
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = bool(enabled and self.stream.isatty())
        self.started = time.monotonic()
        self.last_draw = 0.0
        self._last_line = ""

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self._draw(force=True)

    def update(self, n: int = 1, phase: str | None = None) -> None:
        if phase is not None:
            self.phase = phase
        self.done = min(self.total, self.done + max(0, int(n)))
        self._draw()

    def line(self) -> str:
        elapsed = time.monotonic() - self.started
        frac = self.done / self.total
        width = max(12, min(28, shutil.get_terminal_size((100, 24)).columns - 76))
        filled = round(frac * width)
        bar = "#" * filled + "-" * (width - filled)
        return (
            f"{self.label} {self.done}/{self.total} [{bar}] {frac * 100:5.1f}% "
            f"| {self.phase:<10} | elapsed {fmt_hms(elapsed)}"
        )

    def _draw(self, *, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now - self.last_draw < 0.15:
            return
        self.last_draw = now
        line = self.line()
        # Avoid terminal wrapping artifacts; keep the bar on one line.
        cols = shutil.get_terminal_size((100, 24)).columns
        if len(line) > max(40, cols - 1):
            line = line[: max(40, cols - 2)]
        self._last_line = line
        self.stream.write("\r" + line + "\x1b[K")
        self.stream.flush()

    def finish(self) -> None:
        if not self.enabled:
            return
        self.done = self.total
        line = self.line()
        self.stream.write("\r" + line + "\x1b[K\n")
        self.stream.flush()
        self.enabled = False
