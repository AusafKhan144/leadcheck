"""Tracing: a JSONL file that always works offline, plus readable console output."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

_COLORS = {
    "rules": "\033[36m",       # cyan
    "reconcile": "\033[35m",   # magenta
    "agent": "\033[33m",       # yellow
    "tool": "\033[33m",
    "cache": "\033[90m",       # grey
    "ok": "\033[32m",
    "fixed": "\033[34m",
    "flagged": "\033[31m",
    "error": "\033[31m",
}
_RESET = "\033[0m"


class Tracer:
    def __init__(self, path: Path | None = None, console: bool = True, color: bool | None = None):
        self.path = path
        self.console = console
        self.color = sys.stdout.isatty() if color is None else color
        self.run_id = time.strftime("%Y%m%d-%H%M%S")
        self._fh = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("a", encoding="utf-8")

    def event(self, step: str, row_id: str | None = None, msg: str = "", **data: Any) -> None:
        if self._fh:
            rec = {"ts": round(time.time(), 3), "run_id": self.run_id, "step": step,
                   "row_id": row_id, "msg": msg, **data}
            self._fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
            self._fh.flush()
        if self.console and msg:
            self._print(step, row_id, msg)

    def _print(self, step: str, row_id: str | None, msg: str) -> None:
        tag = step.split("_")[0]
        label = f"{tag:<9}"
        if self.color and tag in _COLORS:
            label = f"{_COLORS[tag]}{label}{_RESET}"
        prefix = f"[{row_id}] " if row_id else ""
        print(f"{prefix:<6}{label} {msg}", flush=True)

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
