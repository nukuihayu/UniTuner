"""Optional TensorBoard integration for the GZY notebook image."""

import os
import re
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

_WORKSPACE = Path("/workspace")


def platform_log_root() -> Path | None:
    """Only opt in when both the trainer environment and its log mount exist."""
    logs = _WORKSPACE / "tf-logs"
    if (_WORKSPACE / ".gzy/venvs/unituner").is_dir() and logs.is_dir() and os.access(logs, os.W_OK | os.X_OK):
        return logs
    return None


class CacheEvents:
    """One run per encoding pass, including non-interactive cache commands."""

    def __init__(self, label: str, total: int | None) -> None:
        self.writer: SummaryWriter | None = None
        self.total = total or 0
        self.next_report = 0.0
        if not label.startswith("[cache]") or not self.total:
            return
        root = platform_log_root()
        if root is None:
            return
        from torch.utils.tensorboard import SummaryWriter as Writer

        name = re.sub(r"[^\w.-]+", "_", label[7:]).strip("._-") or "encoding"
        try:
            self.writer = Writer(str(root / "cache" / f"{name}-{time.time_ns()}"), flush_secs=5)
        except OSError as exc:
            warnings.warn(f"Cannot open cache TensorBoard writer: {exc}", stacklevel=2)
            return
        self.report(0)

    def report(self, completed: int) -> None:
        if self.writer is None:
            return
        now = time.monotonic()
        if completed != self.total and now < self.next_report:
            return
        self.next_report = now + 10
        try:
            self.writer.add_scalar("cache/completed", completed, completed)
            self.writer.add_scalar("cache/percent", 100 * completed / self.total, completed)
        except OSError as exc:
            warnings.warn(f"Cannot write cache TensorBoard events: {exc}", stacklevel=2)
            self.close()

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except OSError as exc:
                warnings.warn(f"Cannot flush cache TensorBoard events: {exc}", stacklevel=2)
            self.writer = None
