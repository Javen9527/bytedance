"""
=============================================================================
Logging & Progress Utilities
=============================================================================
"""

import sys
import logging
import time
from typing import Optional
from contextlib import contextmanager


def setup_logger(name: str = "bytedance_quant",
                 level: int = logging.INFO,
                 fmt: str = None) -> logging.Logger:
    """Create or retrieve a configured logger."""
    if fmt is None:
        fmt = "[%(asctime)s] %(levelname)-5s %(name)s | %(message)s"
        datefmt = "%H:%M:%S"
    else:
        datefmt = None

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger."""
    return logging.getLogger(name)


class ProgressBar:
    """Minimal progress bar (no external dependencies)."""

    def __init__(self, total: int, desc: str = "", width: int = 40,
                 logger: Optional[logging.Logger] = None):
        self.total = total
        self.desc = desc
        self.width = width
        self.current = 0
        self.start_time = time.time()
        self._logger = logger

    def update(self, n: int = 1, extra: str = ""):
        self.current += n
        pct = self.current / max(self.total, 1)
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self.start_time
        eta = (elapsed / max(self.current, 1)) * (self.total - self.current)
        line = f"\r{self.desc} |{bar}| {self.current}/{self.total} "
        line += f"[{elapsed:.0f}s<{eta:.0f}s] {extra}"
        if self._logger:
            self._logger.info(line.strip())
        else:
            sys.stderr.write(line)
            sys.stderr.flush()

    def close(self):
        if not self._logger:
            sys.stderr.write("\n")
            sys.stderr.flush()


@contextmanager
def timed(desc: str = "", logger: Optional[logging.Logger] = None):
    """Context manager for timing code blocks."""
    t0 = time.time()
    yield
    dt = time.time() - t0
    msg = f"{desc} [{dt:.2f}s]" if desc else f"[{dt:.2f}s]"
    if logger:
        logger.info(msg)
    else:
        print(msg)


def human_bytes(n: float) -> str:
    """Convert bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
