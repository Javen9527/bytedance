"""
Logging & progress utilities (shared with bytedance_quant conventions).
"""
import sys
import logging
import time
from typing import Optional
from contextlib import contextmanager


def setup_logger(name: str = "bytedance_distill", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)-5s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(h)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class ProgressBar:
    def __init__(self, total: int, desc: str = "", width: int = 40):
        self.total = total
        self.desc = desc
        self.width = width
        self.current = 0
        self.start = time.time()

    def update(self, n: int = 1, extra: str = ""):
        self.current += n
        pct = self.current / max(self.total, 1)
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self.start
        eta = (elapsed / max(self.current, 1)) * (self.total - self.current)
        sys.stderr.write(
            f"\r{self.desc} |{bar}| {self.current}/{self.total} "
            f"[{elapsed:.0f}s<{eta:.0f}s] {extra}"
        )
        sys.stderr.flush()

    def close(self):
        sys.stderr.write("\n")
        sys.stderr.flush()


@contextmanager
def timed(desc: str = ""):
    t0 = time.time()
    yield
    dt = time.time() - t0
    msg = f"{desc} [{dt:.2f}s]" if desc else f"[{dt:.2f}s]"
    print(msg)
