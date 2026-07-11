"""
=============================================================================
Adaptive Speculative Decoding — Nightjar-Inspired Dynamic Scheduling
=============================================================================

Reference:
    Nightjar (2026): "Dynamic Adaptive Speculative Decoding for Large
    Language Models Serving"

Core Idea
---------
Speculative decoding is not always beneficial. When the draft model and
target model disagree frequently (low acceptance rate), the overhead of
running the draft model plus the verification pass can exceed the cost
of simple autoregressive decoding.

Nightjar dynamically adjusts speculative decoding based on real-time
acceptance rates:

    1. Monitor acceptance rate over a sliding window
    2. If acceptance rate is high (e.g., > 0.7):
       → Increase K (more tokens per draft) — be more aggressive
    3. If acceptance rate is moderate (0.4-0.7):
       → Keep current K — steady state
    4. If acceptance rate is low (< 0.4):
       → Decrease K — be more conservative
    5. If acceptance rate is very low (< 0.2):
       → Disable speculation entirely → fall back to autoregressive

This is combined with draft model precision switching:
    - High acceptance → keep draft in FP16 (higher quality drafts)
    - Low acceptance → switch draft to INT4 (save memory, accept lower quality)
    - Very low → unload draft entirely (free memory for KV cache / batch size)

For edge deployment this is CRITICAL: it ensures the limited memory is
used optimally — speculation only runs when it actually helps.
"""

from __future__ import annotations

import torch
from typing import Optional, Deque, Tuple
from collections import deque
from dataclasses import dataclass
import time


# =============================================================================
# Adaptive Controller Config
# =============================================================================
@dataclass
class AdaptiveConfig:
    """Configuration for adaptive speculative decoding.

    Attributes
    ----------
    enabled : bool
        Whether to use adaptive scheduling at all.
    window_size : int
        Number of recent steps to consider for acceptance rate.
    initial_K : int
        Starting number of speculative tokens.
    min_K : int
        Minimum K when acceptance is low.
    max_K : int
        Maximum K when acceptance is high.
    K_step : int
        How much to increase/decrease K per adjustment.

    Thresholds for adjustment:
    ---------------------------
    high_accept_threshold : float
        Acceptance rate above which we increase K.
    low_accept_threshold : float
        Acceptance rate below which we decrease K.
    disable_threshold : float
        Acceptance rate below which we disable speculation entirely.
    reenable_threshold : float
        Acceptance rate above which we re-enable speculation.
    """
    enabled: bool = True
    window_size: int = 20
    initial_K: int = 5
    min_K: int = 2
    max_K: int = 12
    K_step: int = 1

    high_accept_threshold: float = 0.70
    low_accept_threshold: float = 0.40
    disable_threshold: float = 0.20
    reenable_threshold: float = 0.45

    # Draft precision switching
    switch_to_int8_threshold: float = 0.50
    switch_to_int4_threshold: float = 0.35


# =============================================================================
# Adaptive Speculator
# =============================================================================
class AdaptiveSpeculator:
    """
    Nightjar-inspired adaptive speculative decoding controller.

    Dynamically adjusts:
        - K (number of speculative tokens per step)
        - Whether speculation is enabled at all
        - Draft model precision (FP16 ↔ INT8 ↔ INT4)

    Based on real-time acceptance rate tracking.

    Usage
    -----
    >>> adaptive = AdaptiveSpeculator(config)
    >>> for step in generation_loop:
    ...     K = adaptive.get_K()  # may change over time
    ...     accepted = speculative_step(K)
    ...     adaptive.record_step(num_drafted=K, num_accepted=accepted)
    """

    def __init__(self, config: AdaptiveConfig):
        self.config = config
        self.K: int = config.initial_K
        self.speculation_enabled: bool = True
        self.precision: str = "fp16"

        # Sliding window of recent accept/draft counts
        self._accept_history: Deque[Tuple[int, int]] = deque(maxlen=config.window_size)
        # (num_accepted, num_drafted) per step

        # When was speculation disabled
        self._disabled_at: Optional[float] = None
        self._steps_since_disabled: int = 0

        # Stats
        self._total_adjustments: int = 0
        self._total_disables: int = 0
        self._total_enables: int = 0

    # ------------------------------------------------------------------
    # Core Interface
    # ------------------------------------------------------------------
    def get_K(self) -> int:
        """Get the current number of speculative tokens to use."""
        if not self.speculation_enabled:
            return 0
        return self.K

    def record_step(self, num_drafted: int, num_accepted: int):
        """Record the outcome of one speculative decoding step.

        Parameters
        ----------
        num_drafted : int
            Number of tokens drafted in this step.
        num_accepted : int
            Number of draft tokens accepted by target.
        """
        self._accept_history.append((num_accepted, num_drafted))
        self._steps_since_disabled += 1

        if self.config.enabled:
            self._maybe_adjust()

    def is_enabled(self) -> bool:
        return self.speculation_enabled

    # ------------------------------------------------------------------
    # Adaptive Logic
    # ------------------------------------------------------------------
    def _maybe_adjust(self):
        """Check acceptance rate and adjust parameters if needed."""
        if len(self._accept_history) < self.config.window_size // 2:
            return  # Not enough data yet

        acc_rate = self._recent_acceptance_rate()

        if not self.speculation_enabled:
            # Check if we should re-enable
            if acc_rate >= self.config.reenable_threshold:
                self._enable_speculation()
            return

        # Speculation is enabled — check if we should adjust
        if acc_rate >= self.config.high_accept_threshold:
            # Increase aggression
            new_K = min(self.K + self.config.K_step, self.config.max_K)
            if new_K != self.K:
                self.K = new_K
                self._total_adjustments += 1

            # Upgrade precision if beneficial
            if self.precision != "fp16":
                self._switch_precision("fp16")

        elif acc_rate < self.config.disable_threshold:
            # Disable speculation entirely
            self._disable_speculation()

        elif acc_rate < self.config.low_accept_threshold:
            # Decrease aggression
            new_K = max(self.K - self.config.K_step, self.config.min_K)
            if new_K != self.K:
                self.K = new_K
                self._total_adjustments += 1

            # Downgrade precision to save memory
            if acc_rate < self.config.switch_to_int4_threshold:
                self._switch_precision("int4")
            elif acc_rate < self.config.switch_to_int8_threshold:
                self._switch_precision("int8")

    def _disable_speculation(self):
        """Disable speculative decoding (falls back to autoregressive)."""
        if self.speculation_enabled:
            self.speculation_enabled = False
            self._disabled_at = time.time()
            self._total_disables += 1

    def _enable_speculation(self):
        """Re-enable speculative decoding."""
        if not self.speculation_enabled:
            self.speculation_enabled = True
            self._disabled_at = None
            self._steps_since_disabled = 0
            # Reset K to initial value
            self.K = self.config.initial_K
            self._total_enables += 1

    def _switch_precision(self, target_precision: str):
        """Switch draft model precision."""
        if self.precision != target_precision:
            self.precision = target_precision

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def _recent_acceptance_rate(self) -> float:
        """Compute acceptance rate over the sliding window."""
        if not self._accept_history:
            return 0.0
        total_accepted = sum(a for a, _ in self._accept_history)
        total_drafted = sum(d for _, d in self._accept_history)
        return total_accepted / max(total_drafted, 1)

    def current_acceptance_rate(self) -> float:
        return self._recent_acceptance_rate()

    def stats(self) -> dict:
        return {
            "enabled": self.speculation_enabled,
            "K": self.K,
            "precision": self.precision,
            "acceptance_rate": self._recent_acceptance_rate(),
            "window_size": len(self._accept_history),
            "adjustments": self._total_adjustments,
            "disables": self._total_disables,
            "enables": self._total_enables,
        }

    def summary(self) -> str:
        s = self.stats()
        return (
            f"AdaptiveSpeculator(enabled={s['enabled']}, K={s['K']}, "
            f"precision={s['precision']}, acc_rate={s['acceptance_rate']:.1%}, "
            f"adj={s['adjustments']}, disables={s['disables']})"
        )

    def reset(self):
        """Reset all state (for testing)."""
        self.K = self.config.initial_K
        self.speculation_enabled = True
        self.precision = "fp16"
        self._accept_history.clear()
        self._disabled_at = None
        self._steps_since_disabled = 0
        self._total_adjustments = 0
        self._total_disables = 0
        self._total_enables = 0

    def __repr__(self) -> str:
        return self.summary()


# =============================================================================
# Simplified "Always-On" Speculator (for testing/comparison)
# =============================================================================
class FixedSpeculator(AdaptiveSpeculator):
    """Non-adaptive speculator with fixed K (used as control in benchmarks)."""

    def __init__(self, K: int = 5):
        config = AdaptiveConfig(enabled=False, initial_K=K, min_K=K, max_K=K)
        super().__init__(config)

    def _maybe_adjust(self):
        pass  # Never adjust
