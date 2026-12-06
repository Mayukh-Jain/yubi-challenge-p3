"""Deterministic latent fundamental price process with jump-diffusion and lookahead buffer."""

from __future__ import annotations

from collections import deque

import numpy as np

from flow.regime import RegimeParams


class FundamentalProcess:
    """Latent fair-value process with bounded lookahead for informed-flow modeling."""

    def __init__(
        self,
        initial_price_ticks: int,
        rng: np.random.Generator,
        max_lookahead: int = 10,
        min_price_ticks: int = 100,
    ) -> None:
        self.rng = rng
        self.max_lookahead = max(1, max_lookahead)
        self.min_price_ticks = min_price_ticks
        self._buffer: deque[float] = deque([float(initial_price_ticks)])
        self._current_price: float = float(initial_price_ticks)

    @property
    def current_price(self) -> float:
        return self._buffer[0]

    def _ensure_buffer(self, regime: RegimeParams, steps_ahead: int) -> None:
        needed = min(self.max_lookahead, steps_ahead) + 1
        while len(self._buffer) < needed:
            last = self._buffer[-1]
            diff = float(self.rng.normal(0.0, regime.sigma_ticks))
            jump = 0.0
            if float(self.rng.random()) < regime.jump_prob:
                direction = 1.0 if float(self.rng.random()) < 0.5 + 0.3 * regime.one_sided_bias else -1.0
                mag = max(1.0, float(self.rng.exponential(regime.jump_size_ticks)))
                jump = direction * mag
            nxt = max(float(self.min_price_ticks), last + diff + jump)
            self._buffer.append(nxt)

    def peek_ahead(self, regime: RegimeParams, lead_steps: int) -> float:
        """Return latent fundamental price lead_steps in the future."""
        k = max(0, min(self.max_lookahead, lead_steps))
        self._ensure_buffer(regime, k)
        return self._buffer[k]

    def advance(self, regime: RegimeParams) -> float:
        """Advance fundamental price by one step and return new current price."""
        self._ensure_buffer(regime, 1)
        self._buffer.popleft()
        self._ensure_buffer(regime, self.max_lookahead)
        self._current_price = self._buffer[0]
        return self._current_price
