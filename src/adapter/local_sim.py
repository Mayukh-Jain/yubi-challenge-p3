"""Local simulator implementation of ExchangeAdapter."""

from __future__ import annotations

from typing import Sequence

from adapter.base import ExchangeAdapter
from exchange.simulator import MarketSimulator
from exchange.types import Action, BookSnapshot, Fill, OwnState


class LocalSimulatorAdapter(ExchangeAdapter):
    """Adapts MarketSimulator to the ExchangeAdapter interface for an owner_id."""

    def __init__(self, simulator: MarketSimulator, owner_id: str) -> None:
        self.simulator = simulator
        self.owner_id = owner_id
        self.simulator.register_account(owner_id)
        self._last_fill_idx = 0

    def get_snapshot(self) -> BookSnapshot:
        return self.simulator.get_snapshot()

    def get_own_state(self) -> OwnState:
        return self.simulator.get_own_state(self.owner_id, clear_recent_fills=True)

    def submit_actions(self, actions: Sequence[Action]) -> None:
        self.simulator.submit_actions(self.owner_id, actions)

    def poll_fills(self) -> tuple[Fill, ...]:
        acc = self.simulator.accounts[self.owner_id]
        new_fills = tuple(acc.fills[self._last_fill_idx :])
        self._last_fill_idx = len(acc.fills)
        return new_fills
