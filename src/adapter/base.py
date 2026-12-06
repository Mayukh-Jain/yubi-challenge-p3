"""Abstract exchange adapter and agent protocol definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Sequence

from exchange.types import Action, BookSnapshot, Fill, OwnState


class AgentProtocol(Protocol):
    """Unified agent callback interface consumed by adapters and the harness."""

    def on_book_update(
        self,
        book_snapshot: BookSnapshot,
        own_state: OwnState,
    ) -> list[Action]:
        ...


class ExchangeAdapter(ABC):
    """Thin exchange abstraction isolating agent logic from simulator/live transport."""

    @abstractmethod
    def get_snapshot(self) -> BookSnapshot:
        """Fetch latest market depth snapshot."""

    @abstractmethod
    def get_own_state(self) -> OwnState:
        """Fetch latest position, cash, open orders, and recent fills."""

    @abstractmethod
    def submit_actions(self, actions: Sequence[Action]) -> None:
        """Submit order and cancel actions to the venue."""

    @abstractmethod
    def poll_fills(self) -> tuple[Fill, ...]:
        """Return fills accumulated since the previous poll."""
