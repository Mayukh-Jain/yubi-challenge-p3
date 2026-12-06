"""Stub adapter for the unspecified live tournament API."""

from __future__ import annotations

from typing import Sequence

from adapter.base import ExchangeAdapter
from exchange.types import Action, BookSnapshot, Fill, OwnState


class TournamentApiAdapter(ExchangeAdapter):
    """Placeholder adapter for future tournament integration.

    Assumptions and open questions (documented in README.md):
    - Transport & auth (REST/WebSocket/FIX, API key or session token) are unspecified.
    - Order acknowledgement / client_order_id mapping semantics are unspecified.
    - Rate limits, heartbeat / stale-feed semantics, and STP mode are unspecified.
    """

    def __init__(self, endpoint: str, api_key: str = "") -> None:
        self.endpoint = endpoint
        self.api_key = api_key

    def get_snapshot(self) -> BookSnapshot:
        raise NotImplementedError("Tournament API specification is not available")

    def get_own_state(self) -> OwnState:
        raise NotImplementedError("Tournament API specification is not available")

    def submit_actions(self, actions: Sequence[Action]) -> None:
        raise NotImplementedError("Tournament API specification is not available")

    def poll_fills(self) -> tuple[Fill, ...]:
        raise NotImplementedError("Tournament API specification is not available")
