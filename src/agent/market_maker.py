"""Top-level AdversarialMarketMaker composing estimator, toxicity, quoter, and RiskGuard."""

from __future__ import annotations

from agent.config import AgentConfig
from agent.fair_value import FairValueEstimator
from agent.quoting import AvellanedaStoikovQuoter, QuoteTarget
from agent.risk import RiskGuard, RiskStatus
from agent.toxicity import ToxicityDetector, ToxicityReading
from exchange.types import Action, BookSnapshot, CancelAction, OrderAction, OrderType, OwnState, Side


class _CoreQuotingStrategy:
    """Internal alpha/quoting strategy; wrapped externally by RiskGuard."""

    def __init__(self, config: AgentConfig, lot_size: int = 1) -> None:
        self.config = config
        self.lot_size = max(1, lot_size)
        self.fair_value = FairValueEstimator(config.fair_value)
        self.toxicity = ToxicityDetector(config.toxicity)
        self.quoter = AvellanedaStoikovQuoter(config.quoting, lot_size=lot_size)
        self.last_target: QuoteTarget | None = None
        self.last_toxicity: ToxicityReading | None = None

    def _reconcile_side(
        self,
        side: Side,
        target_price: int | None,
        target_qty: int,
        own_state: OwnState,
    ) -> list[Action]:
        actions: list[Action] = []
        open_side = [o for o in own_state.open_orders if o.side is side]
        in_flight = own_state.in_flight_buy_qty if side is Side.BUY else own_state.in_flight_sell_qty
        thresh = self.config.quoting.requote_threshold_ticks

        if target_price is None or target_qty <= 0:
            for o in open_side:
                actions.append(CancelAction(o.order_id))
            return actions

        if (
            len(open_side) == 1
            and abs(open_side[0].price_ticks - target_price) < thresh
            and open_side[0].remaining_qty == target_qty
        ):
            return actions

        for o in open_side:
            actions.append(CancelAction(o.order_id))
        if in_flight == 0:
            actions.append(
                OrderAction(
                    side=side,
                    price_ticks=target_price,
                    qty=target_qty,
                    order_type=OrderType.LIMIT,
                    post_only=True,
                )
            )
        return actions

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        fv = self.fair_value.update(book_snapshot)
        tox = self.toxicity.update(book_snapshot, own_state, fv.sigma_ticks)
        self.last_toxicity = tox

        target = self.quoter.compute_quotes(
            snap=book_snapshot,
            own_state=own_state,
            fv=fv,
            tox=tox,
            max_inventory=self.config.risk.max_inventory,
        )
        self.last_target = target

        actions: list[Action] = []
        actions.extend(
            self._reconcile_side(Side.BUY, target.bid_price_ticks, target.bid_qty, own_state)
        )
        actions.extend(
            self._reconcile_side(Side.SELL, target.ask_price_ticks, target.ask_qty, own_state)
        )
        return actions


class AdversarialMarketMaker:
    """Production market-making agent with external RiskGuard enforcement."""

    def __init__(self, config: AgentConfig, lot_size: int = 1) -> None:
        self.config = config
        self.strategy = _CoreQuotingStrategy(config=config, lot_size=lot_size)
        self.risk_guard = RiskGuard(
            strategy=self.strategy,
            config=config.risk,
            lot_size=lot_size,
        )

    @property
    def risk_status(self) -> RiskStatus:
        return self.risk_guard.status

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        return self.risk_guard.on_book_update(book_snapshot, own_state)
