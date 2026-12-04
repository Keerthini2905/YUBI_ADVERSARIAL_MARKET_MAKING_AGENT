"""Event-driven deterministic market simulator with canonical event log and replay."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import orjson

from mm.core.ledger import Ledger
from mm.core.matching import MatchingEngine, MatchResult
from mm.core.types import BookUpdate, OrderType, QuoteAction, Side, TimeInForce
from mm.sim.adversaries import ParticipantFlow, SimOrderCmd
from mm.sim.fair_value import FairValueProcess
from mm.sim.latency import LatencyQueue
from mm.sim.rivals import FixedSpreadRival, PennyJumperRival, SimAgent
from mm.sim.scenarios import ScenarioConfig


@dataclass(slots=True)
class SimResult:
    """Outputs of a completed simulation run."""

    scenario: str
    seed: int
    duration_ms: int
    ledgers: dict[str, Ledger]
    final_mark_ticks: int
    event_log: list[dict[str, Any]]
    state_hash: str
    pnl_series: list[int] = field(default_factory=list)
    inventory_series: list[int] = field(default_factory=list)
    pnl_series_by_owner: dict[str, list[int]] = field(default_factory=dict)
    inv_series_by_owner: dict[str, list[int]] = field(default_factory=dict)


class SimEngine:
    """1 ms step deterministic market simulator."""

    def __init__(
        self, scenario: ScenarioConfig, seed: int, record_events: bool = True, step_ms: int = 1
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.record_events = record_events
        self.step_ms = max(1, step_ms)
        self.matching = MatchingEngine(
            maker_fee_bps=scenario.maker_fee_bps,
            taker_fee_bps=scenario.taker_fee_bps,
        )
        self.fv = FairValueProcess(scenario.fair_value, seed=seed)
        self.flow = ParticipantFlow(scenario.participants, seed=seed + 10_000)
        self.latency = LatencyQueue(
            base_delay_ms=scenario.latency_ms,
            jitter_ms=scenario.latency_jitter_ms,
            seed=seed + 20_000,
        )
        self.ledgers: dict[str, Ledger] = {}
        self._order_orig_qty: dict[int, int] = {}
        self.event_log: list[dict[str, Any]] = []
        self._seq: int = 0

    def _get_ledger(self, owner_id: str) -> Ledger:
        ledger = self.ledgers.get(owner_id)
        if ledger is None:
            ledger = Ledger()
            self.ledgers[owner_id] = ledger
        return ledger

    def _record_event(self, kind: str, data: dict[str, Any]) -> None:
        if self.record_events:
            self.event_log.append({"k": kind, **data})

    def _apply_match_result(self, res: MatchResult, agents_by_id: dict[str, SimAgent]) -> None:
        for ack in res.acks:
            agent = agents_by_id.get(ack.owner_id)
            if agent is not None:
                agent.on_ack(ack)
            self._record_event(
                "ack",
                {"t": ack.timestamp_ms, "oid": ack.order_id, "owner": ack.owner_id, "st": ack.status},
            )
        for rej in res.rejects:
            agent = agents_by_id.get(rej.owner_id)
            if agent is not None:
                agent.on_reject(rej)
            self._record_event(
                "rej",
                {"t": rej.timestamp_ms, "owner": rej.owner_id, "reason": rej.reason},
            )
        for tr in res.trades:
            for agent in agents_by_id.values():
                on_trade = getattr(agent, "on_trade", None)
                if on_trade is not None:
                    on_trade(tr)
            self._record_event(
                "tr",
                {
                    "t": tr.timestamp_ms,
                    "tid": tr.trade_id,
                    "px": tr.price_ticks,
                    "q": tr.qty,
                    "side": tr.aggressor_side.value,
                    "m": tr.maker_id,
                    "tk": tr.taker_id,
                },
            )
        for fill in res.fills:
            ledger = self._get_ledger(fill.owner_id)
            orig_qty = self._order_orig_qty.get(fill.order_id)
            ledger.apply_fill(fill, order_orig_qty=orig_qty)
            agent = agents_by_id.get(fill.owner_id)
            if agent is not None:
                agent.on_fill(fill)

    def _exec_cmd(self, t_ms: int, cmd: SimOrderCmd, agents_by_id: dict[str, SimAgent]) -> None:
        if cmd.kind == "SUBMIT":
            res = self.matching.submit_order(
                owner_id=cmd.owner_id,
                client_id=f"{cmd.owner_id}_{t_ms}",
                side=cmd.side,
                price_ticks=cmd.price_ticks,
                qty=cmd.qty,
                timestamp_ms=t_ms,
                order_type=cmd.order_type,
                tif=cmd.tif,
            )
            if res.order_id is not None:
                self._order_orig_qty[res.order_id] = cmd.qty
            self._apply_match_result(res, agents_by_id)
        elif cmd.kind == "CANCEL" and cmd.order_id is not None:
            res = self.matching.cancel_order(cmd.owner_id, cmd.order_id, t_ms)
            self._apply_match_result(res, agents_by_id)
        elif cmd.kind == "CANCEL_ALL":
            res = self.matching.cancel_all(cmd.owner_id, t_ms)
            self._apply_match_result(res, agents_by_id)

    def _exec_agent_action(
        self, t_ms: int, owner_id: str, action: QuoteAction, agents_by_id: dict[str, SimAgent]
    ) -> None:
        if action.action == "PLACE" and action.side is not None:
            res = self.matching.submit_order(
                owner_id=owner_id,
                client_id=action.client_id,
                side=action.side,
                price_ticks=action.price_ticks,
                qty=action.qty,
                timestamp_ms=t_ms,
                order_type=OrderType.LIMIT,
                tif=TimeInForce.GTC,
            )
            if res.order_id is not None:
                self._order_orig_qty[res.order_id] = action.qty
            self._apply_match_result(res, agents_by_id)
        elif action.action == "CANCEL" and action.order_id is not None:
            res = self.matching.cancel_order(owner_id, action.order_id, t_ms)
            self._apply_match_result(res, agents_by_id)
        elif action.action == "CANCEL_ALL":
            res = self.matching.cancel_all(owner_id, t_ms)
            self._apply_match_result(res, agents_by_id)

    def _seed_initial_book(self, fair_ticks: int) -> None:
        for i in range(1, 6):
            self.matching.submit_order("bg_lp", f"init_b_{i}", Side.BUY, fair_ticks - i, 10, 0)
            self.matching.submit_order("bg_lp", f"init_a_{i}", Side.SELL, fair_ticks + i, 10, 0)

    def run(self, primary_agent: SimAgent | None = None, extra_agents: list[SimAgent] | None = None) -> SimResult:
        """Run the simulation for scenario.duration_ms and return SimResult with state hash."""
        agents: list[SimAgent] = []
        if primary_agent is not None:
            agents.append(primary_agent)
        if extra_agents:
            agents.extend(extra_agents)
        if self.scenario.include_rivals:
            agents.append(FixedSpreadRival("rival_fixed"))
            agents.append(PennyJumperRival("rival_penny"))

        agents_by_id = {a.owner_id: a for a in agents}
        for aid in agents_by_id:
            self._get_ledger(aid)

        _, init_ticks, _, _ = self.fv.step()
        self._seed_initial_book(init_ticks)

        pnl_series: list[int] = []
        inv_series: list[int] = []
        pnl_by_owner: dict[str, list[int]] = {aid: [] for aid in agents_by_id}
        inv_by_owner: dict[str, list[int]] = {aid: [] for aid in agents_by_id}
        last_mark = init_ticks
        prev_tob: tuple[int | None, int | None] = (None, None)
        future_move = 0.0

        heap = self.latency._heap
        for t_ms in range(self.step_ms, self.scenario.duration_ms + 1, self.step_ms):
            # 1. Deliver delayed agent orders arriving at t_ms
            if heap and heap[0].arrival_ms <= t_ms:
                for owner_id, action in self.latency.pop_ready(t_ms):
                    self._exec_agent_action(t_ms, owner_id, action, agents_by_id)

            # 2. Advance fair value
            _, fair_ticks, _regime, jump = self.fv.step()
            if t_ms % 5 <= self.step_ms:
                future_move = self.fv.peek_future_move(5)
            last_mark = fair_ticks

            # 3. Participant flow executes immediately
            cmds = self.flow.step(t_ms, self.matching.book, fair_ticks, future_move, jump)
            for cmd in cmds:
                self._exec_cmd(t_ms, cmd, agents_by_id)

            # 4. Publish L2 book update at 10 ms cadence (100 Hz)
            if t_ms % 10 < self.step_ms:
                cur_tob = (self.matching.book.best_bid(), self.matching.book.best_ask())
                if cur_tob != prev_tob or (t_ms % 20 < self.step_ms):
                    prev_tob = cur_tob
                    bids, asks = self.matching.book.l2_snapshot(depth=5)
                    self._seq += 1
                    upd = BookUpdate(
                        timestamp_ms=t_ms,
                        bids=bids,
                        asks=asks,
                        best_bid=cur_tob[0],
                        best_ask=cur_tob[1],
                        seq=self._seq,
                    )
                    for agent in agents:
                        agent.on_book_update(upd)
                        for action in agent.decide(t_ms):
                            self.latency.schedule(t_ms, (agent.owner_id, action))

            if (t_ms % 100 < self.step_ms) or t_ms >= self.scenario.duration_ms:
                for aid in agents_by_id:
                    led = self._get_ledger(aid)
                    pnl_by_owner[aid].append(led.net_pnl(last_mark))
                    inv_by_owner[aid].append(led.position)
                if primary_agent is not None:
                    pnl_series = pnl_by_owner[primary_agent.owner_id]
                    inv_series = inv_by_owner[primary_agent.owner_id]

        state_hash = self.compute_state_hash(last_mark)
        return SimResult(
            scenario=self.scenario.name,
            seed=self.seed,
            duration_ms=self.scenario.duration_ms,
            ledgers=self.ledgers,
            final_mark_ticks=last_mark,
            event_log=self.event_log,
            state_hash=state_hash,
            pnl_series=pnl_series,
            inventory_series=inv_series,
            pnl_series_by_owner=pnl_by_owner,
            inv_series_by_owner=inv_by_owner,
        )

    def compute_state_hash(self, mark_ticks: int) -> str:
        """Compute deterministic SHA-256 hash over event log, ledgers, and book snapshot."""
        ledger_summary = {
            k: {
                "cash": v.cash,
                "pos": v.position,
                "realized": v.realized_pnl,
                "fees": v.fees_paid,
                "net": v.net_pnl(mark_ticks),
            }
            for k, v in sorted(self.ledgers.items())
        }
        bids, asks = self.matching.book.l2_snapshot(depth=20)
        payload = orjson.dumps(
            {
                "events": self.event_log,
                "ledgers": ledger_summary,
                "bids": bids,
                "asks": asks,
            },
            option=orjson.OPT_SORT_KEYS,
        )
        return hashlib.sha256(payload).hexdigest()


def replay_event_log(
    event_log: list[dict[str, Any]], maker_fee_bps: int = -1, taker_fee_bps: int = 2
) -> dict[str, Any]:
    """Deterministically replay a recorded event log into fresh ledgers and compute summary."""
    from mm.core.matching import compute_fee_tick_lots
    from mm.core.types import Fill

    ledgers: dict[str, Ledger] = {}
    fill_id = 0
    for ev in event_log:
        if ev["k"] != "tr":
            continue
        px = int(ev["px"])
        qty = int(ev["q"])
        agg_side = Side(ev["side"])
        maker_id = str(ev["m"])
        taker_id = str(ev["tk"])
        t_ms = int(ev["t"])

        for owner_id, side, is_maker, fee_bps in (
            (maker_id, agg_side.opposite, True, maker_fee_bps),
            (taker_id, agg_side, False, taker_fee_bps),
        ):
            fill_id += 1
            led = ledgers.setdefault(owner_id, Ledger())
            led.apply_fill(
                Fill(
                    fill_id=fill_id,
                    order_id=fill_id,
                    client_id="replay",
                    owner_id=owner_id,
                    side=side,
                    price_ticks=px,
                    qty=qty,
                    timestamp_ms=t_ms,
                    is_maker=is_maker,
                    fee_tick_lots=compute_fee_tick_lots(px, qty, fee_bps),
                    aggressor_id=taker_id,
                )
            )
    return {
        k: {"cash": v.cash, "pos": v.position, "realized": v.realized_pnl, "fees": v.fees_paid}
        for k, v in sorted(ledgers.items())
    }
