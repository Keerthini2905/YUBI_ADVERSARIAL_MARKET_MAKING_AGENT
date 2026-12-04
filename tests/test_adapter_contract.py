"""Contract test verifying SimAdapter and WsJsonAdapter emit identical internal events."""

import asyncio

from mm.adapters.sim_adapter import SimAdapter
from mm.adapters.ws_json_adapter import WsJsonAdapter
from mm.core.types import Ack, BookUpdate, Fill, Reject, Side, Trade


async def _collect(adapter) -> list:
    return [ev async for ev in adapter.events()]


def test_sim_and_ws_json_adapter_emit_identical_events() -> None:
    sim = SimAdapter(owner_id="mm")
    ws = WsJsonAdapter(protocol_path="config/protocol.json", owner_id="mm")

    asyncio.run(sim.connect())
    sim.set_time(10)
    asyncio.run(sim.send_quote(Side.SELL, 102, 5, "s1"))
    sim.set_time(11)
    sim.push_book_snapshot(depth=3)
    # Counterparty buys 2 lots from mm's resting ask
    sim.set_time(12)
    sim.matching.submit_order("noise", "n1", Side.BUY, 102, 2, 12)
    sim._enqueue_result(sim.matching.submit_order("noise", "n2", Side.BUY, 103, 1, 13))
    # Invalid qty reject
    sim.set_time(14)
    asyncio.run(sim.send_quote(Side.BUY, 99, 0, "bad1"))

    sim_events = asyncio.run(_collect(sim))

    # Script equivalent JSON messages according to config/protocol.json (price_scale=100)
    ws.feed_raw_messages(
        [
            {"type": "ack", "ts": 10, "oid": 1, "cid": "s1", "owner": "mm", "status": "ACCEPTED"},
            {"type": "book", "ts": 11, "seq": 1, "bids": [], "asks": [[10200, 5]]},
            # Duplicate seq book message should be ignored
            {"type": "book", "ts": 11, "seq": 1, "bids": [], "asks": [[10200, 5]]},
            # Crossed market book message should be ignored
            {"type": "book", "ts": 11, "seq": 2, "bids": [[10500, 5]], "asks": [[10200, 5]]},
            {"type": "trade", "ts": 13, "tid": 2, "px": 10200, "qty": 1, "side": "B", "moid": 1, "toid": 3, "maker_id": "mm", "taker_id": "noise"},
            {"type": "fill", "ts": 13, "fid": 3, "oid": 1, "cid": "s1", "owner": "mm", "side": "S", "px": 10200, "qty": 1, "maker": True, "fee": 0, "aggressor": "noise"},
            # Duplicate fill_id should be ignored
            {"type": "fill", "ts": 13, "fid": 3, "oid": 1, "cid": "s1", "owner": "mm", "side": "S", "px": 10200, "qty": 1, "maker": True, "fee": 0, "aggressor": "noise"},
            {"type": "reject", "ts": 14, "oid": None, "cid": "bad1", "owner": "mm", "reason": "INVALID_QTY"},
        ]
    )
    asyncio.run(ws.connect())
    ws_events = asyncio.run(_collect(ws))

    # Compare matching types & core fields
    assert isinstance(sim_events[0], Ack) and isinstance(ws_events[0], Ack)
    assert sim_events[0].status == ws_events[0].status == "ACCEPTED"

    assert isinstance(sim_events[1], BookUpdate) and isinstance(ws_events[1], BookUpdate)
    assert sim_events[1].asks == ws_events[1].asks == ((102, 5),)

    assert isinstance(sim_events[2], Trade) and isinstance(ws_events[2], Trade)
    assert sim_events[2].price_ticks == ws_events[2].price_ticks == 102
    assert sim_events[2].aggressor_side is ws_events[2].aggressor_side is Side.BUY

    assert isinstance(sim_events[3], Fill) and isinstance(ws_events[3], Fill)
    assert sim_events[3].side is ws_events[3].side is Side.SELL
    assert sim_events[3].qty == ws_events[3].qty == 1

    assert isinstance(sim_events[4], Reject) and isinstance(ws_events[4], Reject)
    assert sim_events[4].reason == ws_events[4].reason == "INVALID_QTY"
