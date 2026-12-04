"""WsJsonAdapter mapping real exchange JSON messages via config/protocol.json."""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import orjson
import websockets

from mm.adapters.base import ExchangeAdapter, ExchangeEvent
from mm.core.types import Ack, BookUpdate, Fill, Reject, Side, Trade


class WsJsonAdapter(ExchangeAdapter):
    """WebSocket JSON adapter driven by config/protocol.json."""

    def __init__(
        self,
        protocol_path: Path | str = "config/protocol.json",
        owner_id: str = "mm",
        ws_url: str | None = None,
    ) -> None:
        self.protocol: dict[str, Any] = orjson.loads(Path(protocol_path).read_bytes())
        self.owner_id = owner_id
        self.ws_url = ws_url or str(self.protocol["ws_url"])
        self._ws: Any = None
        self._scripted: deque[bytes | str] = deque()
        self._last_seq: int = -1
        self._seen_fill_ids: set[int] = set()
        self._connected: bool = False

    def feed_raw_messages(self, messages: list[bytes | str | dict[str, Any]]) -> None:
        """Queue raw JSON messages for offline/contract testing without network."""
        for m in messages:
            if isinstance(m, dict):
                self._scripted.append(orjson.dumps(m))
            else:
                self._scripted.append(m)

    async def connect(self) -> None:
        if self._scripted:
            self._connected = True
            return
        self._ws = await websockets.connect(self.ws_url)
        self._connected = True

    async def close(self) -> None:
        self._connected = False
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is not None:
            await self._ws.send(orjson.dumps(payload).decode("utf-8"))

    async def send_quote(self, side: Side, price_ticks: int, qty: int, client_id: str) -> None:
        scale = int(self.protocol.get("price_scale", 1))
        qty_scale = int(self.protocol.get("qty_scale", 1))
        side_map = self.protocol["side_map"]
        f = self.protocol["fields"]
        await self._send_json(
            {
                "op": "quote",
                f["side"]: side_map.get(side.value, side.value),
                f["price"]: price_ticks * scale,
                f["qty"]: qty * qty_scale,
                f["client_id"]: client_id,
                f["owner_id"]: self.owner_id,
            }
        )

    async def cancel(self, order_id: int) -> None:
        f = self.protocol["fields"]
        await self._send_json({"op": "cancel", f["order_id"]: order_id, f["owner_id"]: self.owner_id})

    async def cancel_all(self) -> None:
        f = self.protocol["fields"]
        await self._send_json({"op": "cancel_all", f["owner_id"]: self.owner_id})

    def decode_message(self, raw: bytes | str) -> ExchangeEvent | None:
        """Decode a single JSON message using protocol.json; drops duplicate/stale seq or crossed book."""
        msg = orjson.loads(raw)
        ev_field = self.protocol["event_type_field"]
        ev_types = self.protocol["event_types"]
        f = self.protocol["fields"]
        side_map = self.protocol["side_map"]
        scale = int(self.protocol.get("price_scale", 1))
        qty_scale = int(self.protocol.get("qty_scale", 1))

        kind = msg.get(ev_field)
        ts = int(msg.get(f["timestamp_ms"], 0))

        if kind == ev_types["book"]:
            seq = int(msg.get(f["seq"], 0))
            if seq > 0 and seq <= self._last_seq:
                return None  # Out-of-order / duplicate book message
            self._last_seq = seq
            bids = tuple((int(p) // scale, int(q) // qty_scale) for p, q in msg.get(f["bids"], []))
            asks = tuple((int(p) // scale, int(q) // qty_scale) for p, q in msg.get(f["asks"], []))
            best_bid = bids[0][0] if bids else None
            best_ask = asks[0][0] if asks else None
            if best_bid is not None and best_ask is not None and best_bid >= best_ask:
                return None  # Ignore crossed-market feed
            return BookUpdate(ts, bids, asks, best_bid, best_ask, seq)

        if kind == ev_types["trade"]:
            return Trade(
                trade_id=int(msg[f["trade_id"]]),
                timestamp_ms=ts,
                price_ticks=int(msg[f["price"]]) // scale,
                qty=int(msg[f["qty"]]) // qty_scale,
                aggressor_side=Side(side_map.get(str(msg[f["side"]]), str(msg[f["side"]]))),
                maker_order_id=int(msg.get("moid", 0)),
                taker_order_id=int(msg.get("toid", 0)),
                maker_id=str(msg.get("maker_id", "")),
                taker_id=str(msg.get("taker_id", "")),
            )

        if kind == ev_types["fill"]:
            fid = int(msg[f["fill_id"]])
            if fid in self._seen_fill_ids:
                return None  # Duplicate fill message
            self._seen_fill_ids.add(fid)
            return Fill(
                fill_id=fid,
                order_id=int(msg[f["order_id"]]),
                client_id=str(msg[f["client_id"]]),
                owner_id=str(msg.get(f["owner_id"], self.owner_id)),
                side=Side(side_map.get(str(msg[f["side"]]), str(msg[f["side"]]))),
                price_ticks=int(msg[f["price"]]) // scale,
                qty=int(msg[f["qty"]]) // qty_scale,
                timestamp_ms=ts,
                is_maker=bool(msg.get(f["is_maker"], True)),
                fee_tick_lots=int(msg.get(f["fee"], 0)),
                aggressor_id=msg.get(f["aggressor_id"]),
            )

        if kind == ev_types["ack"]:
            return Ack(
                order_id=int(msg[f["order_id"]]),
                client_id=str(msg[f["client_id"]]),
                owner_id=str(msg.get(f["owner_id"], self.owner_id)),
                timestamp_ms=ts,
                status=str(msg[f["status"]]),
            )

        if kind == ev_types["reject"]:
            oid_raw = msg.get(f["order_id"])
            return Reject(
                client_id=str(msg.get(f["client_id"], "")),
                owner_id=str(msg.get(f["owner_id"], self.owner_id)),
                order_id=int(oid_raw) if oid_raw is not None else None,
                timestamp_ms=ts,
                reason=str(msg[f["reason"]]),
            )

        return None

    async def events(self) -> AsyncIterator[ExchangeEvent]:
        while self._scripted:
            raw = self._scripted.popleft()
            ev = self.decode_message(raw)
            if ev is not None:
                yield ev
        if self._ws is not None:
            async for raw in self._ws:
                ev = self.decode_message(raw)
                if ev is not None:
                    yield ev
