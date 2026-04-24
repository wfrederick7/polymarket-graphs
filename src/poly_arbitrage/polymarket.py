from __future__ import annotations

from collections.abc import Iterable
import json
import urllib.parse
import urllib.request
from typing import Any

from .http import ssl_context
from .models import Market, OrderBookLevel, Outcome, TokenOrderBook


class PolymarketGammaClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def fetch_markets(self, limit: int = 250, offset: int = 0) -> list[Market]:
        params = {
            "active": "true",
            "closed": "false",
            "limit": str(limit),
            "offset": str(offset),
        }
        url = f"{self.base_url}/markets?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers={"User-Agent": "poly-literal-arb/0.1"})
        with urllib.request.urlopen(request, timeout=30, context=ssl_context()) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("markets", [])
        return [self._normalize_market(row) for row in rows if isinstance(row, dict)]

    def _normalize_market(self, row: dict[str, Any]) -> Market:
        outcomes = [str(value) for value in _parse_json_list(row.get("outcomes"))]
        outcome_prices = [_to_float(value) for value in _parse_json_list(row.get("outcomePrices"))]
        token_values = _parse_json_list(row.get("clobTokenIds") or row.get("clob_token_ids"))
        token_ids: dict[Outcome, str] = {}
        for index, outcome in enumerate(outcomes):
            if index >= len(token_values):
                continue
            lowered = outcome.strip().lower()
            if lowered == "yes":
                token_ids["yes"] = str(token_values[index])
            elif lowered == "no":
                token_ids["no"] = str(token_values[index])

        market_id = str(row.get("id") or row.get("conditionId") or row.get("slug"))
        return Market(
            id=market_id,
            question=str(row.get("question") or row.get("title") or ""),
            description=str(row.get("description") or ""),
            outcomes=outcomes or ["Yes", "No"],
            outcome_prices=outcome_prices,
            clob_token_ids=token_ids,
            end_date=row.get("endDate") or row.get("end_date_iso"),
            resolution_source=str(row.get("resolutionSource") or _first_event_value(row, "resolutionSource") or ""),
            group_item_title=str(row.get("groupItemTitle") or ""),
            slug=str(row.get("slug") or ""),
            neg_risk_market_id=str(row.get("negRiskMarketID") or ""),
            event_id=str(_first_event_value(row, "id") or row.get("eventId") or ""),
            event_title=str(_first_event_value(row, "title") or row.get("eventTitle") or ""),
            volume=_to_float(row.get("volume")) or 0.0,
            liquidity=_to_float(row.get("liquidity")) or 0.0,
            active=bool(row.get("active", True)),
            closed=bool(row.get("closed", False)),
            raw=row,
        )


class PolymarketClobClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def fetch_books(self, token_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        body = [{"token_id": token_id} for token_id in token_ids]
        if not body:
            return {}
        request = urllib.request.Request(
            f"{self.base_url}/books",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "poly-literal-arb/0.1"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60, context=ssl_context()) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = payload if isinstance(payload, list) else []
        books: dict[str, dict[str, Any]] = {}
        for row in rows:
            if isinstance(row, dict):
                asset_id = str(row.get("asset_id") or row.get("assetId") or "")
                if asset_id:
                    books[asset_id] = row
        return books

    @staticmethod
    def normalize_book(market: Market, outcome: Outcome, row: dict[str, Any]) -> TokenOrderBook:
        token_id = market.token_id(outcome)
        if token_id is None:
            raise ValueError(f"Market {market.id} has no token id for {outcome}")
        asks = [_level(item) for item in row.get("asks", []) if isinstance(item, dict)]
        bids = [_level(item) for item in row.get("bids", []) if isinstance(item, dict)]
        asks = sorted((level for level in asks if level.price > 0 and level.size > 0), key=lambda level: level.price)
        bids = sorted((level for level in bids if level.price > 0 and level.size > 0), key=lambda level: level.price, reverse=True)
        return TokenOrderBook(
            market_id=market.id,
            outcome=outcome,
            token_id=token_id,
            asks=asks,
            bids=bids,
            timestamp=str(row.get("timestamp") or ""),
            min_order_size=_to_float(row.get("min_order_size")),
            tick_size=_to_float(row.get("tick_size")),
        )


def _level(row: dict[str, Any]) -> OrderBookLevel:
    return OrderBookLevel(price=_to_float(row.get("price")) or 0.0, size=_to_float(row.get("size")) or 0.0)


def _parse_json_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _first_event_value(row: dict[str, Any], key: str) -> Any:
    events = row.get("events")
    if isinstance(events, list) and events and isinstance(events[0], dict):
        return events[0].get(key)
    return None


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

