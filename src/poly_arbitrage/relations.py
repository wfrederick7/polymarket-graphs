from __future__ import annotations

import json
import urllib.request
from typing import Any

from .http import ssl_context
from .models import GroupConstraint, LiteralNode, Market, RelationEdge, same_parent_group


class HardRelationClassifier:
    def __init__(
        self,
        openrouter_api_key: str | None = None,
        openrouter_model: str = "google/gemini-3-flash-preview",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        openrouter_site_url: str | None = None,
        openrouter_app_name: str | None = None,
    ) -> None:
        self.openrouter_api_key = openrouter_api_key
        self.openrouter_model = openrouter_model
        self.openrouter_base_url = openrouter_base_url.rstrip("/")
        self.openrouter_site_url = openrouter_site_url
        self.openrouter_app_name = openrouter_app_name

    def classify(self, market_a: Market, market_b: Market, siblings: list[Market] | None = None) -> list[RelationEdge]:
        siblings = siblings or []
        if same_parent_group(market_a, market_b):
            return []
        if not self.openrouter_api_key:
            return []
        return self._classify_with_openrouter(market_a, market_b, siblings)

    def _classify_with_openrouter(
        self,
        market_a: Market,
        market_b: Market,
        siblings: list[Market],
    ) -> list[RelationEdge]:
        body = {
            "model": self.openrouter_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict logic checker for binary Polymarket markets. "
                        "Your only job is to decide whether one literal deterministically implies another literal. "
                        "A literal is exactly one market plus one outcome: market_id:yes or market_id:no. "
                        "Output an edge only when the implication is true in every possible world allowed by the two market descriptions. "
                        "If the implication needs any extra assumption, background fact, timing assumption, or missing condition, output no edge."
                    ),
                },
                {"role": "user", "content": json.dumps(_openrouter_prompt(market_a, market_b, siblings), ensure_ascii=True)},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        if self.openrouter_site_url:
            headers["HTTP-Referer"] = self.openrouter_site_url
        if self.openrouter_app_name:
            headers["X-Title"] = self.openrouter_app_name
            headers["X-OpenRouter-Title"] = self.openrouter_app_name
        request = urllib.request.Request(
            f"{self.openrouter_base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=90, context=ssl_context()) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        data = json.loads(content)
        edges = data.get("edges", [])
        if not isinstance(edges, list):
            return []
        valid_market_ids = {market_a.id, market_b.id}
        out: list[RelationEdge] = []
        for item in edges:
            if not isinstance(item, dict):
                continue
            src_market_id = str(item.get("src_market_id") or "")
            dst_market_id = str(item.get("dst_market_id") or "")
            if src_market_id not in valid_market_ids or dst_market_id not in valid_market_ids:
                continue
            if src_market_id == dst_market_id:
                continue
            src_outcome = str(item.get("src_outcome") or "").lower()
            dst_outcome = str(item.get("dst_outcome") or "").lower()
            if src_outcome not in {"yes", "no"} or dst_outcome not in {"yes", "no"}:
                continue
            edge = RelationEdge(
                id=None,
                src_market_id=src_market_id,
                src_outcome=src_outcome,  # type: ignore[arg-type]
                dst_market_id=dst_market_id,
                dst_outcome=dst_outcome,  # type: ignore[arg-type]
                probability=1.0,
                probability_lower=1.0,
                probability_upper=1.0,
                confidence=float(item.get("confidence") or 0.0),
                relation_type=str(item.get("relation_type") or "deterministic_implication"),
                source=f"openrouter:{self.openrouter_model}",
                evidence=[str(value) for value in item.get("evidence", [])],
                risks=[str(value) for value in item.get("risks", [])],
            )
            out.append(edge)
        return out


def infer_group_constraints(markets: list[Market]) -> list[GroupConstraint]:
    constraints: list[GroupConstraint] = []
    by_neg_risk: dict[str, list[Market]] = {}
    for market in markets:
        if market.neg_risk_market_id and market.group_item_title:
            by_neg_risk.setdefault(market.neg_risk_market_id, []).append(market)
    for group_id, group_markets in by_neg_risk.items():
        titles = {market.group_item_title.strip().lower() for market in group_markets}
        if len(group_markets) < 2 or len(titles) != len(group_markets):
            continue
        literals = [LiteralNode(market.id, "yes") for market in sorted(group_markets, key=lambda item: item.id)]
        constraints.append(
            GroupConstraint(
                id=None,
                type="at_most_one",
                literals=literals,
                source="neg_risk_group",
                description=f"Sibling outcomes for negRiskMarketID {group_id}",
            )
        )
    return constraints


def _openrouter_prompt(market_a: Market, market_b: Market, siblings: list[Market]) -> dict[str, Any]:
    return {
        "task": "Return deterministic literal implication edges between two Polymarket binary markets.",
        "rules": [
            "Use possible-world logic.",
            "Return only valid JSON.",
            "Only include edges with probability exactly 1.0.",
            "Allowed outcomes are yes and no.",
            "Never output an edge where src_market_id equals dst_market_id.",
            "Do not output contradictions such as market yes -> same market no, or market no -> same market yes.",
            "For each direction, separately test: in all worlds where the source literal is true, must the destination literal also be true?",
            "If yes, output that directed edge. If no, output nothing for that direction.",
            "Only output contrapositives if you independently verify the contrapositive is logically valid.",
            "The evidence must be a short proof that directly supports the exact edge you output.",
            "If your reasoning contains 'unless', 'could', 'may', 'might', 'without', 'not necessarily', or any unstated condition, output no edge.",
            "Do not infer probabilistic, causal, correlated, semantically related, or merely likely relationships.",
            "Use sibling/group context to avoid false subset edges for buckets, ranges, brackets, and mutually exclusive outcomes.",
            "If two markets belong to the same parent market, event bucket, negRiskMarketID, or outcome group, output no implication edges; this system models that only as a group constraint.",
            "If unsure, output an empty edge list.",
            "Before finalizing, verify every returned edge is between two different market IDs and that the evidence proves exactly that edge.",
        ],
        "market_a": _market_payload(market_a),
        "market_b": _market_payload(market_b),
        "siblings": [_market_payload(market) for market in siblings[:12]],
        "output_schema": {
            "edges": [
                {
                    "src_market_id": "one of market_a.id or market_b.id",
                    "src_outcome": "yes|no",
                    "dst_market_id": "one of market_a.id or market_b.id",
                    "dst_outcome": "yes|no",
                    "relation_type": "subset|temporal|threshold_ladder|duplicate|deterministic_implication",
                    "confidence": 0.0,
                    "evidence": ["short proof"],
                    "risks": ["wording risk"],
                }
            ]
        },
    }


def _market_payload(market: Market) -> dict[str, Any]:
    return {
        "id": market.id,
        "question": market.question,
        "description": market.description,
        "outcomes": market.outcomes,
        "end_date": market.end_date,
        "resolution_source": market.resolution_source,
        "group_item_title": market.group_item_title,
        "slug": market.slug,
        "neg_risk_market_id": market.neg_risk_market_id,
        "event_id": market.event_id,
        "event_title": market.event_title,
    }

