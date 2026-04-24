from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

from .http import ssl_context
from .models import GroupConstraint, LiteralNode, Market, RelationEdge, same_parent_group

log = logging.getLogger(__name__)


class HardRelationClassifier:
    def __init__(
        self,
        openrouter_api_key: str | None = None,
        openrouter_model: str = "anthropic/claude-sonnet-4.6",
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
        if _skip_llm_pair(market_a, market_b):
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
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict logic auditor. You receive two Polymarket binary markets and "
                    "must decide whether one outcome LOGICALLY GUARANTEES another outcome.\n\n"
                    "CRITICAL RULES:\n"
                    "1. An implication A→B means: in EVERY possible world where A is true, B MUST also be true. "
                    "No exceptions, no probabilities, no correlation.\n"
                    "2. Two markets about UNRELATED topics (e.g. a sports event and a political event) can NEVER "
                    "have a deterministic implication. If the markets are about different subjects, return no edges.\n"
                    "3. Correlation is NOT implication. 'These events are likely to happen together' is NOT an implication.\n"
                    "4. Causal relationships are NOT implications. 'A might cause B' is NOT an implication.\n"
                    "5. Valid implications come ONLY from the logical structure of the market questions themselves. "
                    "Example: 'Will X happen before March?' YES → 'Will X happen before June?' YES. "
                    "This works because March is before June — it is a tautology.\n"
                    "6. When in doubt, return NO edges. Most market pairs have ZERO valid implications.\n"
                    "7. Before returning any edge, construct a counterexample: imagine a scenario where the source "
                    "outcome is true but the destination outcome is false. If you can imagine even ONE such scenario, "
                    "do NOT include the edge.\n\n"
                    "You MUST respond with ONLY a JSON object. No markdown, no explanation, no code fences."
                ),
            },
            {"role": "user", "content": json.dumps(_openrouter_prompt(market_a, market_b), ensure_ascii=True)},
        ]
        body: dict[str, Any] = {
            "model": self.openrouter_model,
            "messages": messages,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "literal_implication_edges",
                    "strict": True,
                    "schema": _openrouter_response_schema(),
                },
            },
            "provider": {
                "require_parameters": True,
            },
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
        try:
            with urllib.request.urlopen(request, timeout=90, context=ssl_context()) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            log.warning("OpenRouter HTTP error for %s ↔ %s: %s", market_a.id, market_b.id, exc)
            return []
        content = (payload.get("choices") or [{}])[0].get("message", {}).get("content")
        if not content:
            log.warning("Empty content from %s for %s ↔ %s", self.openrouter_model, market_a.id, market_b.id)
            return []
        content = content.strip()
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
        data = None
        try:
            data = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            pass
        if data is None:
            log.warning("JSON parse error from %s for %s ↔ %s: %.200s", self.openrouter_model, market_a.id, market_b.id, content)
            return []
        edges = data.get("edges", []) if isinstance(data, dict) else data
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
            evidence = _edge_evidence(item)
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
                evidence=evidence,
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


def _skip_llm_pair(market_a: Market, market_b: Market) -> bool:
    return market_a.id == market_b.id or same_parent_group(market_a, market_b)



def _edge_evidence(item: dict[str, Any]) -> list[str]:
    explanation = str(item.get("explanation") or "").strip()
    if explanation:
        return [explanation]
    evidence = item.get("evidence", [])
    if isinstance(evidence, list):
        return [str(value) for value in evidence if str(value).strip()]
    if isinstance(evidence, str) and evidence.strip():
        return [evidence]
    return []


def _openrouter_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "src_market_id": {"type": "string"},
                        "src_outcome": {"type": "string", "enum": ["yes", "no"]},
                        "dst_market_id": {"type": "string"},
                        "dst_outcome": {"type": "string", "enum": ["yes", "no"]},
                        "explanation": {"type": "string"},
                    },
                    "required": [
                        "src_market_id",
                        "src_outcome",
                        "dst_market_id",
                        "dst_outcome",
                        "explanation",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["edges"],
        "additionalProperties": False,
    }


def _openrouter_prompt(market_a: Market, market_b: Market) -> dict:
    return {
        "task": "Determine if any deterministic logical implications exist between two binary markets.",
        "step_1_check_topic_relatedness": (
            "First, check whether the two markets are about the SAME subject matter. "
            "If they are about unrelated topics, return {\"edges\": []} immediately. "
            "Example of unrelated: a gaming release date vs a political event."
        ),
        "step_2_check_implications": (
            "For each direction (A→B and B→A), check all four literal combinations: "
            "YES→YES, YES→NO, NO→YES, NO→NO. "
            "An edge is valid ONLY if the implication is a logical tautology — "
            "true in every possible world, with zero exceptions."
        ),
        "step_3_counterexample_test": (
            "For each candidate edge, try to construct a counterexample: "
            "a scenario where the source outcome is true but the destination is false. "
            "If ANY such scenario is possible, no matter how unlikely, discard the edge."
        ),
        "common_mistakes_to_avoid": [
            "Do NOT confuse correlation or causation with logical implication.",
            "Do NOT use real-world knowledge or predictions — only the market definitions.",
            "Do NOT return edges between markets about different topics.",
            "Do NOT assume temporal proximity means logical connection.",
            "Most market pairs have ZERO valid implications — that is the expected output.",
        ],
        "output_format": {
            "edges": [
                {
                    "src_market_id": "market_a.id or market_b.id",
                    "src_outcome": "yes|no",
                    "dst_market_id": "market_a.id or market_b.id",
                    "dst_outcome": "yes|no",
                    "explanation": "why this implication is a tautology with no possible counterexample",
                }
            ]
        },
        "requirements": (
            "Return ONLY valid JSON. Return {\"edges\": []} if no implications exist, "
            "which is the expected result for most market pairs."
        ),
        "market_a": _market_payload(market_a),
        "market_b": _market_payload(market_b),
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
