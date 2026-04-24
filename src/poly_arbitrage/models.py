from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

Outcome = Literal["yes", "no"]
GroupConstraintType = Literal["exactly_one", "at_most_one", "at_least_one"]
OpportunityKind = Literal["risk_free_arbitrage", "robust_ev_opportunity"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_outcome(value: str) -> Outcome:
    lowered = value.strip().lower()
    if lowered in {"yes", "y"}:
        return "yes"
    if lowered in {"no", "n"}:
        return "no"
    raise ValueError(f"Unsupported binary outcome: {value!r}")


def complement(outcome: Outcome) -> Outcome:
    return "no" if outcome == "yes" else "yes"


@dataclass(frozen=True, order=True)
class LiteralNode:
    market_id: str
    outcome: Outcome

    @property
    def key(self) -> str:
        return f"{self.market_id}:{self.outcome}"

    def complement(self) -> "LiteralNode":
        return LiteralNode(self.market_id, complement(self.outcome))


@dataclass(frozen=True)
class Market:
    id: str
    question: str
    description: str = ""
    outcomes: list[str] = field(default_factory=lambda: ["Yes", "No"])
    outcome_prices: list[float | None] = field(default_factory=list)
    clob_token_ids: dict[Outcome, str] = field(default_factory=dict)
    end_date: str | None = None
    resolution_source: str = ""
    group_item_title: str = ""
    slug: str = ""
    neg_risk_market_id: str = ""
    event_id: str = ""
    event_title: str = ""
    volume: float = 0.0
    liquidity: float = 0.0
    active: bool = True
    closed: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def text_for_embedding(self) -> str:
        parts = [
            f"Question: {self.question}",
            f"Description: {self.description}",
            f"Resolution source: {self.resolution_source}",
            f"Event title: {self.event_title}",
            f"Outcomes: {', '.join(self.outcomes)}",
            f"End date: {self.end_date or ''}",
            f"Slug: {self.slug}",
            f"Negative risk market id: {self.neg_risk_market_id}",
            f"Group item title: {self.group_item_title}",
        ]
        return "\n".join(part for part in parts if part.strip())

    def literal(self, outcome: Outcome) -> LiteralNode:
        return LiteralNode(self.id, outcome)

    def token_id(self, outcome: Outcome) -> str | None:
        return self.clob_token_ids.get(outcome)


def same_parent_group(left: Market, right: Market) -> bool:
    if left.id == right.id:
        return True
    if left.neg_risk_market_id and left.neg_risk_market_id == right.neg_risk_market_id:
        return True
    if (
        left.event_id
        and left.event_id == right.event_id
        and left.group_item_title
        and right.group_item_title
        and left.group_item_title.strip().lower() != right.group_item_title.strip().lower()
    ):
        return True
    return False


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class TokenOrderBook:
    market_id: str
    outcome: Outcome
    token_id: str
    asks: list[OrderBookLevel]
    bids: list[OrderBookLevel] = field(default_factory=list)
    timestamp: str = ""
    min_order_size: float | None = None
    tick_size: float | None = None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    def cost_to_buy(self, size: float) -> tuple[float, float] | None:
        remaining = size
        cost = 0.0
        filled = 0.0
        for level in self.asks:
            if remaining <= 1e-12:
                break
            take = min(remaining, level.size)
            cost += take * level.price
            filled += take
            remaining -= take
        if remaining > 1e-9:
            return None
        return cost, cost / filled if filled else 0.0


@dataclass(frozen=True)
class CandidatePair:
    market_a_id: str
    market_b_id: str
    similarity: float
    source: str


@dataclass(frozen=True)
class RelationEdge:
    id: str | None
    src_market_id: str
    src_outcome: Outcome
    dst_market_id: str
    dst_outcome: Outcome
    probability: float
    probability_lower: float
    probability_upper: float
    confidence: float
    relation_type: str
    source: str
    evidence: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)

    @property
    def src(self) -> LiteralNode:
        return LiteralNode(self.src_market_id, self.src_outcome)

    @property
    def dst(self) -> LiteralNode:
        return LiteralNode(self.dst_market_id, self.dst_outcome)

    @property
    def is_hard(self) -> bool:
        return (
            self.probability >= 1.0 - 1e-12
            and self.probability_lower >= 1.0 - 1e-12
            and self.probability_upper >= 1.0 - 1e-12
        )


@dataclass(frozen=True)
class GroupConstraint:
    id: str | None
    type: GroupConstraintType
    literals: list[LiteralNode]
    source: str
    description: str = ""


@dataclass(frozen=True)
class TradeLeg:
    market_id: str
    outcome: Outcome
    token_id: str
    side: Literal["buy"]
    size: float
    avg_price: float
    cost: float


@dataclass(frozen=True)
class Opportunity:
    kind: OpportunityKind
    total_cost: float
    guaranteed_payout_lower: float | None
    worst_case_expected_payout_lower: float | None
    profit_lower: float
    roi_lower: float
    legs: list[TradeLeg]
    supporting_edges: list[str]
    assumptions: list[str]
    risks: list[str]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "total_cost": self.total_cost,
            "guaranteed_payout_lower": self.guaranteed_payout_lower,
            "worst_case_expected_payout_lower": self.worst_case_expected_payout_lower,
            "profit_lower": self.profit_lower,
            "roi_lower": self.roi_lower,
            "legs": [leg.__dict__ for leg in self.legs],
            "supporting_edges": self.supporting_edges,
            "assumptions": self.assumptions,
            "risks": self.risks,
        }
