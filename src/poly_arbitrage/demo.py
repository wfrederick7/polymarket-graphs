from __future__ import annotations

from .models import GroupConstraint, LiteralNode, Market, OrderBookLevel, RelationEdge, TokenOrderBook


def demo_markets() -> list[Market]:
    return [
        Market(id="war_before_feb16", question="Will a war start before February 16?", clob_token_ids={"yes": "war16_y", "no": "war16_n"}),
        Market(id="war_before_feb28", question="Will a war start before February 28?", clob_token_ids={"yes": "war28_y", "no": "war28_n"}),
        Market(id="candidate_a", question="Candidate A wins", clob_token_ids={"yes": "ca_y", "no": "ca_n"}),
        Market(id="candidate_b", question="Candidate B wins", clob_token_ids={"yes": "cb_y", "no": "cb_n"}),
        Market(id="candidate_c", question="Candidate C wins", clob_token_ids={"yes": "cc_y", "no": "cc_n"}),
        Market(id="soft_a", question="Event A happens", clob_token_ids={"yes": "sa_y", "no": "sa_n"}),
        Market(id="soft_b", question="Event B happens", clob_token_ids={"yes": "sb_y", "no": "sb_n"}),
    ]


def demo_orderbooks() -> list[TokenOrderBook]:
    return [
        _book("war_before_feb16", "no", "war16_n", 0.50),
        _book("war_before_feb28", "yes", "war28_y", 0.40),
        _book("candidate_a", "yes", "ca_y", 0.20),
        _book("candidate_b", "yes", "cb_y", 0.30),
        _book("candidate_c", "yes", "cc_y", 0.40),
        _book("soft_a", "no", "sa_n", 0.20),
        _book("soft_b", "yes", "sb_y", 0.30),
    ]


def demo_edges() -> list[RelationEdge]:
    return [
        RelationEdge(
            id=None,
            src_market_id="war_before_feb16",
            src_outcome="yes",
            dst_market_id="war_before_feb28",
            dst_outcome="yes",
            probability=1.0,
            probability_lower=1.0,
            probability_upper=1.0,
            confidence=1.0,
            relation_type="temporal",
            source="demo",
            evidence=["Earlier deadline implies later deadline."],
            risks=[],
        ),
        RelationEdge(
            id=None,
            src_market_id="soft_a",
            src_outcome="yes",
            dst_market_id="soft_b",
            dst_outcome="yes",
            probability=0.8,
            probability_lower=0.8,
            probability_upper=0.8,
            confidence=0.7,
            relation_type="research_signal",
            source="demo",
            evidence=["Synthetic soft conditional edge."],
            risks=["Synthetic example only."],
        ),
    ]


def demo_constraints() -> list[GroupConstraint]:
    return [
        GroupConstraint(
            id=None,
            type="exactly_one",
            literals=[
                LiteralNode("candidate_a", "yes"),
                LiteralNode("candidate_b", "yes"),
                LiteralNode("candidate_c", "yes"),
            ],
            source="demo",
            description="Synthetic exactly-one election group.",
        )
    ]


def _book(market_id: str, outcome: str, token_id: str, price: float) -> TokenOrderBook:
    return TokenOrderBook(
        market_id=market_id,
        outcome=outcome,  # type: ignore[arg-type]
        token_id=token_id,
        asks=[OrderBookLevel(price=price, size=10.0)],
    )

