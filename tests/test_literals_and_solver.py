from poly_arbitrage.models import GroupConstraint, LiteralNode, Market, OrderBookLevel, RelationEdge, TokenOrderBook
from poly_arbitrage.relations import HardRelationClassifier
from poly_arbitrage.solver import LiteralArbitrageScanner, SolverConfig, feasible_worlds, literal_value


def market(market_id: str, question: str = "") -> Market:
    return Market(
        id=market_id,
        question=question or market_id,
        outcomes=["Yes", "No"],
        clob_token_ids={"yes": f"{market_id}_yes", "no": f"{market_id}_no"},
    )


def book(market_id: str, outcome: str, price: float, size: float = 10.0) -> TokenOrderBook:
    return TokenOrderBook(
        market_id=market_id,
        outcome=outcome,  # type: ignore[arg-type]
        token_id=f"{market_id}_{outcome}",
        asks=[OrderBookLevel(price=price, size=size)],
    )


def hard_edge(src_market: str, src_outcome: str, dst_market: str, dst_outcome: str) -> RelationEdge:
    return RelationEdge(
        id="edge-hard",
        src_market_id=src_market,
        src_outcome=src_outcome,  # type: ignore[arg-type]
        dst_market_id=dst_market,
        dst_outcome=dst_outcome,  # type: ignore[arg-type]
        probability=1.0,
        probability_lower=1.0,
        probability_upper=1.0,
        confidence=1.0,
        relation_type="test",
        source="test",
    )


def soft_edge(src_market: str, src_outcome: str, dst_market: str, dst_outcome: str, lower: float) -> RelationEdge:
    return RelationEdge(
        id="edge-soft",
        src_market_id=src_market,
        src_outcome=src_outcome,  # type: ignore[arg-type]
        dst_market_id=dst_market,
        dst_outcome=dst_outcome,  # type: ignore[arg-type]
        probability=lower,
        probability_lower=lower,
        probability_upper=lower,
        confidence=0.7,
        relation_type="research_signal",
        source="test",
    )


def test_literal_complement_is_exactly_one():
    worlds = feasible_worlds(["a"], [], [])
    assert len(worlds) == 2
    for world in worlds:
        yes = literal_value(world, LiteralNode("a", "yes"))
        no = literal_value(world, LiteralNode("a", "no"))
        assert yes != no
        assert yes or no


def test_hard_implication_finds_two_leg_arbitrage():
    markets = {"a": market("a"), "b": market("b")}
    books = {
        ("a", "no"): book("a", "no", 0.50),
        ("b", "yes"): book("b", "yes", 0.40),
    }
    scanner = LiteralArbitrageScanner(markets, books, [hard_edge("a", "yes", "b", "yes")], [])

    opportunities = scanner.scan()

    risk_free = [item for item in opportunities if item.kind == "risk_free_arbitrage"]
    assert len(risk_free) == 1
    assert round(risk_free[0].total_cost, 6) == 0.9
    assert round(risk_free[0].profit_lower, 6) == 0.1
    assert {(leg.market_id, leg.outcome) for leg in risk_free[0].legs} == {("a", "no"), ("b", "yes")}


def test_exactly_one_group_finds_yes_basket_arbitrage():
    markets = {item: market(item) for item in ["a", "b", "c"]}
    books = {
        ("a", "yes"): book("a", "yes", 0.20),
        ("b", "yes"): book("b", "yes", 0.30),
        ("c", "yes"): book("c", "yes", 0.40),
    }
    constraint = GroupConstraint(
        id="group",
        type="exactly_one",
        literals=[LiteralNode("a", "yes"), LiteralNode("b", "yes"), LiteralNode("c", "yes")],
        source="test",
    )

    opportunities = LiteralArbitrageScanner(markets, books, [], [constraint]).scan()

    assert len(opportunities) == 1
    assert opportunities[0].kind == "risk_free_arbitrage"
    assert round(opportunities[0].total_cost, 6) == 0.9
    assert {(leg.market_id, leg.outcome) for leg in opportunities[0].legs} == {
        ("a", "yes"),
        ("b", "yes"),
        ("c", "yes"),
    }


def test_at_most_one_group_finds_normalized_no_basket_arbitrage():
    markets = {item: market(item) for item in ["a", "b", "c"]}
    books = {
        ("a", "no"): book("a", "no", 0.60),
        ("b", "no"): book("b", "no", 0.60),
        ("c", "no"): book("c", "no", 0.60),
    }
    constraint = GroupConstraint(
        id="group",
        type="at_most_one",
        literals=[LiteralNode("a", "yes"), LiteralNode("b", "yes"), LiteralNode("c", "yes")],
        source="test",
    )

    opportunities = LiteralArbitrageScanner(markets, books, [], [constraint]).scan()

    assert len(opportunities) == 1
    assert round(opportunities[0].total_cost, 6) == 0.9
    assert all(round(leg.size, 6) == 0.5 for leg in opportunities[0].legs)


def test_sibling_bucket_markets_do_not_create_subset_edges():
    left = Market(
        id="left",
        question="Will sentence be less than 5 years?",
        group_item_title="Less than 5 years",
        neg_risk_market_id="group-1",
    )
    right = Market(
        id="right",
        question="Will sentence be no prison time?",
        group_item_title="No prison time",
        neg_risk_market_id="group-1",
    )

    edges = HardRelationClassifier().classify(left, right, siblings=[left, right])

    assert edges == []


def test_soft_edge_is_not_risk_free_and_only_reports_positive_robust_ev():
    markets = {"a": market("a"), "b": market("b")}
    edge = soft_edge("a", "yes", "b", "yes", 0.8)

    expensive_books = {
        ("a", "no"): book("a", "no", 0.30),
        ("b", "yes"): book("b", "yes", 0.60),
    }
    expensive = LiteralArbitrageScanner(markets, expensive_books, [edge], [], SolverConfig(min_ev_buffer=0.0)).scan()
    assert expensive == []

    cheap_books = {
        ("a", "no"): book("a", "no", 0.20),
        ("b", "yes"): book("b", "yes", 0.30),
    }
    cheap = LiteralArbitrageScanner(markets, cheap_books, [edge], [], SolverConfig(min_ev_buffer=0.0)).scan()

    assert len(cheap) == 1
    assert cheap[0].kind == "robust_ev_opportunity"
    assert round(cheap[0].worst_case_expected_payout_lower or 0.0, 6) == 0.8
    assert round(cheap[0].profit_lower, 6) == 0.3

