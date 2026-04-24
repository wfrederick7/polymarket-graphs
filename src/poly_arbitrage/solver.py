from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np
from scipy.optimize import linprog

from .models import (
    GroupConstraint,
    LiteralNode,
    Market,
    Opportunity,
    OrderBookLevel,
    Outcome,
    RelationEdge,
    TokenOrderBook,
    TradeLeg,
    complement,
)


@dataclass(frozen=True)
class SolverConfig:
    target_payout: float = 1.0
    min_profit_buffer: float = 0.0
    min_ev_buffer: float = 0.0
    max_markets_per_component: int = 12
    max_soft_path_length: int = 3
    max_soft_paths: int = 500


class LiteralArbitrageScanner:
    def __init__(
        self,
        markets: dict[str, Market],
        books: dict[tuple[str, str], TokenOrderBook],
        edges: list[RelationEdge],
        group_constraints: list[GroupConstraint],
        config: SolverConfig | None = None,
    ) -> None:
        self.markets = markets
        self.books = books
        self.edges = edges
        self.group_constraints = group_constraints
        self.config = config or SolverConfig()

    def scan(self) -> list[Opportunity]:
        opportunities: list[Opportunity] = []
        opportunities.extend(self.scan_risk_free())
        opportunities.extend(self.scan_robust_ev())
        return sorted(opportunities, key=lambda item: item.profit_lower, reverse=True)

    def scan_risk_free(self) -> list[Opportunity]:
        hard_edges = [edge for edge in self.edges if edge.is_hard]
        opportunities: list[Opportunity] = []
        for component in _components(self.markets, hard_edges, self.group_constraints):
            if len(component) > self.config.max_markets_per_component:
                continue
            component_books = _component_books(component, self.books)
            if not component_books:
                continue
            worlds = feasible_worlds(component, hard_edges, self.group_constraints)
            if not worlds:
                continue
            opportunity = self._solve_component_risk_free(component, worlds, component_books, hard_edges)
            if opportunity:
                opportunities.append(opportunity)
        return opportunities

    def scan_robust_ev(self) -> list[Opportunity]:
        hard_edges = [edge for edge in self.edges if edge.is_hard]
        soft_paths = _soft_paths(self.edges, self.config.max_soft_path_length, self.config.max_soft_paths)
        opportunities: list[Opportunity] = []
        seen: set[tuple[str, str, str, str, tuple[str, ...]]] = set()
        for src, dst, probability_lower, edge_ids, risks in soft_paths:
            if probability_lower >= 1.0 - 1e-12:
                continue
            key = (src.market_id, src.outcome, dst.market_id, dst.outcome, tuple(edge_ids))
            if key in seen:
                continue
            seen.add(key)
            component = _hard_component_for({src.market_id, dst.market_id}, self.markets, hard_edges, self.group_constraints)
            if len(component) > self.config.max_markets_per_component:
                continue
            worlds = feasible_worlds(component, hard_edges, self.group_constraints)
            if not worlds:
                continue
            opportunity = self._solve_soft_edge(src, dst, probability_lower, edge_ids, risks, worlds)
            if opportunity:
                opportunities.append(opportunity)
        return opportunities

    def _solve_component_risk_free(
        self,
        component: set[str],
        worlds: list[dict[str, bool]],
        books: list[TokenOrderBook],
        hard_edges: list[RelationEdge],
    ) -> Opportunity | None:
        instruments = _instruments(books)
        if not instruments:
            return None

        c = np.array([instrument[3].price for instrument in instruments], dtype=float)
        bounds = [(0.0, instrument[3].size) for instrument in instruments]
        a_ub = []
        b_ub = []
        for world in worlds:
            payout = []
            for market_id, outcome, _token_id, _level in instruments:
                payout.append(1.0 if literal_value(world, LiteralNode(market_id, outcome)) else 0.0)
            a_ub.append([-value for value in payout])
            b_ub.append(-self.config.target_payout)
        result = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if not result.success:
            return None
        quantities = np.array(result.x, dtype=float)
        if result.fun >= self.config.target_payout - self.config.min_profit_buffer - 1e-9:
            return None
        min_payout = min(_portfolio_payout(world, instruments, quantities) for world in worlds)
        legs = _legs_from_solution(instruments, quantities)
        if not legs:
            return None
        total_cost = float(result.fun)
        profit = min_payout - total_cost
        edge_ids = [str(edge.id) for edge in hard_edges if edge.id and edge.src_market_id in component and edge.dst_market_id in component]
        return Opportunity(
            kind="risk_free_arbitrage",
            total_cost=total_cost,
            guaranteed_payout_lower=min_payout,
            worst_case_expected_payout_lower=None,
            profit_lower=profit,
            roi_lower=profit / total_cost if total_cost > 0 else 0.0,
            legs=legs,
            supporting_edges=edge_ids,
            assumptions=["Hard literal constraints and group constraints are correct.", "Ask-side orderbook depth is executable."],
            risks=[],
        )

    def _solve_soft_edge(
        self,
        src: LiteralNode,
        dst: LiteralNode,
        probability_lower: float,
        edge_ids: list[str],
        risks: list[str],
        worlds: list[dict[str, bool]],
    ) -> Opportunity | None:
        leg_literals = [dst, src.complement()]
        legs: list[TradeLeg] = []
        total_cost = 0.0
        for literal in leg_literals:
            book = self.books.get((literal.market_id, literal.outcome))
            if not book:
                return None
            fill = book.cost_to_buy(1.0)
            if fill is None:
                return None
            cost, avg_price = fill
            total_cost += cost
            legs.append(
                TradeLeg(
                    market_id=literal.market_id,
                    outcome=literal.outcome,
                    token_id=book.token_id,
                    side="buy",
                    size=1.0,
                    avg_price=avg_price,
                    cost=cost,
                )
            )

        payout_vector = np.array([sum(1.0 for literal in leg_literals if literal_value(world, literal)) for world in worlds])
        objective = payout_vector
        a_ub = []
        b_ub = []
        conditional = []
        for world in worlds:
            src_true = 1.0 if literal_value(world, src) else 0.0
            both_true = 1.0 if literal_value(world, src) and literal_value(world, dst) else 0.0
            conditional.append(-(both_true - probability_lower * src_true))
        a_ub.append(conditional)
        b_ub.append(0.0)
        a_eq = [np.ones(len(worlds))]
        b_eq = [1.0]
        result = linprog(
            objective,
            A_ub=np.array(a_ub),
            b_ub=np.array(b_ub),
            A_eq=np.array(a_eq),
            b_eq=np.array(b_eq),
            bounds=[(0.0, 1.0)] * len(worlds),
            method="highs",
        )
        if not result.success:
            return None
        worst_expected = float(result.fun)
        profit = worst_expected - total_cost
        if profit <= self.config.min_ev_buffer + 1e-9:
            return None
        return Opportunity(
            kind="robust_ev_opportunity",
            total_cost=total_cost,
            guaranteed_payout_lower=None,
            worst_case_expected_payout_lower=worst_expected,
            profit_lower=profit,
            roi_lower=profit / total_cost if total_cost > 0 else 0.0,
            legs=legs,
            supporting_edges=edge_ids,
            assumptions=[f"Soft path lower bound P({dst.key}|{src.key}) >= {probability_lower:.4f}.", "Ask-side orderbook depth is executable."],
            risks=risks + ["This is not risk-free arbitrage."],
        )


def feasible_worlds(
    market_ids: Iterable[str],
    hard_edges: list[RelationEdge],
    group_constraints: list[GroupConstraint],
) -> list[dict[str, bool]]:
    ids = sorted(set(market_ids))
    worlds: list[dict[str, bool]] = []
    for values in product([False, True], repeat=len(ids)):
        world = dict(zip(ids, values))
        if _satisfies_hard_edges(world, hard_edges) and _satisfies_group_constraints(world, group_constraints):
            worlds.append(world)
    return worlds


def literal_value(world: dict[str, bool], literal: LiteralNode) -> bool:
    yes_value = world.get(literal.market_id, False)
    return yes_value if literal.outcome == "yes" else not yes_value


def _satisfies_hard_edges(world: dict[str, bool], hard_edges: list[RelationEdge]) -> bool:
    for edge in hard_edges:
        if edge.src_market_id not in world or edge.dst_market_id not in world:
            continue
        if literal_value(world, edge.src) and not literal_value(world, edge.dst):
            return False
    return True


def _satisfies_group_constraints(world: dict[str, bool], constraints: list[GroupConstraint]) -> bool:
    for constraint in constraints:
        relevant = [literal for literal in constraint.literals if literal.market_id in world]
        if not relevant:
            continue
        count = sum(1 for literal in relevant if literal_value(world, literal))
        if constraint.type == "exactly_one" and count != 1:
            return False
        if constraint.type == "at_most_one" and count > 1:
            return False
        if constraint.type == "at_least_one" and count < 1:
            return False
    return True


def _components(
    markets: dict[str, Market],
    hard_edges: list[RelationEdge],
    group_constraints: list[GroupConstraint],
) -> list[set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for market_id in markets:
        adjacency[market_id].add(market_id)
    for edge in hard_edges:
        if edge.src_market_id in markets and edge.dst_market_id in markets:
            adjacency[edge.src_market_id].add(edge.dst_market_id)
            adjacency[edge.dst_market_id].add(edge.src_market_id)
    for constraint in group_constraints:
        ids = [literal.market_id for literal in constraint.literals if literal.market_id in markets]
        for market_id in ids:
            adjacency[market_id].update(ids)
    seen: set[str] = set()
    components: list[set[str]] = []
    for market_id in sorted(markets):
        if market_id in seen:
            continue
        queue = deque([market_id])
        seen.add(market_id)
        component: set[str] = set()
        while queue:
            current = queue.popleft()
            component.add(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return components


def _hard_component_for(
    seeds: set[str],
    markets: dict[str, Market],
    hard_edges: list[RelationEdge],
    group_constraints: list[GroupConstraint],
) -> set[str]:
    for component in _components(markets, hard_edges, group_constraints):
        if component & seeds:
            return component | seeds
    return seeds


def _component_books(component: set[str], books: dict[tuple[str, str], TokenOrderBook]) -> list[TokenOrderBook]:
    return [book for (market_id, _outcome), book in books.items() if market_id in component and book.asks]


def _instruments(books: list[TokenOrderBook]) -> list[tuple[str, Outcome, str, OrderBookLevel]]:
    instruments: list[tuple[str, Outcome, str, OrderBookLevel]] = []
    for book in books:
        for level in book.asks:
            if 0 < level.price <= 1 and level.size > 0:
                instruments.append((book.market_id, book.outcome, book.token_id, level))
    return instruments


def _portfolio_payout(
    world: dict[str, bool],
    instruments: list[tuple[str, Outcome, str, OrderBookLevel]],
    quantities: np.ndarray,
) -> float:
    total = 0.0
    for quantity, (market_id, outcome, _token_id, _level) in zip(quantities, instruments):
        if quantity > 1e-9 and literal_value(world, LiteralNode(market_id, outcome)):
            total += float(quantity)
    return total


def _legs_from_solution(
    instruments: list[tuple[str, Outcome, str, OrderBookLevel]],
    quantities: np.ndarray,
) -> list[TradeLeg]:
    grouped: dict[tuple[str, Outcome, str], tuple[float, float]] = {}
    for quantity, (market_id, outcome, token_id, level) in zip(quantities, instruments):
        if quantity <= 1e-8:
            continue
        key = (market_id, outcome, token_id)
        size, cost = grouped.get(key, (0.0, 0.0))
        grouped[key] = (size + float(quantity), cost + float(quantity) * level.price)
    legs: list[TradeLeg] = []
    for (market_id, outcome, token_id), (size, cost) in sorted(grouped.items()):
        legs.append(
            TradeLeg(
                market_id=market_id,
                outcome=outcome,
                token_id=token_id,
                side="buy",
                size=size,
                avg_price=cost / size if size > 0 else 0.0,
                cost=cost,
            )
        )
    return legs


def _soft_paths(
    edges: list[RelationEdge],
    max_length: int,
    max_paths: int,
) -> list[tuple[LiteralNode, LiteralNode, float, list[str], list[str]]]:
    adjacency: dict[LiteralNode, list[RelationEdge]] = defaultdict(list)
    for edge in edges:
        if edge.probability_lower > 0:
            adjacency[edge.src].append(edge)
    paths: list[tuple[LiteralNode, LiteralNode, float, list[str], list[str]]] = []
    for edge in edges:
        _walk_soft_paths(
            start=edge.src,
            current=edge.dst,
            probability=edge.probability_lower,
            edge_ids=[str(edge.id or "")],
            risks=list(edge.risks),
            has_soft=not edge.is_hard,
            adjacency=adjacency,
            paths=paths,
            visited={edge.src, edge.dst},
            max_length=max_length,
            max_paths=max_paths,
        )
        if len(paths) >= max_paths:
            break
    return paths[:max_paths]


def _walk_soft_paths(
    start: LiteralNode,
    current: LiteralNode,
    probability: float,
    edge_ids: list[str],
    risks: list[str],
    has_soft: bool,
    adjacency: dict[LiteralNode, list[RelationEdge]],
    paths: list[tuple[LiteralNode, LiteralNode, float, list[str], list[str]]],
    visited: set[LiteralNode],
    max_length: int,
    max_paths: int,
) -> None:
    if len(paths) >= max_paths:
        return
    if has_soft:
        paths.append((start, current, probability, [edge_id for edge_id in edge_ids if edge_id], risks))
    if len(edge_ids) >= max_length:
        return
    for edge in adjacency.get(current, []):
        if edge.dst in visited:
            continue
        _walk_soft_paths(
            start=start,
            current=edge.dst,
            probability=probability * edge.probability_lower,
            edge_ids=edge_ids + [str(edge.id or "")],
            risks=risks + edge.risks,
            has_soft=has_soft or not edge.is_hard,
            adjacency=adjacency,
            paths=paths,
            visited=visited | {edge.dst},
            max_length=max_length,
            max_paths=max_paths,
        )

