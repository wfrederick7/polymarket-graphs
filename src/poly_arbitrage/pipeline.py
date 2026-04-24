from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
from typing import Any, Callable

from .candidates import build_candidate_pairs
from .config import Config
from .demo import demo_constraints, demo_edges, demo_markets, demo_orderbooks
from .embeddings import CohereEmbedder
from .models import Market, RelationEdge, normalize_outcome
from .polymarket import PolymarketClobClient, PolymarketGammaClient
from .relations import HardRelationClassifier, infer_group_constraints
from .solver import LiteralArbitrageScanner, SolverConfig
from .storage import Store


def init_store(config: Config) -> Store:
    store = Store(config.db_path)
    store.init()
    return store


def reset_database(config: Config) -> None:
    for suffix in ["", "-wal", "-shm"]:
        path = Path(f"{config.db_path}{suffix}")
        if path.exists():
            path.unlink()


def ingest_markets(config: Config, limit: int, offset: int = 0) -> int:
    store = init_store(config)
    try:
        markets = PolymarketGammaClient(config.gamma_url).fetch_markets(limit=limit, offset=offset)
        return store.upsert_markets(markets)
    finally:
        store.close()


def load_demo(config: Config) -> list[dict[str, Any]]:
    store = init_store(config)
    try:
        store.upsert_markets(demo_markets())
        store.upsert_orderbooks(demo_orderbooks())
        store.insert_relation_edges(demo_edges())
        store.replace_group_constraints(demo_constraints())
    finally:
        store.close()
    return scan_opportunities(config)


def run_all(
    config: Config,
    limit: int = 500,
    offset: int = 0,
    top_k: int = 8,
    min_similarity: float = 0.5,
    pair_limit: int | None = None,
    soft_input: str | None = None,
    max_markets_per_component: int = 12,
    openrouter_workers: int = 8,
) -> dict[str, Any]:
    if not config.cohere_api_key:
        raise RuntimeError("COHERE_API_KEY is required before running run-all.")
    if not config.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required before running run-all.")
    result: dict[str, Any] = {}
    result["markets"] = ingest_markets(config, limit=limit, offset=offset)
    result["orderbooks"] = fetch_orderbooks(config)
    result["embeddings"] = embed_markets(config)
    result["candidate_pairs"] = build_candidates(config, market_limit=None, top_k=top_k, min_similarity=min_similarity)
    edge_count, constraint_count = classify_hard_relations(
        config,
        pair_limit=pair_limit,
        max_workers=openrouter_workers,
    )
    result["hard_edges"] = edge_count
    result["group_constraints"] = constraint_count
    if soft_input:
        result["soft_edges"] = import_soft_relations(config, soft_input)
    opportunities = scan_opportunities(config, max_markets_per_component=max_markets_per_component)
    result["opportunities"] = opportunities
    return result


def fetch_orderbooks(config: Config, market_limit: int | None = None, batch_size: int = 100) -> int:
    store = init_store(config)
    client = PolymarketClobClient(config.clob_url)
    try:
        markets = store.list_markets(limit=market_limit)
        token_map: dict[str, tuple[Market, str]] = {}
        for market in markets:
            for outcome, token_id in market.clob_token_ids.items():
                token_map[token_id] = (market, outcome)
        books = []
        token_ids = list(token_map)
        for start in range(0, len(token_ids), batch_size):
            chunk = token_ids[start : start + batch_size]
            payload = client.fetch_books(chunk)
            for token_id in chunk:
                row = payload.get(token_id)
                if not row:
                    continue
                market, outcome = token_map[token_id]
                books.append(client.normalize_book(market, outcome, row))
        return store.upsert_orderbooks(books)
    finally:
        store.close()


def embed_markets(config: Config, market_limit: int | None = None) -> int:
    if not config.cohere_api_key:
        raise RuntimeError("COHERE_API_KEY is required; this project intentionally has no non-Cohere embedding fallback.")
    store = init_store(config)
    try:
        markets = store.list_markets(limit=market_limit)
        embedder = CohereEmbedder(config.cohere_api_key, model=config.cohere_model, base_url=config.cohere_base_url)
        vectors = embedder.embed_many([market.text_for_embedding for market in markets])
        for market, vector in zip(markets, vectors):
            store.upsert_embedding(market.id, vector)
        return len(vectors)
    finally:
        store.close()


def build_candidates(config: Config, market_limit: int | None, top_k: int, min_similarity: float) -> int:
    store = init_store(config)
    try:
        markets = store.list_markets(limit=market_limit)
        embeddings = store.list_embeddings()
        pairs = build_candidate_pairs(markets, embeddings, top_k=top_k, min_similarity=min_similarity)
        return store.replace_candidate_pairs(pairs)
    finally:
        store.close()


def classify_hard_relations(
    config: Config,
    pair_limit: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    max_workers: int = 8,
) -> tuple[int, int]:
    store = init_store(config)
    classifier = HardRelationClassifier(
        openrouter_api_key=config.openrouter_api_key,
        openrouter_model=config.openrouter_model,
        openrouter_base_url=config.openrouter_base_url,
        openrouter_site_url=config.openrouter_site_url,
        openrouter_app_name=config.openrouter_app_name,
    )
    try:
        markets = {market.id: market for market in store.list_markets(active_only=False)}
        groups = _groups_for_context(list(markets.values()))
        constraints = infer_group_constraints(list(markets.values()))
        pairs = store.list_candidate_pairs(limit=pair_limit)
        total = len(pairs)
        edges: list[RelationEdge] = []
        if total == 0:
            store.replace_hard_edges([])
            return 0, store.replace_group_constraints(constraints)

        workers = max(1, min(max_workers, total))

        def classify_pair(pair: Any) -> list[RelationEdge]:
            if should_cancel and should_cancel():
                raise RuntimeError("Run cancelled.")
            market_a = markets.get(pair.market_a_id)
            market_b = markets.get(pair.market_b_id)
            if not market_a or not market_b:
                return []
            siblings = _siblings(market_a, market_b, groups)
            return classifier.classify(market_a, market_b, siblings=siblings)

        done = 0
        iterator = iter(pairs)
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = set()
        try:
            for _ in range(workers):
                try:
                    futures.add(executor.submit(classify_pair, next(iterator)))
                except StopIteration:
                    break
            while futures:
                if should_cancel and should_cancel():
                    raise RuntimeError("Run cancelled.")
                completed, futures = wait(futures, return_when=FIRST_COMPLETED, timeout=0.5)
                if not completed:
                    continue
                for future in completed:
                    try:
                        edges.extend(future.result())
                    except Exception:
                        pass
                    done += 1
                    if progress_callback:
                        progress_callback(done, total)
                    if should_cancel and should_cancel():
                        raise RuntimeError("Run cancelled.")
                    try:
                        futures.add(executor.submit(classify_pair, next(iterator)))
                    except StopIteration:
                        pass
        except Exception:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        edge_count = store.replace_hard_edges(edges)
        constraint_count = store.replace_group_constraints(constraints)
        return edge_count, constraint_count
    finally:
        store.close()


def import_soft_relations(config: Config, input_path: str) -> int:
    store = init_store(config)
    try:
        edges = [_soft_edge_from_json(json.loads(line)) for line in Path(input_path).read_text().splitlines() if line.strip()]
        return store.insert_relation_edges(edges)
    finally:
        store.close()


def scan_opportunities(
    config: Config,
    target_payout: float = 1.0,
    min_profit_buffer: float = 0.0,
    min_ev_buffer: float = 0.0,
    max_markets_per_component: int = 12,
    max_soft_path_length: int = 3,
) -> list[dict[str, Any]]:
    store = init_store(config)
    try:
        markets = {market.id: market for market in store.list_markets(active_only=False)}
        books = store.list_orderbooks()
        edges = store.list_relation_edges()
        constraints = store.list_group_constraints()
        scanner = LiteralArbitrageScanner(
            markets,
            books,
            edges,
            constraints,
            SolverConfig(
                target_payout=target_payout,
                min_profit_buffer=min_profit_buffer,
                min_ev_buffer=min_ev_buffer,
                max_markets_per_component=max_markets_per_component,
                max_soft_path_length=max_soft_path_length,
            ),
        )
        opportunities = scanner.scan()
        store.replace_opportunities(opportunities)
        return [opportunity.to_json_dict() for opportunity in opportunities]
    finally:
        store.close()


def list_opportunities(config: Config, limit: int | None = None) -> list[dict[str, Any]]:
    store = init_store(config)
    try:
        return store.list_opportunities(limit=limit)
    finally:
        store.close()


def _groups_for_context(markets: list[Market]) -> dict[str, list[Market]]:
    groups: dict[str, list[Market]] = {}
    for market in markets:
        for key in [f"event:{market.event_id}" if market.event_id else "", f"neg:{market.neg_risk_market_id}" if market.neg_risk_market_id else ""]:
            if key:
                groups.setdefault(key, []).append(market)
    return groups


def _siblings(market_a: Market, market_b: Market, groups: dict[str, list[Market]]) -> list[Market]:
    siblings: dict[str, Market] = {}
    for market in [market_a, market_b]:
        for key in [f"event:{market.event_id}" if market.event_id else "", f"neg:{market.neg_risk_market_id}" if market.neg_risk_market_id else ""]:
            for sibling in groups.get(key, []):
                siblings[sibling.id] = sibling
    return list(siblings.values())


def _soft_edge_from_json(data: dict[str, Any]) -> RelationEdge:
    probability = float(data["probability"])
    probability_lower = float(data.get("probability_lower", probability))
    probability_upper = float(data.get("probability_upper", probability))
    if not (0.0 <= probability_lower <= probability <= probability_upper <= 1.0):
        raise ValueError("Soft edge probabilities must satisfy 0 <= lower <= probability <= upper <= 1.")
    return RelationEdge(
        id=None,
        src_market_id=str(data["src_market_id"]),
        src_outcome=normalize_outcome(str(data["src_outcome"])),
        dst_market_id=str(data["dst_market_id"]),
        dst_outcome=normalize_outcome(str(data["dst_outcome"])),
        probability=probability,
        probability_lower=probability_lower,
        probability_upper=probability_upper,
        confidence=float(data.get("confidence", 0.0)),
        relation_type=str(data.get("relation_type", "research_signal")),
        source=str(data.get("source", "research_agent")),
        evidence=[str(item) for item in data.get("evidence", [])],
        risks=[str(item) for item in data.get("risks", [])],
    )
