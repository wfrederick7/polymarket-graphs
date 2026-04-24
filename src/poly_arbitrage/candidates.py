from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .embeddings import cosine
from .models import CandidatePair, Market, same_parent_group


def build_candidate_pairs(
    markets: list[Market],
    embeddings: dict[str, list[float]],
    top_k: int = 8,
    min_similarity: float = 0.18,
) -> list[CandidatePair]:
    pairs: dict[tuple[str, str], CandidatePair] = {}
    _add_embedding_pairs(pairs, markets, embeddings, top_k, min_similarity)
    _add_structural_pairs(pairs, markets)
    pairs = _remove_parent_group_pairs(pairs, markets)
    return sorted(pairs.values(), key=lambda pair: (pair.similarity, pair.source), reverse=True)


def _add_embedding_pairs(
    pairs: dict[tuple[str, str], CandidatePair],
    markets: list[Market],
    embeddings: dict[str, list[float]],
    top_k: int,
    min_similarity: float,
) -> None:
    ids = [market.id for market in markets if market.id in embeddings]
    if len(ids) < 2:
        return
    matrix = np.array([embeddings[market_id] for market_id in ids], dtype=float)
    if matrix.ndim != 2:
        return
    tree = cKDTree(matrix)
    market_by_id = {market.id: market for market in markets}
    for row_index, market_id in enumerate(ids):
        market = market_by_id[market_id]
        query_k = min(max(top_k + 1, 2), len(ids))
        eligible: list[tuple[str, float]] = []
        while True:
            distances, indexes = tree.query(matrix[row_index], k=query_k)
            distances = np.atleast_1d(distances)
            indexes = np.atleast_1d(indexes)
            eligible = []
            last_similarity = 1.0
            for distance, neighbor_index in zip(distances, indexes):
                other_id = ids[int(neighbor_index)]
                similarity = 1.0 - (float(distance) ** 2) / 2.0
                last_similarity = similarity
                if other_id == market_id:
                    continue
                other = market_by_id[other_id]
                if same_parent_group(market, other):
                    continue
                if similarity < min_similarity:
                    continue
                eligible.append((other_id, similarity))
            if len(eligible) >= top_k or query_k == len(ids) or last_similarity < min_similarity:
                break
            query_k = min(len(ids), max(query_k + 1, query_k * 2))

        for other_id, similarity in eligible[:top_k]:
            _upsert_pair(pairs, market_id, other_id, similarity, "cohere")


def _add_structural_pairs(pairs: dict[tuple[str, str], CandidatePair], markets: list[Market]) -> None:
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for market in markets:
        for key, value in [
            ("event", market.event_id),
            ("neg_risk", market.neg_risk_market_id),
            ("resolution_source", market.resolution_source),
            ("event_title", market.event_title.lower().strip()),
        ]:
            if value:
                buckets[(key, value)].append(market.id)
    for (kind, _value), ids in buckets.items():
        if len(ids) < 2 or len(ids) > 80:
            continue
        if kind == "neg_risk":
            continue
        for index, market_id in enumerate(ids):
            for other_id in ids[index + 1 :]:
                _upsert_pair(pairs, market_id, other_id, 1.0 if kind in {"event", "neg_risk"} else 0.5, kind)


def _remove_parent_group_pairs(
    pairs: dict[tuple[str, str], CandidatePair],
    markets: list[Market],
) -> dict[tuple[str, str], CandidatePair]:
    market_by_id = {market.id: market for market in markets}
    filtered: dict[tuple[str, str], CandidatePair] = {}
    for key, pair in pairs.items():
        left = market_by_id.get(pair.market_a_id)
        right = market_by_id.get(pair.market_b_id)
        if left and right and same_parent_group(left, right):
            continue
        filtered[key] = pair
    return filtered


def _upsert_pair(
    pairs: dict[tuple[str, str], CandidatePair],
    market_a_id: str,
    market_b_id: str,
    similarity: float,
    source: str,
) -> None:
    left, right = sorted([market_a_id, market_b_id])
    key = (left, right)
    current = pairs.get(key)
    if current is None or similarity > current.similarity:
        pairs[key] = CandidatePair(left, right, similarity, source)
