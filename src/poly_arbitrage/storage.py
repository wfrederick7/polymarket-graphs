from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Iterable

from .models import (
    CandidatePair,
    GroupConstraint,
    LiteralNode,
    Market,
    Opportunity,
    OrderBookLevel,
    RelationEdge,
    TokenOrderBook,
    normalize_outcome,
)


class Store:
    def __init__(self, path: str) -> None:
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self.conn.close()

    def init(self) -> None:
        self.conn.executescript(
            """
            create table if not exists markets (
              id text primary key,
              question text not null,
              description text not null default '',
              outcomes_json text not null,
              outcome_prices_json text not null,
              clob_token_ids_json text not null,
              end_date text,
              resolution_source text not null default '',
              group_item_title text not null default '',
              slug text not null default '',
              neg_risk_market_id text not null default '',
              event_id text not null default '',
              event_title text not null default '',
              volume real not null default 0,
              liquidity real not null default 0,
              active integer not null default 1,
              closed integer not null default 0,
              raw_json text not null default '{}'
            );

            create table if not exists embeddings (
              market_id text primary key references markets(id) on delete cascade,
              vector_json text not null
            );

            create table if not exists candidate_pairs (
              market_a_id text not null,
              market_b_id text not null,
              similarity real not null,
              source text not null,
              primary key (market_a_id, market_b_id)
            );

            create table if not exists orderbooks (
              token_id text primary key,
              market_id text not null references markets(id) on delete cascade,
              outcome text not null,
              asks_json text not null,
              bids_json text not null,
              timestamp text not null default '',
              min_order_size real,
              tick_size real
            );

            create table if not exists relation_edges (
              id integer primary key autoincrement,
              src_market_id text not null,
              src_outcome text not null,
              dst_market_id text not null,
              dst_outcome text not null,
              probability real not null,
              probability_lower real not null,
              probability_upper real not null,
              confidence real not null,
              relation_type text not null,
              source text not null,
              evidence_json text not null,
              risks_json text not null
            );

            create table if not exists group_constraints (
              id integer primary key autoincrement,
              type text not null,
              literals_json text not null,
              source text not null,
              description text not null default ''
            );

            create table if not exists opportunities (
              id integer primary key autoincrement,
              kind text not null,
              payload_json text not null
            );
            """
        )
        self.conn.commit()

    def upsert_markets(self, markets: Iterable[Market]) -> int:
        rows = list(markets)
        self.conn.executemany(
            """
            insert into markets (
              id, question, description, outcomes_json, outcome_prices_json, clob_token_ids_json,
              end_date, resolution_source, group_item_title, slug, neg_risk_market_id,
              event_id, event_title, volume, liquidity, active, closed, raw_json
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(id) do update set
              question=excluded.question,
              description=excluded.description,
              outcomes_json=excluded.outcomes_json,
              outcome_prices_json=excluded.outcome_prices_json,
              clob_token_ids_json=excluded.clob_token_ids_json,
              end_date=excluded.end_date,
              resolution_source=excluded.resolution_source,
              group_item_title=excluded.group_item_title,
              slug=excluded.slug,
              neg_risk_market_id=excluded.neg_risk_market_id,
              event_id=excluded.event_id,
              event_title=excluded.event_title,
              volume=excluded.volume,
              liquidity=excluded.liquidity,
              active=excluded.active,
              closed=excluded.closed,
              raw_json=excluded.raw_json
            """,
            [
                (
                    market.id,
                    market.question,
                    market.description,
                    json.dumps(market.outcomes),
                    json.dumps(market.outcome_prices),
                    json.dumps(market.clob_token_ids),
                    market.end_date,
                    market.resolution_source,
                    market.group_item_title,
                    market.slug,
                    market.neg_risk_market_id,
                    market.event_id,
                    market.event_title,
                    market.volume,
                    market.liquidity,
                    int(market.active),
                    int(market.closed),
                    json.dumps(market.raw),
                )
                for market in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def list_markets(self, active_only: bool = True, limit: int | None = None) -> list[Market]:
        sql = "select * from markets"
        params: list[Any] = []
        if active_only:
            sql += " where active = 1 and closed = 0"
        sql += " order by volume desc, liquidity desc, id"
        if limit is not None:
            sql += " limit ?"
            params.append(limit)
        return [_market_from_row(row) for row in self.conn.execute(sql, params).fetchall()]

    def upsert_embedding(self, market_id: str, vector: list[float]) -> None:
        self.conn.execute(
            """
            insert into embeddings (market_id, vector_json) values (?, ?)
            on conflict(market_id) do update set vector_json=excluded.vector_json
            """,
            (market_id, json.dumps(vector)),
        )
        self.conn.commit()

    def list_embeddings(self) -> dict[str, list[float]]:
        rows = self.conn.execute("select market_id, vector_json from embeddings").fetchall()
        return {row["market_id"]: [float(value) for value in json.loads(row["vector_json"])] for row in rows}

    def replace_candidate_pairs(self, pairs: Iterable[CandidatePair]) -> int:
        rows = list(pairs)
        self.conn.execute("delete from candidate_pairs")
        self.conn.executemany(
            """
            insert into candidate_pairs (market_a_id, market_b_id, similarity, source)
            values (?, ?, ?, ?)
            """,
            [(pair.market_a_id, pair.market_b_id, pair.similarity, pair.source) for pair in rows],
        )
        self.conn.commit()
        return len(rows)

    def list_candidate_pairs(self, limit: int | None = None) -> list[CandidatePair]:
        sql = "select * from candidate_pairs order by similarity desc"
        params: list[Any] = []
        if limit is not None:
            sql += " limit ?"
            params.append(limit)
        return [CandidatePair(row["market_a_id"], row["market_b_id"], row["similarity"], row["source"]) for row in self.conn.execute(sql, params)]

    def upsert_orderbooks(self, books: Iterable[TokenOrderBook]) -> int:
        rows = list(books)
        self.conn.executemany(
            """
            insert into orderbooks (
              token_id, market_id, outcome, asks_json, bids_json, timestamp, min_order_size, tick_size
            ) values (?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(token_id) do update set
              market_id=excluded.market_id,
              outcome=excluded.outcome,
              asks_json=excluded.asks_json,
              bids_json=excluded.bids_json,
              timestamp=excluded.timestamp,
              min_order_size=excluded.min_order_size,
              tick_size=excluded.tick_size
            """,
            [
                (
                    book.token_id,
                    book.market_id,
                    book.outcome,
                    _levels_json(book.asks),
                    _levels_json(book.bids),
                    book.timestamp,
                    book.min_order_size,
                    book.tick_size,
                )
                for book in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def list_orderbooks(self) -> dict[tuple[str, str], TokenOrderBook]:
        rows = self.conn.execute("select * from orderbooks").fetchall()
        return {(_book_from_row(row).market_id, _book_from_row(row).outcome): _book_from_row(row) for row in rows}

    def replace_hard_edges(self, edges: Iterable[RelationEdge]) -> int:
        self.conn.execute("delete from relation_edges where probability_lower >= 0.999999")
        return self.insert_relation_edges(edges)

    def insert_relation_edges(self, edges: Iterable[RelationEdge]) -> int:
        rows = list(edges)
        self.conn.executemany(
            """
            insert into relation_edges (
              src_market_id, src_outcome, dst_market_id, dst_outcome,
              probability, probability_lower, probability_upper, confidence,
              relation_type, source, evidence_json, risks_json
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    edge.src_market_id,
                    edge.src_outcome,
                    edge.dst_market_id,
                    edge.dst_outcome,
                    edge.probability,
                    edge.probability_lower,
                    edge.probability_upper,
                    edge.confidence,
                    edge.relation_type,
                    edge.source,
                    json.dumps(edge.evidence),
                    json.dumps(edge.risks),
                )
                for edge in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def list_relation_edges(self) -> list[RelationEdge]:
        rows = self.conn.execute("select * from relation_edges order by id").fetchall()
        return [_edge_from_row(row) for row in rows]

    def replace_group_constraints(self, constraints: Iterable[GroupConstraint]) -> int:
        rows = list(constraints)
        self.conn.execute("delete from group_constraints")
        self.conn.executemany(
            """
            insert into group_constraints (type, literals_json, source, description)
            values (?, ?, ?, ?)
            """,
            [
                (
                    constraint.type,
                    json.dumps([literal.__dict__ for literal in constraint.literals]),
                    constraint.source,
                    constraint.description,
                )
                for constraint in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def list_group_constraints(self) -> list[GroupConstraint]:
        rows = self.conn.execute("select * from group_constraints order by id").fetchall()
        return [_constraint_from_row(row) for row in rows]

    def replace_opportunities(self, opportunities: Iterable[Opportunity]) -> int:
        rows = list(opportunities)
        self.conn.execute("delete from opportunities")
        self.conn.executemany(
            "insert into opportunities (kind, payload_json) values (?, ?)",
            [(opportunity.kind, json.dumps(opportunity.to_json_dict())) for opportunity in rows],
        )
        self.conn.commit()
        return len(rows)

    def list_opportunities(self, limit: int | None = None) -> list[dict[str, Any]]:
        sql = "select payload_json from opportunities order by id"
        params: list[Any] = []
        if limit is not None:
            sql += " limit ?"
            params.append(limit)
        return [json.loads(row["payload_json"]) for row in self.conn.execute(sql, params).fetchall()]


def _market_from_row(row: sqlite3.Row) -> Market:
    return Market(
        id=row["id"],
        question=row["question"],
        description=row["description"],
        outcomes=json.loads(row["outcomes_json"]),
        outcome_prices=json.loads(row["outcome_prices_json"]),
        clob_token_ids={normalize_outcome(key): str(value) for key, value in json.loads(row["clob_token_ids_json"]).items()},
        end_date=row["end_date"],
        resolution_source=row["resolution_source"],
        group_item_title=row["group_item_title"],
        slug=row["slug"],
        neg_risk_market_id=row["neg_risk_market_id"],
        event_id=row["event_id"],
        event_title=row["event_title"],
        volume=float(row["volume"]),
        liquidity=float(row["liquidity"]),
        active=bool(row["active"]),
        closed=bool(row["closed"]),
        raw=json.loads(row["raw_json"]),
    )


def _levels_json(levels: list[OrderBookLevel]) -> str:
    return json.dumps([level.__dict__ for level in levels])


def _levels_from_json(value: str) -> list[OrderBookLevel]:
    return [OrderBookLevel(price=float(row["price"]), size=float(row["size"])) for row in json.loads(value)]


def _book_from_row(row: sqlite3.Row) -> TokenOrderBook:
    return TokenOrderBook(
        market_id=row["market_id"],
        outcome=normalize_outcome(row["outcome"]),
        token_id=row["token_id"],
        asks=_levels_from_json(row["asks_json"]),
        bids=_levels_from_json(row["bids_json"]),
        timestamp=row["timestamp"],
        min_order_size=row["min_order_size"],
        tick_size=row["tick_size"],
    )


def _edge_from_row(row: sqlite3.Row) -> RelationEdge:
    return RelationEdge(
        id=str(row["id"]),
        src_market_id=row["src_market_id"],
        src_outcome=normalize_outcome(row["src_outcome"]),
        dst_market_id=row["dst_market_id"],
        dst_outcome=normalize_outcome(row["dst_outcome"]),
        probability=float(row["probability"]),
        probability_lower=float(row["probability_lower"]),
        probability_upper=float(row["probability_upper"]),
        confidence=float(row["confidence"]),
        relation_type=row["relation_type"],
        source=row["source"],
        evidence=json.loads(row["evidence_json"]),
        risks=json.loads(row["risks_json"]),
    )


def _constraint_from_row(row: sqlite3.Row) -> GroupConstraint:
    literals = [LiteralNode(item["market_id"], normalize_outcome(item["outcome"])) for item in json.loads(row["literals_json"])]
    return GroupConstraint(
        id=str(row["id"]),
        type=row["type"],
        literals=literals,
        source=row["source"],
        description=row["description"],
    )

