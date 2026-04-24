from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import ceil
from threading import Lock, Thread
from time import time
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from .config import Config
from .pipeline import (
    build_candidates,
    classify_hard_relations,
    embed_markets,
    fetch_orderbooks,
    ingest_markets,
    load_demo,
    reset_database,
    scan_opportunities,
)
from .storage import Store


JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = Lock()


def serve(config: Config, host: str = "127.0.0.1", port: int = 8765) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    handler = _make_handler(config)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Polymarket Literal Arb UI listening on http://{host}:{port}")
    server.serve_forever()


def _make_handler(base_config: Config) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_html(INDEX_HTML)
            elif path == "/api/status":
                self._send_json(_status(base_config))
            elif path == "/api/opportunities":
                self._send_json({"opportunities": _opportunities(base_config)})
            elif path == "/api/markets":
                self._send_json({"markets": _markets(base_config)})
            elif path == "/api/graph":
                self._send_json({"graph": _graph(base_config, parse_qs(urlparse(self.path).query))})
            elif path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                self._send_json({"job": _get_job(job_id)})
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            payload = self._read_json()
            try:
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    job_id = path.split("/")[-2]
                    self._send_json({"ok": True, "job": _cancel_job(job_id)})
                elif path == "/api/demo":
                    opportunities = load_demo(base_config)
                    self._send_json({"ok": True, "opportunities": opportunities, "status": _status(base_config)})
                elif path == "/api/run-live":
                    config = base_config.with_api_keys(
                        cohere_api_key=str(payload.get("cohere_api_key") or "").strip() or None,
                        openrouter_api_key=str(payload.get("openrouter_api_key") or "").strip() or None,
                        openrouter_model=str(payload.get("openrouter_model") or "").strip() or None,
                    )
                    job_id = _start_live_job(
                        config,
                        limit=int(payload.get("limit") or 500),
                        top_k=int(payload.get("top_k") or 8),
                        min_similarity=float(payload.get("min_similarity") or 0.5),
                        pair_limit=_optional_int(payload.get("pair_limit")),
                        max_markets_per_component=int(payload.get("max_markets_per_component") or 12),
                        openrouter_workers=int(payload.get("openrouter_workers") or 8),
                    )
                    self._send_json({"ok": True, "job_id": job_id})
                elif path == "/api/run-graph":
                    config = base_config.with_api_keys(
                        cohere_api_key=str(payload.get("cohere_api_key") or "").strip() or None,
                        openrouter_api_key=str(payload.get("openrouter_api_key") or "").strip() or None,
                        openrouter_model=str(payload.get("openrouter_model") or "").strip() or None,
                    )
                    job_id = _start_graph_job(
                        config,
                        limit=int(payload.get("limit") or 500),
                        top_k=int(payload.get("top_k") or 8),
                        min_similarity=float(payload.get("min_similarity") or 0.5),
                        pair_limit=_optional_int(payload.get("pair_limit")),
                        openrouter_workers=int(payload.get("openrouter_workers") or 8),
                    )
                    self._send_json({"ok": True, "job_id": job_id})
                elif path == "/api/rescan":
                    config = base_config.with_api_keys(
                        cohere_api_key=str(payload.get("cohere_api_key") or "").strip() or None,
                        openrouter_api_key=str(payload.get("openrouter_api_key") or "").strip() or None,
                        openrouter_model=str(payload.get("openrouter_model") or "").strip() or None,
                    )
                    opportunities = scan_opportunities(
                        config,
                        min_profit_buffer=float(payload.get("min_profit_buffer") or 0.0),
                        min_ev_buffer=float(payload.get("min_ev_buffer") or 0.0),
                        max_markets_per_component=int(payload.get("max_markets_per_component") or 12),
                    )
                    self._send_json({"ok": True, "opportunities": opportunities, "status": _status(config)})
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "status": _status(base_config)}, status=HTTPStatus.BAD_REQUEST)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_html(self, body: str) -> None:
            encoded = body.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return Handler


def _status(config: Config) -> dict[str, Any]:
    store = Store(config.db_path)
    store.init()
    try:
        counts = {}
        for table in [
            "markets",
            "orderbooks",
            "embeddings",
            "candidate_pairs",
            "relation_edges",
            "group_constraints",
            "opportunities",
        ]:
            counts[table] = store.conn.execute(f"select count(*) from {table}").fetchone()[0]
        return {
            "db_path": config.db_path,
            "cohere_key_configured": bool(config.cohere_api_key),
            "cohere_model": config.cohere_model,
            "openrouter_key_configured": bool(config.openrouter_api_key),
            "openrouter_model": config.openrouter_model,
            "gamma_url": config.gamma_url,
            "clob_url": config.clob_url,
            "counts": counts,
        }
    finally:
        store.close()


def _opportunities(config: Config) -> list[dict[str, Any]]:
    store = Store(config.db_path)
    store.init()
    try:
        return store.list_opportunities(limit=100)
    finally:
        store.close()


def _markets(config: Config) -> list[dict[str, Any]]:
    store = Store(config.db_path)
    store.init()
    try:
        markets = store.list_markets(active_only=False, limit=50)
        return [
            {
                "id": market.id,
                "question": market.question,
                "event_title": market.event_title,
                "group_item_title": market.group_item_title,
                "volume": market.volume,
                "liquidity": market.liquidity,
                "tokens": market.clob_token_ids,
            }
            for market in markets
        ]
    finally:
        store.close()


def _graph(config: Config, query: dict[str, list[str]]) -> dict[str, Any]:
    mode = query.get("mode", ["market"])[0]
    max_edges = int(query.get("max_edges", ["350"])[0])
    edge_limit = max_edges * 3
    include_candidates = query.get("candidates", ["1"])[0] == "1"
    include_hard = query.get("hard", ["1"])[0] == "1"
    include_constraints = query.get("constraints", ["1"])[0] == "1"
    store = Store(config.db_path)
    store.init()
    try:
        markets = {market.id: market for market in store.list_markets(active_only=False)}
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []

        def market_node(market_id: str) -> None:
            market = markets.get(market_id)
            if not market or market_id in nodes:
                return
            nodes[market_id] = {
                "id": market_id,
                "label": market.group_item_title or market.question[:48],
                "title": market.question,
                "group": market.event_title or market.neg_risk_market_id or "market",
                "kind": "market",
            }

        def literal_node(market_id: str, outcome: str) -> str:
            node_id = f"{market_id}:{outcome}"
            market = markets.get(market_id)
            if market and node_id not in nodes:
                nodes[node_id] = {
                    "id": node_id,
                    "label": f"{outcome.upper()} · {(market.group_item_title or market.question)[:36]}",
                    "title": market.question,
                    "group": market.event_title or market.neg_risk_market_id or "literal",
                    "kind": f"literal_{outcome}",
                    "market_id": market_id,
                    "outcome": outcome,
                }
            return node_id

        def add_edge(edge: dict[str, Any]) -> None:
            if len(edges) < edge_limit:
                edges.append(edge)

        if include_candidates and mode == "market":
            for pair in store.list_candidate_pairs(limit=max_edges):
                market_node(pair.market_a_id)
                market_node(pair.market_b_id)
                add_edge(
                    {
                        "source": pair.market_a_id,
                        "target": pair.market_b_id,
                        "kind": "candidate",
                        "label": f"{pair.source} {pair.similarity:.2f}",
                        "weight": pair.similarity,
                    }
                )

        if include_hard:
            for edge in store.list_relation_edges():
                if not edge.is_hard:
                    continue
                if mode == "literal":
                    source = literal_node(edge.src_market_id, edge.src_outcome)
                    target = literal_node(edge.dst_market_id, edge.dst_outcome)
                else:
                    market_node(edge.src_market_id)
                    market_node(edge.dst_market_id)
                    source = edge.src_market_id
                    target = edge.dst_market_id
                add_edge(
                    {
                        "source": source,
                        "target": target,
                        "kind": "hard",
                        "label": edge.relation_type,
                        "evidence": edge.evidence,
                        "risks": edge.risks,
                        "confidence": edge.confidence,
                    }
                )

        if include_constraints:
            for constraint in store.list_group_constraints():
                literals = constraint.literals
                if mode == "literal":
                    for literal in literals:
                        literal_node(literal.market_id, literal.outcome)
                    for index, left in enumerate(literals):
                        for right in literals[index + 1 :]:
                            add_edge(
                                {
                                    "source": f"{left.market_id}:{left.outcome}",
                                    "target": f"{right.market_id}:{right.outcome}",
                                    "kind": "constraint",
                                    "label": constraint.type,
                                    "description": constraint.description,
                                }
                            )
                else:
                    for literal in literals:
                        market_node(literal.market_id)
                    for index, left in enumerate(literals):
                        for right in literals[index + 1 :]:
                            add_edge(
                                {
                                    "source": left.market_id,
                                    "target": right.market_id,
                                    "kind": "constraint",
                                    "label": constraint.type,
                                    "description": constraint.description,
                                }
                            )

        if mode == "literal":
            market_ids = {str(node.get("market_id")) for node in nodes.values() if node.get("market_id")}
            for market_id in sorted(market_ids):
                literal_node(market_id, "yes")
                literal_node(market_id, "no")
                add_edge({"source": f"{market_id}:yes", "target": f"{market_id}:no", "kind": "complement", "label": "exactly_one"})

        if mode == "literal" and not nodes:
            for market in store.list_markets(active_only=False, limit=25):
                literal_node(market.id, "yes")
                literal_node(market.id, "no")
                add_edge({"source": f"{market.id}:yes", "target": f"{market.id}:no", "kind": "complement", "label": "exactly_one"})

        return {
            "mode": mode,
            "nodes": list(nodes.values()),
            "edges": edges,
            "summary": {
                "nodes": len(nodes),
                "edges": len(edges),
                "hard_edges": sum(1 for edge in edges if edge["kind"] == "hard"),
                "candidate_edges": sum(1 for edge in edges if edge["kind"] == "candidate"),
                "constraint_edges": sum(1 for edge in edges if edge["kind"] == "constraint"),
            },
        }
    finally:
        store.close()


def _optional_int(value: Any) -> int | None:
    if value in {None, ""}:
        return None
    return int(value)


def _start_live_job(
    config: Config,
    limit: int,
    top_k: int,
    min_similarity: float,
    pair_limit: int | None,
    max_markets_per_component: int,
    openrouter_workers: int,
) -> str:
    job_id = uuid4().hex
    steps = [
        _step("gamma", "Gamma markets", f"Fetch {limit} active Polymarket markets"),
        _step("clob", "CLOB orderbooks", "Fetch YES/NO ask books"),
        _step("cohere", "Cohere embeddings", f"Estimated {ceil(limit / 96)} API calls"),
        _step("candidates", "Candidate pairs", "Cohere neighbors plus structural pairs"),
        _step("openrouter", "OpenRouter relations", f"One LLM call per candidate pair, {openrouter_workers} workers"),
        _step("solver", "LP solver", "Scan risk-free and robust-EV opportunities"),
    ]
    job = {
        "id": job_id,
        "status": "queued",
        "message": "Queued.",
        "created_at": time(),
        "updated_at": time(),
        "overall_progress": 0,
        "steps": steps,
        "result": None,
        "error": None,
        "cancel_requested": False,
        "call_estimate": {
            "cohere_embedding_calls": ceil(limit / 96),
            "openrouter_calls": pair_limit or f"up to about {limit * top_k} plus structural pairs",
            "openrouter_workers": openrouter_workers,
        },
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    thread = Thread(
        target=_run_live_job,
        args=(job_id, config, limit, top_k, min_similarity, pair_limit, max_markets_per_component, openrouter_workers),
        daemon=True,
    )
    thread.start()
    return job_id


def _start_graph_job(
    config: Config,
    limit: int,
    top_k: int,
    min_similarity: float,
    pair_limit: int | None,
    openrouter_workers: int,
) -> str:
    job_id = uuid4().hex
    steps = [
        _step("gamma", "Gamma markets", f"Fetch {limit} active Polymarket markets"),
        _step("cohere", "Cohere embeddings", f"Estimated {ceil(limit / 96)} API calls"),
        _step("candidates", "Candidate pairs", "Cohere neighbors plus structural pairs"),
        _step("openrouter", "OpenRouter hard implications", f"One LLM call per candidate pair, {openrouter_workers} workers"),
    ]
    job = {
        "id": job_id,
        "status": "queued",
        "message": "Queued graph build.",
        "created_at": time(),
        "updated_at": time(),
        "overall_progress": 0,
        "steps": steps,
        "result": None,
        "error": None,
        "cancel_requested": False,
        "call_estimate": {
            "cohere_embedding_calls": ceil(limit / 96),
            "openrouter_calls": pair_limit or f"up to about {limit * top_k} plus structural pairs",
            "openrouter_workers": openrouter_workers,
        },
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    Thread(
        target=_run_graph_job,
        args=(job_id, config, limit, top_k, min_similarity, pair_limit, openrouter_workers),
        daemon=True,
    ).start()
    return job_id


def _run_graph_job(
    job_id: str,
    config: Config,
    limit: int,
    top_k: int,
    min_similarity: float,
    pair_limit: int | None,
    openrouter_workers: int,
) -> None:
    try:
        if not config.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY is required before building graph.")
        if not config.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required before building graph.")

        _job_status(job_id, "running", "Resetting database for a fresh graph build.")
        reset_database(config)

        _raise_if_cancelled(job_id)
        _job_status(job_id, "running", "Fetching Polymarket markets for graph.")
        _step_update(job_id, "gamma", "running", 5)
        markets_count = ingest_markets(config, limit=limit)
        _step_update(job_id, "gamma", "done", 100, f"{markets_count} markets")

        _raise_if_cancelled(job_id)
        _job_status(job_id, "running", "Embedding graph market text with Cohere.")
        _step_update(job_id, "cohere", "running", 5)
        embeddings_count = embed_markets(config, market_limit=limit)
        _step_update(job_id, "cohere", "done", 100, f"{embeddings_count} embeddings")

        _raise_if_cancelled(job_id)
        _job_status(job_id, "running", "Building candidate graph.")
        _step_update(job_id, "candidates", "running", 5)
        candidate_count = build_candidates(config, market_limit=limit, top_k=top_k, min_similarity=min_similarity)
        _step_update(job_id, "candidates", "done", 100, f"{candidate_count} candidate pairs")

        planned_llm_calls = min(candidate_count, pair_limit) if pair_limit else candidate_count
        _job_patch(
            job_id,
            {
                "call_estimate": {
                    "cohere_embedding_calls": ceil(limit / 96),
                    "openrouter_calls": planned_llm_calls,
                    "openrouter_workers": openrouter_workers,
                }
            },
        )
        _job_status(job_id, "running", f"Classifying {planned_llm_calls} candidate pairs into hard implications.")
        _step_update(job_id, "openrouter", "running", 0, f"0 / {planned_llm_calls} LLM calls, {openrouter_workers} workers")

        def relation_progress(done: int, total: int) -> None:
            _raise_if_cancelled(job_id)
            total = total or 1
            _step_update(job_id, "openrouter", "running", round((done / total) * 100), f"{done} / {total} LLM calls, {openrouter_workers} workers")

        hard_edges, group_constraints = classify_hard_relations(
            config,
            pair_limit=pair_limit,
            progress_callback=relation_progress,
            should_cancel=lambda: _is_cancelled(job_id),
            max_workers=openrouter_workers,
        )
        _step_update(job_id, "openrouter", "done", 100, f"{planned_llm_calls} LLM calls, {hard_edges} hard edges")
        result = {
            "markets": markets_count,
            "embeddings": embeddings_count,
            "candidate_pairs": candidate_count,
            "hard_edges": hard_edges,
            "group_constraints": group_constraints,
        }
        _job_patch(job_id, {"status": "done", "message": "Graph build completed.", "result": result, "overall_progress": 100})
    except Exception as exc:
        if str(exc) == "Run cancelled.":
            _job_patch(job_id, {"status": "cancelled", "message": "Graph build cancelled.", "error": None})
        else:
            _job_patch(job_id, {"status": "error", "message": str(exc), "error": str(exc)})


def _run_live_job(
    job_id: str,
    config: Config,
    limit: int,
    top_k: int,
    min_similarity: float,
    pair_limit: int | None,
    max_markets_per_component: int,
    openrouter_workers: int,
) -> None:
    try:
        if not config.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY is required before running live.")
        if not config.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required before running live.")

        _job_status(job_id, "running", "Resetting database for a fresh run.")
        reset_database(config)

        _raise_if_cancelled(job_id)
        _job_status(job_id, "running", "Fetching Polymarket markets.")
        _step_update(job_id, "gamma", "running", 5)
        markets_count = ingest_markets(config, limit=limit)
        _step_update(job_id, "gamma", "done", 100, f"{markets_count} markets")

        _raise_if_cancelled(job_id)
        _step_update(job_id, "clob", "running", 5)
        _job_status(job_id, "running", "Fetching CLOB orderbooks.")
        orderbooks_count = fetch_orderbooks(config, market_limit=limit)
        _step_update(job_id, "clob", "done", 100, f"{orderbooks_count} orderbooks")

        _raise_if_cancelled(job_id)
        _step_update(job_id, "cohere", "running", 5)
        _job_status(job_id, "running", "Embedding markets with Cohere.")
        embeddings_count = embed_markets(config, market_limit=limit)
        _step_update(job_id, "cohere", "done", 100, f"{embeddings_count} embeddings")

        _raise_if_cancelled(job_id)
        _step_update(job_id, "candidates", "running", 5)
        _job_status(job_id, "running", "Building candidate pairs.")
        candidate_count = build_candidates(config, market_limit=limit, top_k=top_k, min_similarity=min_similarity)
        _step_update(job_id, "candidates", "done", 100, f"{candidate_count} candidate pairs")
        planned_llm_calls = min(candidate_count, pair_limit) if pair_limit else candidate_count
        _job_patch(
            job_id,
            {
                "call_estimate": {
                    "cohere_embedding_calls": ceil(limit / 96),
                    "openrouter_calls": planned_llm_calls,
                    "openrouter_workers": openrouter_workers,
                }
            },
        )
        _step_update(job_id, "openrouter", "pending", 0, f"{planned_llm_calls} planned LLM calls, {openrouter_workers} workers")

        _step_update(job_id, "openrouter", "running", 0, f"0 / {planned_llm_calls} LLM calls, {openrouter_workers} workers")
        _job_status(job_id, "running", f"Classifying {planned_llm_calls} candidate pairs with OpenRouter using {openrouter_workers} workers.")

        def relation_progress(done: int, total: int) -> None:
            _raise_if_cancelled(job_id)
            total = total or 1
            _step_update(
                job_id,
                "openrouter",
                "running",
                round((done / total) * 100),
                f"{done} / {total} LLM calls, {openrouter_workers} workers",
            )

        hard_edges, group_constraints = classify_hard_relations(
            config,
            pair_limit=pair_limit,
            progress_callback=relation_progress,
            should_cancel=lambda: _is_cancelled(job_id),
            max_workers=openrouter_workers,
        )
        _step_update(job_id, "openrouter", "done", 100, f"{planned_llm_calls} LLM calls, {hard_edges} hard edges")

        _raise_if_cancelled(job_id)
        _step_update(job_id, "solver", "running", 25)
        _job_status(job_id, "running", "Solving opportunities.")
        opportunities = scan_opportunities(config, max_markets_per_component=max_markets_per_component)
        _step_update(job_id, "solver", "done", 100, f"{len(opportunities)} opportunities")
        result = {
            "markets": markets_count,
            "orderbooks": orderbooks_count,
            "embeddings": embeddings_count,
            "candidate_pairs": candidate_count,
            "hard_edges": hard_edges,
            "group_constraints": group_constraints,
            "opportunities": opportunities,
        }
        _job_patch(job_id, {"status": "done", "message": "Live run completed.", "result": result, "overall_progress": 100})
    except Exception as exc:
        if str(exc) == "Run cancelled.":
            _job_patch(job_id, {"status": "cancelled", "message": "Run cancelled.", "error": None})
        else:
            _job_patch(job_id, {"status": "error", "message": str(exc), "error": str(exc)})


def _step(key: str, label: str, detail: str) -> dict[str, Any]:
    return {"key": key, "label": label, "detail": detail, "status": "pending", "progress": 0}


def _get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {"id": job_id, "status": "missing", "message": "Job not found.", "steps": []}
        return json.loads(json.dumps(job))


def _cancel_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {"id": job_id, "status": "missing", "message": "Job not found.", "steps": []}
        if job.get("status") in {"done", "error", "cancelled"}:
            return json.loads(json.dumps(job))
        job["cancel_requested"] = True
        job["message"] = "Cancel requested. Waiting for the current API call to return."
        job["updated_at"] = time()
        return json.loads(json.dumps(job))


def _is_cancelled(job_id: str) -> bool:
    with JOBS_LOCK:
        return bool(JOBS.get(job_id, {}).get("cancel_requested"))


def _raise_if_cancelled(job_id: str) -> None:
    if _is_cancelled(job_id):
        raise RuntimeError("Run cancelled.")


def _job_status(job_id: str, status: str, message: str) -> None:
    _job_patch(job_id, {"status": status, "message": message})


def _job_patch(job_id: str, patch: dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(patch)
        job["updated_at"] = time()
        job["overall_progress"] = _overall_progress(job["steps"]) if job.get("steps") else job.get("overall_progress", 0)


def _step_update(job_id: str, key: str, status: str, progress: int, detail: str | None = None) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        for step in job["steps"]:
            if step["key"] == key:
                step["status"] = status
                step["progress"] = max(0, min(100, progress))
                if detail is not None:
                    step["detail"] = detail
                break
        job["overall_progress"] = _overall_progress(job["steps"])
        job["updated_at"] = time()


def _overall_progress(steps: list[dict[str, Any]]) -> int:
    if not steps:
        return 0
    return round(sum(step.get("progress", 0) for step in steps) / len(steps))


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Polymarket Literal Arb</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --line: #d8dde5;
      --text: #17202c;
      --muted: #657184;
      --accent: #116d6e;
      --accent-strong: #0b5556;
      --good: #116c43;
      --warn: #9a5b00;
      --bad: #a53333;
      --soft: #eef5f5;
      --shadow: 0 10px 28px rgba(20, 31, 43, .08);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header { background: #102026; color: white; border-bottom: 1px solid #071014; }
    .topbar { max-width: 1360px; margin: 0 auto; padding: 18px 24px; display: flex; justify-content: space-between; gap: 18px; align-items: center; }
    h1 { margin: 0; font-size: 22px; line-height: 1.15; font-weight: 720; }
    .subtitle { color: #b8c4cc; margin-top: 4px; font-size: 13px; }
    .status-pill { display: inline-flex; align-items: center; gap: 8px; border: 1px solid rgba(255,255,255,.2); border-radius: 999px; padding: 8px 12px; font-size: 13px; white-space: nowrap; }
    main { max-width: 1360px; margin: 0 auto; padding: 22px 24px 36px; }
    .layout { display: grid; grid-template-columns: 360px minmax(0, 1fr); gap: 18px; align-items: start; }
    aside, section.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow); }
    aside { padding: 16px; position: sticky; top: 16px; }
    .panel { padding: 16px; margin-bottom: 18px; }
    h2 { margin: 0 0 12px; font-size: 15px; letter-spacing: 0; }
    label { display: block; font-size: 12px; color: var(--muted); margin: 12px 0 6px; }
    input, select { width: 100%; height: 38px; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; color: var(--text); background: white; font-size: 14px; }
    input:focus, select:focus { outline: 2px solid rgba(17, 109, 110, .18); border-color: var(--accent); }
    input[type="checkbox"] { width: 16px; height: 16px; padding: 0; accent-color: var(--accent); }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .actions { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 14px; }
    button { border: 1px solid var(--line); border-radius: 6px; height: 38px; background: white; color: var(--text); font-weight: 650; cursor: pointer; }
    button.primary { background: var(--accent); color: white; border-color: var(--accent); }
    button.primary:hover { background: var(--accent-strong); }
    button.danger { color: white; background: var(--bad); border-color: var(--bad); }
    button.danger:disabled { background: #d5dde3; border-color: #d5dde3; color: #657184; }
    button:disabled { opacity: .55; cursor: wait; }
    .stats { display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .stat { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; box-shadow: var(--shadow); min-height: 78px; }
    .stat .k { color: var(--muted); font-size: 12px; }
    .stat .v { font-size: 24px; font-weight: 760; margin-top: 5px; }
    .notice { border-left: 3px solid var(--accent); background: var(--soft); padding: 10px 12px; font-size: 13px; color: #244247; border-radius: 4px; margin-bottom: 14px; }
    .estimate { margin-top: 12px; padding: 10px; border: 1px solid var(--line); border-radius: 6px; background: #fbfcfd; font-size: 12px; color: var(--muted); line-height: 1.5; }
    .progress-wrap { margin-top: 12px; display: none; }
    .overall { height: 10px; background: #e6ebf0; border-radius: 999px; overflow: hidden; margin-bottom: 10px; }
    .overall > div { height: 100%; width: 0%; background: var(--accent); transition: width .25s ease; }
    .steps { display: grid; gap: 8px; }
    .step { border: 1px solid var(--line); border-radius: 6px; padding: 8px; background: #fbfcfd; }
    .step-head { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; font-weight: 700; }
    .step-detail { color: var(--muted); font-size: 12px; margin-top: 3px; overflow-wrap: anywhere; }
    .bar { height: 6px; background: #e6ebf0; border-radius: 999px; overflow: hidden; margin-top: 7px; }
    .bar > div { height: 100%; width: 0%; background: var(--accent); transition: width .25s ease; }
    .step.running .bar > div { background: linear-gradient(90deg, var(--accent), #5db0a8); }
    .step.done .bar > div { background: var(--good); }
    .step.error .bar > div { background: var(--bad); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th { text-align: left; color: var(--muted); font-weight: 680; border-bottom: 1px solid var(--line); padding: 10px 8px; }
    td { border-bottom: 1px solid #edf0f4; padding: 10px 8px; vertical-align: top; }
    .kind { display: inline-flex; padding: 4px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .kind.risk_free_arbitrage { background: #e9f7ef; color: var(--good); }
    .kind.robust_ev_opportunity { background: #fff5df; color: var(--warn); }
    .money { font-variant-numeric: tabular-nums; font-weight: 680; }
    .legs { color: var(--muted); line-height: 1.5; }
    .markets { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px; }
    .market { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: white; min-height: 110px; }
    .market .q { font-size: 13px; font-weight: 650; line-height: 1.35; }
    .market .meta { color: var(--muted); font-size: 12px; margin-top: 8px; line-height: 1.45; }
    .graph-head { display: flex; justify-content: space-between; gap: 14px; align-items: flex-start; margin-bottom: 12px; }
    .graph-title { min-width: 210px; }
    .graph-toolbar { display: grid; grid-template-columns: 120px 110px 170px repeat(3, max-content) 82px 82px 82px 82px; gap: 10px; align-items: end; }
    .check { display: inline-flex; gap: 6px; align-items: center; height: 38px; color: var(--muted); font-size: 12px; white-space: nowrap; }
    .graph-grid { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 12px; align-items: stretch; }
    .graph-wrap { border: 1px solid var(--line); border-radius: 8px; background: #fbfcfd; min-height: 560px; overflow: hidden; position: relative; }
    #graphSvg { display: block; width: 100%; height: 560px; touch-action: none; }
    #graphSvg .selectable { cursor: pointer; }
    #graphSvg .dimmed { opacity: .13; }
    #graphSvg .selected-edge { stroke: #0b5556; stroke-width: 4px; stroke-opacity: 1; }
    #graphSvg .selected-node circle { stroke: #101820; stroke-width: 3px; }
    .graph-empty { position: absolute; inset: 0; display: grid; place-items: center; color: var(--muted); font-size: 13px; pointer-events: none; text-align: center; padding: 24px; }
    .graph-hint { position: absolute; left: 10px; bottom: 10px; background: rgba(255,255,255,.92); border: 1px solid var(--line); border-radius: 6px; padding: 7px 9px; font-size: 12px; color: var(--muted); pointer-events: none; }
    .graph-inspector { border: 1px solid var(--line); border-radius: 8px; background: #fff; min-height: 560px; display: flex; flex-direction: column; overflow: hidden; }
    .graph-inspector h3 { margin: 0; padding: 12px 12px 8px; font-size: 14px; border-bottom: 1px solid var(--line); }
    .graph-detail { padding: 12px; border-bottom: 1px solid var(--line); min-height: 170px; font-size: 12px; color: var(--muted); line-height: 1.45; overflow-wrap: anywhere; }
    .graph-detail .strong { color: var(--text); font-weight: 720; }
    .graph-detail .pill { display: inline-flex; border-radius: 999px; padding: 3px 7px; background: var(--soft); color: #244247; font-weight: 700; margin-bottom: 8px; }
    .implication-list { overflow: auto; padding: 8px; display: grid; gap: 7px; align-content: start; flex: 1; }
    .implication-item { border: 1px solid var(--line); border-radius: 6px; padding: 8px; background: #fbfcfd; cursor: pointer; text-align: left; height: auto; font-weight: 500; }
    .implication-item:hover, .implication-item.active { border-color: var(--accent); background: #eef7f7; }
    .implication-item .route { font-size: 12px; color: var(--text); font-weight: 720; line-height: 1.35; }
    .implication-item .proof { margin-top: 5px; font-size: 11px; color: var(--muted); line-height: 1.35; }
    .legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; color: var(--muted); font-size: 12px; }
    .legend span { display: inline-flex; align-items: center; gap: 6px; }
    .swatch { width: 18px; height: 3px; border-radius: 999px; display: inline-block; background: var(--line); }
    .graph-summary { color: var(--muted); font-size: 12px; margin-top: 6px; line-height: 1.45; }
    .node-label { font-size: 10px; fill: #17202c; pointer-events: none; paint-order: stroke; stroke: white; stroke-width: 3px; stroke-linejoin: round; }
    .edge-label { font-size: 9px; fill: #657184; pointer-events: none; paint-order: stroke; stroke: white; stroke-width: 3px; }
    pre { background: #101820; color: #d9e3ea; padding: 12px; border-radius: 6px; overflow: auto; max-height: 360px; font-size: 12px; }
    .error { color: var(--bad); font-size: 13px; margin-top: 10px; }
    .ok { color: var(--good); font-size: 13px; margin-top: 10px; }
    .muted { color: var(--muted); }
    @media (max-width: 980px) {
      .layout { grid-template-columns: 1fr; }
      aside { position: static; }
      .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .graph-head { display: block; }
      .graph-toolbar { grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: 10px; }
      .graph-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 560px) {
      .topbar { display: block; }
      .status-pill { margin-top: 12px; }
      main { padding: 16px; }
      .stats { grid-template-columns: 1fr; }
      .actions { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <div>
        <h1>Polymarket Literal Arbitrage</h1>
        <div class="subtitle">Gamma markets, Cohere candidates, OpenRouter hard implications, literal graph explorer</div>
      </div>
      <div class="status-pill" id="keyStatus">Checking config</div>
    </div>
  </header>
  <main>
    <div class="layout">
      <aside>
        <h2>Run Controls</h2>
        <label for="apiKey">Cohere API Key</label>
        <input id="apiKey" type="password" autocomplete="off" placeholder="Uses .env if empty">
        <label for="openrouterKey">OpenRouter API Key</label>
        <input id="openrouterKey" type="password" autocomplete="off" placeholder="Uses .env if empty">
        <label for="openrouterModel">OpenRouter Model</label>
        <input id="openrouterModel" type="text" value="anthropic/claude-sonnet-4.6">
        <div class="grid2">
          <div>
            <label for="limit">Markets</label>
            <input id="limit" type="number" min="1" max="2000" value="500">
          </div>
          <div>
            <label for="topK">Top K</label>
            <input id="topK" type="number" min="1" max="50" value="8">
          </div>
        </div>
        <div class="grid2">
          <div>
            <label for="minSim">Min Similarity</label>
            <input id="minSim" type="number" min="-1" max="1" step="0.01" value="0.5">
          </div>
          <div>
            <label for="pairLimit">Pair Limit</label>
            <input id="pairLimit" type="number" min="1" value="500" placeholder="all">
          </div>
        </div>
        <label for="maxMarkets">Max Markets / Component</label>
        <input id="maxMarkets" type="number" min="2" max="18" value="12">
        <label for="openrouterWorkers">OpenRouter Workers</label>
        <input id="openrouterWorkers" type="number" min="1" max="32" value="8">
        <div class="actions">
          <button class="primary" id="buildGraph" data-testid="build-graph">Build Graph</button>
          <button class="danger" id="cancelRun" disabled>Cancel</button>
          <button id="runLive" data-testid="run-live">Run Full Scan</button>
          <button id="runDemo" data-testid="run-demo">Demo</button>
          <button id="rescan">Rescan DB</button>
          <button id="refresh">Refresh</button>
        </div>
        <div id="callEstimate" class="estimate">Estimated calls: Cohere n/a · OpenRouter n/a</div>
        <div id="progressWrap" class="progress-wrap">
          <div class="overall"><div id="overallBar"></div></div>
          <div id="steps" class="steps"></div>
        </div>
        <div id="message" class="muted" style="margin-top:12px;font-size:13px;">Ready.</div>
      </aside>
      <div>
        <div class="stats">
          <div class="stat"><div class="k">Markets</div><div class="v" id="marketsCount">0</div></div>
          <div class="stat"><div class="k">Orderbooks</div><div class="v" id="booksCount">0</div></div>
          <div class="stat"><div class="k">Relations</div><div class="v" id="edgesCount">0</div></div>
          <div class="stat"><div class="k">Opportunities</div><div class="v" id="oppsCount">0</div></div>
        </div>
        <section class="panel">
          <div class="notice" id="summary">No run loaded yet.</div>
          <div class="graph-head">
            <div class="graph-title">
              <h2>Graph Explorer</h2>
              <div id="graphSummary" class="graph-summary">No graph loaded yet.</div>
            </div>
            <div class="graph-toolbar">
              <div>
                <label for="graphMode">View</label>
                <select id="graphMode">
                  <option value="literal">Literals</option>
                  <option value="market">Markets</option>
                </select>
              </div>
              <div>
                <label for="graphMaxEdges">Max Edges</label>
                <input id="graphMaxEdges" type="number" min="20" max="2000" value="500">
              </div>
              <div>
                <label for="graphSearch">Search</label>
                <input id="graphSearch" type="text" placeholder="market, outcome, explanation">
              </div>
              <label class="check"><input id="showCandidates" type="checkbox"> Candidates</label>
              <label class="check"><input id="showHard" type="checkbox" checked> Hard</label>
              <label class="check"><input id="showConstraints" type="checkbox"> Constraints</label>
              <button id="loadGraph">Reload</button>
              <button id="fitGraph">Fit</button>
              <button id="zoomIn">Zoom +</button>
              <button id="zoomOut">Zoom -</button>
            </div>
          </div>
          <div class="graph-grid">
            <div class="graph-wrap">
              <svg id="graphSvg" role="img" aria-label="Polymarket graph visualization"></svg>
              <div id="graphEmpty" class="graph-empty">Build or reload the graph to inspect candidate pairs, hard implications, and constraints.</div>
              <div class="graph-hint">Wheel: zoom · drag background: pan · click node or edge: inspect</div>
            </div>
            <div class="graph-inspector">
              <h3>Implications</h3>
              <div id="graphDetail" class="graph-detail">Select an implication edge or a literal node.</div>
              <div id="implicationList" class="implication-list"></div>
            </div>
          </div>
          <div class="legend">
            <span><i class="swatch" style="background:#98a2b3"></i>Candidate pair</span>
            <span><i class="swatch" style="background:#0f8a82"></i>Hard implication</span>
            <span><i class="swatch" style="background:#c47a00"></i>Group constraint</span>
            <span><i class="swatch" style="background:#b33b3b"></i>YES/NO complement</span>
          </div>
        </section>
        <section class="panel">
          <h2>Opportunities</h2>
          <div style="overflow:auto;">
            <table>
              <thead>
                <tr><th>Kind</th><th>Profit</th><th>Cost</th><th>Return Basis</th><th>Legs</th><th></th></tr>
              </thead>
              <tbody id="oppsBody"></tbody>
            </table>
          </div>
        </section>
        <section class="panel">
          <h2>Recent Markets</h2>
          <div id="markets" class="markets"></div>
        </section>
        <section class="panel">
          <h2>Raw Selection</h2>
          <pre id="raw">{}</pre>
        </section>
      </div>
    </div>
  </main>
  <script>
    const els = {
      keyStatus: document.getElementById("keyStatus"),
      apiKey: document.getElementById("apiKey"),
      openrouterKey: document.getElementById("openrouterKey"),
      openrouterModel: document.getElementById("openrouterModel"),
      limit: document.getElementById("limit"),
      topK: document.getElementById("topK"),
      minSim: document.getElementById("minSim"),
      pairLimit: document.getElementById("pairLimit"),
      maxMarkets: document.getElementById("maxMarkets"),
      openrouterWorkers: document.getElementById("openrouterWorkers"),
      buildGraph: document.getElementById("buildGraph"),
      runLive: document.getElementById("runLive"),
      cancelRun: document.getElementById("cancelRun"),
      runDemo: document.getElementById("runDemo"),
      rescan: document.getElementById("rescan"),
      refresh: document.getElementById("refresh"),
      graphMode: document.getElementById("graphMode"),
      graphMaxEdges: document.getElementById("graphMaxEdges"),
      graphSearch: document.getElementById("graphSearch"),
      showCandidates: document.getElementById("showCandidates"),
      showHard: document.getElementById("showHard"),
      showConstraints: document.getElementById("showConstraints"),
      loadGraph: document.getElementById("loadGraph"),
      fitGraph: document.getElementById("fitGraph"),
      zoomIn: document.getElementById("zoomIn"),
      zoomOut: document.getElementById("zoomOut"),
      graphSvg: document.getElementById("graphSvg"),
      graphEmpty: document.getElementById("graphEmpty"),
      graphSummary: document.getElementById("graphSummary"),
      graphDetail: document.getElementById("graphDetail"),
      implicationList: document.getElementById("implicationList"),
      callEstimate: document.getElementById("callEstimate"),
      progressWrap: document.getElementById("progressWrap"),
      overallBar: document.getElementById("overallBar"),
      steps: document.getElementById("steps"),
      message: document.getElementById("message"),
      marketsCount: document.getElementById("marketsCount"),
      booksCount: document.getElementById("booksCount"),
      edgesCount: document.getElementById("edgesCount"),
      oppsCount: document.getElementById("oppsCount"),
      summary: document.getElementById("summary"),
      oppsBody: document.getElementById("oppsBody"),
      markets: document.getElementById("markets"),
      raw: document.getElementById("raw")
    };
    let state = { status: null, opportunities: [], markets: [], graph: null, graphUi: null, job: null, currentJobId: null, graphAnimation: null };

    function esc(value) {
      return String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[c]));
    }
    function fmt(value) {
      if (value === null || value === undefined) return "n/a";
      return Number(value).toFixed(4);
    }
    function setBusy(isBusy, label) {
      [els.buildGraph, els.runLive, els.runDemo, els.rescan, els.refresh].forEach(btn => btn.disabled = isBusy);
      els.cancelRun.disabled = !isBusy;
      els.message.className = "muted";
      els.message.textContent = label || "Ready.";
    }
    function updateCallEstimate() {
      const limit = Number(els.limit.value || 0);
      const topK = Number(els.topK.value || 0);
      const pairLimit = els.pairLimit.value ? Number(els.pairLimit.value) : null;
      const workers = Number(els.openrouterWorkers.value || 8);
      const cohereCalls = Math.ceil(limit / 96);
      const openrouter = pairLimit || `up to ~${limit * topK} + structural`;
      const currentPairs = state.status?.counts?.candidate_pairs || 0;
      const currentText = currentPairs ? ` · Current DB exact OpenRouter calls: ${pairLimit ? Math.min(pairLimit, currentPairs) : currentPairs}` : "";
      els.callEstimate.textContent = `Estimated calls: Cohere ${cohereCalls} embedding API calls · OpenRouter ${openrouter} LLM calls · ${workers} workers${currentText}`;
    }
    async function api(path, options = {}) {
      const res = await fetch(path, {
        ...options,
        headers: { "Content-Type": "application/json", ...(options.headers || {}) }
      });
      const data = await res.json();
      if (!res.ok || data.ok === false) throw new Error(data.error || "Request failed");
      return data;
    }
    async function refresh() {
      const [status, opps, markets] = await Promise.all([
        api("/api/status"),
        api("/api/opportunities"),
        api("/api/markets")
      ]);
      state.status = status;
      state.opportunities = opps.opportunities || [];
      state.markets = markets.markets || [];
      render();
    }
    function render() {
      const counts = state.status?.counts || {};
      els.marketsCount.textContent = counts.markets || 0;
      els.booksCount.textContent = counts.orderbooks || 0;
      els.edgesCount.textContent = counts.relation_edges || 0;
      els.oppsCount.textContent = counts.opportunities || 0;
      const cohere = state.status?.cohere_key_configured ? "Cohere loaded" : "Cohere missing";
      const openrouter = state.status?.openrouter_key_configured ? "OpenRouter loaded" : "OpenRouter missing";
      els.keyStatus.textContent = `${cohere} · ${openrouter}`;
      if (state.status?.openrouter_model && !els.openrouterModel.value) {
        els.openrouterModel.value = state.status.openrouter_model;
      }
      els.summary.textContent = `${counts.candidate_pairs || 0} candidate pairs, ${counts.embeddings || 0} embeddings, ${counts.group_constraints || 0} group constraints. Model: ${state.status?.openrouter_model || "n/a"}.`;
      renderOpportunities();
      renderMarkets();
      updateCallEstimate();
    }
    function renderJob(job) {
      state.job = job;
      if (!job || job.status === "missing") {
        els.progressWrap.style.display = "none";
        return;
      }
      els.progressWrap.style.display = "block";
      els.overallBar.style.width = `${job.overall_progress || 0}%`;
      if (job.call_estimate) {
        els.callEstimate.textContent = `Estimated calls: Cohere ${job.call_estimate.cohere_embedding_calls} embedding API calls · OpenRouter ${job.call_estimate.openrouter_calls} LLM calls · ${job.call_estimate.openrouter_workers || 1} workers`;
      }
      els.steps.innerHTML = (job.steps || []).map(step => `
        <div class="step ${esc(step.status)}">
          <div class="step-head"><span>${esc(step.label)}</span><span>${Number(step.progress || 0)}%</span></div>
          <div class="step-detail">${esc(step.detail || "")}</div>
          <div class="bar"><div style="width:${Number(step.progress || 0)}%"></div></div>
        </div>
      `).join("");
      els.message.className = job.status === "error" ? "error" : (job.status === "done" ? "ok" : "muted");
      els.message.textContent = job.message || "Running.";
    }
    async function pollJob(jobId) {
      while (true) {
        const data = await api(`/api/jobs/${jobId}`);
        renderJob(data.job);
        if (data.job.status === "done") {
          await refresh();
          await loadGraph().catch(() => {});
          renderJob(data.job);
          setBusy(false, data.job.message || "Live run completed.");
          els.message.className = "ok";
          return;
        }
        if (data.job.status === "error" || data.job.status === "missing" || data.job.status === "cancelled") {
          setBusy(false, data.job.message || "Job failed.");
          els.message.className = data.job.status === "cancelled" ? "muted" : "error";
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    }
    function graphParams() {
      const params = new URLSearchParams({
        mode: els.graphMode.value,
        max_edges: String(Number(els.graphMaxEdges.value || 300)),
        candidates: els.showCandidates.checked ? "1" : "0",
        hard: els.showHard.checked ? "1" : "0",
        constraints: els.showConstraints.checked ? "1" : "0"
      });
      return params.toString();
    }
    async function loadGraph() {
      const data = await api(`/api/graph?${graphParams()}`);
      state.graph = data.graph;
      renderGraph(data.graph);
    }
    function edgeColor(kind) {
      return {
        candidate: "#98a2b3",
        hard: "#0f8a82",
        constraint: "#c47a00",
        complement: "#b33b3b"
      }[kind] || "#98a2b3";
    }
    function nodeColor(kind) {
      return {
        market: "#ffffff",
        literal_yes: "#e8f6ef",
        literal_no: "#fff0f0"
      }[kind] || "#ffffff";
    }
    function renderGraph(graph) {
      if (state.graphAnimation) cancelAnimationFrame(state.graphAnimation);
      const svg = els.graphSvg;
      const width = Math.max(720, svg.clientWidth || 900);
      const height = Math.max(460, svg.clientHeight || 560);
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.innerHTML = `
        <defs>
          <marker id="arrow-hard" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#0f8a82"></path>
          </marker>
        </defs>
      `;
      const search = (els.graphSearch.value || "").trim().toLowerCase();
      const allNodes = graph.nodes || [];
      const allEdges = graph.edges || [];
      const allNodeById = new Map(allNodes.map(node => [node.id, node]));
      const searchable = edge => {
        if (!search) return true;
        const a = allNodeById.get(edge.source) || {};
        const b = allNodeById.get(edge.target) || {};
        return [
          edge.kind,
          edge.label,
          edge.evidence?.join(" "),
          edge.risks?.join(" "),
          a.label,
          a.title,
          b.label,
          b.title
        ].join(" ").toLowerCase().includes(search);
      };
      const visibleEdges = allEdges.filter(searchable);
      const visibleNodeIds = new Set(visibleEdges.flatMap(edge => [edge.source, edge.target]));
      const visibleNodes = search ? allNodes.filter(node => visibleNodeIds.has(node.id)) : allNodes;
      const nodes = visibleNodes.map((node, index) => ({
        ...node,
        x: width / 2 + Math.cos(index * 2.399) * Math.min(width, height) * 0.34 + (Math.random() - 0.5) * 36,
        y: height / 2 + Math.sin(index * 2.399) * Math.min(width, height) * 0.34 + (Math.random() - 0.5) * 36,
        vx: 0,
        vy: 0
      }));
      const nodeById = new Map(nodes.map(node => [node.id, node]));
      const edges = visibleEdges.filter(edge => nodeById.has(edge.source) && nodeById.has(edge.target));
      els.graphEmpty.style.display = nodes.length ? "none" : "grid";
      const s = graph.summary || {};
      els.graphSummary.textContent = `${nodes.length} visible nodes, ${edges.length} visible edges · DB graph ${s.nodes || 0} nodes / ${s.edges || 0} edges · hard ${s.hard_edges || 0}, candidates ${s.candidate_edges || 0}, constraints ${s.constraint_edges || 0}`;

      const backdrop = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      backdrop.setAttribute("x", "0");
      backdrop.setAttribute("y", "0");
      backdrop.setAttribute("width", width);
      backdrop.setAttribute("height", height);
      backdrop.setAttribute("fill", "transparent");
      svg.appendChild(backdrop);
      const viewport = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const edgeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const nodeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const labelLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      viewport.append(edgeLayer, nodeLayer, labelLayer);
      svg.appendChild(viewport);

      const transform = { x: 0, y: 0, k: 1 };
      function applyTransform() {
        viewport.setAttribute("transform", `translate(${transform.x},${transform.y}) scale(${transform.k})`);
      }
      function zoomAt(scale, cx = width / 2, cy = height / 2) {
        const next = Math.max(0.22, Math.min(5, transform.k * scale));
        const ratio = next / transform.k;
        transform.x = cx - (cx - transform.x) * ratio;
        transform.y = cy - (cy - transform.y) * ratio;
        transform.k = next;
        applyTransform();
      }
      svg.onwheel = event => {
        event.preventDefault();
        const rect = svg.getBoundingClientRect();
        zoomAt(event.deltaY < 0 ? 1.12 : 0.89, event.clientX - rect.left, event.clientY - rect.top);
      };
      let drag = null;
      backdrop.addEventListener("mousedown", event => {
        drag = { x: event.clientX, y: event.clientY, tx: transform.x, ty: transform.y };
      });
      window.onmousemove = event => {
        if (!drag) return;
        transform.x = drag.tx + event.clientX - drag.x;
        transform.y = drag.ty + event.clientY - drag.y;
        applyTransform();
      };
      window.onmouseup = () => { drag = null; };

      const edgeEls = edges.map((edge, index) => {
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("stroke", edgeColor(edge.kind));
        line.setAttribute("stroke-width", edge.kind === "candidate" ? "1.2" : "2.2");
        line.setAttribute("stroke-opacity", edge.kind === "candidate" ? "0.42" : "0.82");
        line.setAttribute("class", "selectable");
        if (edge.kind === "hard") line.setAttribute("marker-end", "url(#arrow-hard)");
        line.addEventListener("click", event => {
          event.stopPropagation();
          selectEdge(edge);
        });
        edgeLayer.appendChild(line);

        let label = null;
        if (edge.kind === "hard" && index < 180) {
          label = document.createElementNS("http://www.w3.org/2000/svg", "text");
          label.setAttribute("class", "edge-label");
          label.textContent = "implies";
          labelLayer.appendChild(label);
        }
        return { edge, line, label };
      });

      const nodeEls = nodes.map(node => {
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.style.cursor = "pointer";
        const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        circle.setAttribute("r", node.kind === "market" ? "9" : "8");
        circle.setAttribute("fill", nodeColor(node.kind));
        circle.setAttribute("stroke", node.kind === "literal_no" ? "#b33b3b" : (node.kind === "literal_yes" ? "#0f8a82" : "#334155"));
        circle.setAttribute("stroke-width", "1.8");
        const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
        label.setAttribute("class", "node-label");
        label.setAttribute("x", "12");
        label.setAttribute("y", "4");
        label.textContent = (node.label || node.id).slice(0, 42);
        g.append(circle, label);
        g.setAttribute("class", "selectable");
        g.addEventListener("click", event => {
          event.stopPropagation();
          selectNode(node);
        });
        nodeLayer.appendChild(g);
        return { node, g };
      });

      const nodeElsById = new Map(nodeEls.map(item => [item.node.id, item]));
      const edgeElsByKey = new Map(edgeEls.map(item => [`${item.edge.source}->${item.edge.target}:${item.edge.kind}:${item.edge.label || ""}`, item]));
      const hardEdges = edges.filter(edge => edge.kind === "hard");
      function shortNode(id) {
        const node = nodeById.get(id) || allNodeById.get(id);
        return node ? (node.label || node.id) : id;
      }
      function edgeKey(edge) {
        return `${edge.source}->${edge.target}:${edge.kind}:${edge.label || ""}`;
      }
      function edgeHtml(edge) {
        const evidence = (edge.evidence || []).join(" ");
        const risks = (edge.risks || []).join(", ");
        return `
          <span class="pill">${esc(edge.kind)} · ${esc(edge.label || "relation")}</span>
          <div class="strong">${esc(shortNode(edge.source))}</div>
          <div>implies</div>
          <div class="strong">${esc(shortNode(edge.target))}</div>
          ${evidence ? `<div style="margin-top:10px;"><span class="strong">Explanation:</span> ${esc(evidence)}</div>` : ""}
          ${risks ? `<div style="margin-top:8px;"><span class="strong">Risks:</span> ${esc(risks)}</div>` : ""}
        `;
      }
      function setFocus(predicate) {
        for (const item of edgeEls) {
          const active = predicate(item.edge, "edge");
          item.line.classList.toggle("dimmed", !active);
          if (item.label) item.label.classList.toggle("dimmed", !active);
        }
        for (const item of nodeEls) {
          const active = predicate(item.node, "node");
          item.g.classList.toggle("dimmed", !active);
        }
      }
      function clearSelected() {
        for (const item of edgeEls) item.line.classList.remove("selected-edge");
        for (const item of nodeEls) item.g.classList.remove("selected-node");
        document.querySelectorAll(".implication-item.active").forEach(item => item.classList.remove("active"));
      }
      function selectEdge(edge) {
        clearSelected();
        const selected = edgeElsByKey.get(edgeKey(edge));
        if (selected) selected.line.classList.add("selected-edge");
        nodeElsById.get(edge.source)?.g.classList.add("selected-node");
        nodeElsById.get(edge.target)?.g.classList.add("selected-node");
        setFocus((item, type) => type === "edge" ? item === edge : item.id === edge.source || item.id === edge.target);
        els.graphDetail.innerHTML = edgeHtml(edge);
        els.raw.textContent = JSON.stringify(edge, null, 2);
        document.querySelector(`[data-edge-key="${CSS.escape(edgeKey(edge))}"]`)?.classList.add("active");
      }
      function selectNode(node) {
        clearSelected();
        const adjacent = edges.filter(edge => edge.source === node.id || edge.target === node.id);
        const adjacentKeys = new Set(adjacent.map(edgeKey));
        nodeElsById.get(node.id)?.g.classList.add("selected-node");
        setFocus((item, type) => type === "edge" ? adjacentKeys.has(edgeKey(item)) : item.id === node.id || adjacent.some(edge => edge.source === item.id || edge.target === item.id));
        const hard = adjacent.filter(edge => edge.kind === "hard");
        els.graphDetail.innerHTML = `
          <span class="pill">${esc(node.kind || "node")}</span>
          <div class="strong">${esc(node.label || node.id)}</div>
          <div>${esc(node.title || "")}</div>
          <div style="margin-top:10px;">${hard.length} hard implications, ${adjacent.length} total adjacent edges.</div>
        `;
        els.raw.textContent = JSON.stringify({ node, adjacent_edges: adjacent }, null, 2);
        renderImplicationList(hard.length ? hard : hardEdges);
      }
      function renderImplicationList(list) {
        const rows = list.slice(0, 250);
        if (!rows.length) {
          els.implicationList.innerHTML = `<div class="muted" style="padding:8px;">No hard implications in the current graph view.</div>`;
          return;
        }
        els.implicationList.innerHTML = rows.map(edge => {
          const evidence = (edge.evidence || []).join(" ");
          return `<button class="implication-item" data-edge-key="${esc(edgeKey(edge))}">
            <div class="route">${esc(shortNode(edge.source))}<br>=> ${esc(shortNode(edge.target))}</div>
            <div class="proof">${esc(evidence || edge.label || "deterministic implication").slice(0, 160)}</div>
          </button>`;
        }).join("");
        document.querySelectorAll(".implication-item").forEach(button => {
          button.addEventListener("click", () => {
            const edge = edgeElsByKey.get(button.getAttribute("data-edge-key"))?.edge;
            if (edge) selectEdge(edge);
          });
        });
      }
      renderImplicationList(hardEdges);
      els.graphDetail.innerHTML = hardEdges.length
        ? "Select a hard implication from the list or click an edge in the graph."
        : "No hard implication edges are visible. Try enabling Hard, raising Max Edges, or rebuilding the graph.";

      function tick() {
        for (let i = 0; i < nodes.length; i += 1) {
          for (let j = i + 1; j < nodes.length; j += 1) {
            const a = nodes[i], b = nodes[j];
            let dx = a.x - b.x, dy = a.y - b.y;
            const distSq = Math.max(64, dx * dx + dy * dy);
            const force = Math.min(1300 / distSq, 2.8);
            const dist = Math.sqrt(distSq);
            dx /= dist; dy /= dist;
            a.vx += dx * force; a.vy += dy * force;
            b.vx -= dx * force; b.vy -= dy * force;
          }
        }
        for (const edge of edges) {
          const a = nodeById.get(edge.source), b = nodeById.get(edge.target);
          if (!a || !b) continue;
          const dx = b.x - a.x, dy = b.y - a.y;
          const dist = Math.max(1, Math.sqrt(dx * dx + dy * dy));
          const preferred = edge.kind === "candidate" ? 170 : (edge.kind === "constraint" ? 125 : 105);
          const force = (dist - preferred) * 0.008;
          const fx = dx / dist * force, fy = dy / dist * force;
          a.vx += fx; a.vy += fy; b.vx -= fx; b.vy -= fy;
        }
        for (const node of nodes) {
          node.vx += (width / 2 - node.x) * 0.002;
          node.vy += (height / 2 - node.y) * 0.002;
          node.vx *= 0.78;
          node.vy *= 0.78;
          node.x = Math.max(24, Math.min(width - 160, node.x + node.vx));
          node.y = Math.max(24, Math.min(height - 24, node.y + node.vy));
        }
      }
      function paint() {
        for (const item of edgeEls) {
          const a = nodeById.get(item.edge.source), b = nodeById.get(item.edge.target);
          if (!a || !b) continue;
          item.line.setAttribute("x1", a.x);
          item.line.setAttribute("y1", a.y);
          item.line.setAttribute("x2", b.x);
          item.line.setAttribute("y2", b.y);
          if (item.label) {
            item.label.setAttribute("x", (a.x + b.x) / 2);
            item.label.setAttribute("y", (a.y + b.y) / 2);
          }
        }
        for (const item of nodeEls) {
          item.g.setAttribute("transform", `translate(${item.node.x},${item.node.y})`);
        }
      }
      let ticks = 0;
      function animate() {
        for (let i = 0; i < 3 && ticks < 180; i += 1) {
          tick();
          ticks += 1;
        }
        paint();
        if (ticks < 180) state.graphAnimation = requestAnimationFrame(animate);
      }
      svg.addEventListener("click", () => {
        clearSelected();
        for (const item of edgeEls) {
          item.line.classList.remove("dimmed");
          if (item.label) item.label.classList.remove("dimmed");
        }
        for (const item of nodeEls) item.g.classList.remove("dimmed");
        renderImplicationList(hardEdges);
        els.graphDetail.innerHTML = hardEdges.length ? "Select a hard implication from the list or click an edge in the graph." : "No hard implication edges are visible.";
      });
      state.graphUi = { zoomBy: zoomAt, rerender: () => renderGraph(graph) };
      animate();
    }
    function renderOpportunities() {
      if (!state.opportunities.length) {
        els.oppsBody.innerHTML = `<tr><td colspan="6" class="muted">No opportunities yet.</td></tr>`;
        return;
      }
      els.oppsBody.innerHTML = state.opportunities.map((opp, index) => {
        const basis = opp.kind === "risk_free_arbitrage" ? `Guaranteed ${fmt(opp.guaranteed_payout_lower)}` : `Worst EV ${fmt(opp.worst_case_expected_payout_lower)}`;
        const legs = (opp.legs || []).map(leg => `${esc(leg.market_id)} ${esc(leg.outcome)} @ ${fmt(leg.avg_price)} x ${fmt(leg.size)}`).join("<br>");
        return `<tr>
          <td><span class="kind ${esc(opp.kind)}">${esc(opp.kind)}</span></td>
          <td class="money">${fmt(opp.profit_lower)}</td>
          <td class="money">${fmt(opp.total_cost)}</td>
          <td>${basis}</td>
          <td class="legs">${legs}</td>
          <td><button data-index="${index}" class="inspect">Inspect</button></td>
        </tr>`;
      }).join("");
      document.querySelectorAll(".inspect").forEach(button => {
        button.addEventListener("click", () => {
          const index = Number(button.getAttribute("data-index"));
          els.raw.textContent = JSON.stringify(state.opportunities[index], null, 2);
        });
      });
    }
    function renderMarkets() {
      if (!state.markets.length) {
        els.markets.innerHTML = `<div class="muted">No markets loaded yet.</div>`;
        return;
      }
      els.markets.innerHTML = state.markets.map(market => `
        <div class="market">
          <div class="q">${esc(market.question)}</div>
          <div class="meta">
            ${esc(market.event_title || "No event title")}<br>
            Group: ${esc(market.group_item_title || "n/a")}<br>
            Volume: ${fmt(market.volume)} · Liquidity: ${fmt(market.liquidity)}
          </div>
        </div>`).join("");
    }
    function payload() {
      return {
        cohere_api_key: els.apiKey.value.trim(),
        openrouter_api_key: els.openrouterKey.value.trim(),
        openrouter_model: els.openrouterModel.value.trim(),
        limit: Number(els.limit.value || 100),
        top_k: Number(els.topK.value || 8),
        min_similarity: Number(els.minSim.value || 0.5),
        pair_limit: els.pairLimit.value ? Number(els.pairLimit.value) : null,
        max_markets_per_component: Number(els.maxMarkets.value || 12),
        openrouter_workers: Number(els.openrouterWorkers.value || 8)
      };
    }
    els.buildGraph.addEventListener("click", async () => {
      setBusy(true, "Starting graph build.");
      try {
        const data = await api("/api/run-graph", { method: "POST", body: JSON.stringify(payload()) });
        state.currentJobId = data.job_id;
        await pollJob(data.job_id);
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
        setBusy(false, err.message);
      }
    });
    els.runLive.addEventListener("click", async () => {
      setBusy(true, "Starting live pipeline.");
      try {
        const data = await api("/api/run-live", { method: "POST", body: JSON.stringify(payload()) });
        state.currentJobId = data.job_id;
        await pollJob(data.job_id);
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
        setBusy(false, err.message);
      }
    });
    els.cancelRun.addEventListener("click", async () => {
      if (!state.currentJobId) return;
      els.cancelRun.disabled = true;
      try {
        const data = await api(`/api/jobs/${state.currentJobId}/cancel`, { method: "POST", body: "{}" });
        renderJob(data.job);
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
      }
    });
    els.runDemo.addEventListener("click", async () => {
      setBusy(true, "Loading demo.");
      try {
        const data = await api("/api/demo", { method: "POST", body: "{}" });
        state.status = data.status;
        state.opportunities = data.opportunities || [];
        await refresh();
        await loadGraph().catch(() => {});
        els.message.className = "ok";
        els.message.textContent = "Demo loaded.";
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
      } finally {
        setBusy(false, els.message.textContent);
      }
    });
    els.rescan.addEventListener("click", async () => {
      setBusy(true, "Rescanning stored DB.");
      try {
        const data = await api("/api/rescan", { method: "POST", body: JSON.stringify(payload()) });
        state.status = data.status;
        state.opportunities = data.opportunities || [];
        await refresh();
        await loadGraph().catch(() => {});
        els.message.className = "ok";
        els.message.textContent = "Rescan completed.";
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
      } finally {
        setBusy(false, els.message.textContent);
      }
    });
    els.refresh.addEventListener("click", async () => {
      setBusy(true, "Refreshing.");
      try {
        await refresh();
        await loadGraph().catch(() => {});
        els.message.className = "ok";
        els.message.textContent = "Refreshed.";
      } catch (err) {
        els.message.className = "error";
        els.message.textContent = err.message;
      } finally {
        setBusy(false, els.message.textContent);
      }
    });
    refresh().catch(err => {
      els.message.className = "error";
      els.message.textContent = err.message;
    });
    els.loadGraph.addEventListener("click", () => {
      loadGraph().catch(err => {
        els.message.className = "error";
        els.message.textContent = err.message;
      });
    });
    els.fitGraph.addEventListener("click", () => {
      if (state.graph) renderGraph(state.graph);
    });
    els.zoomIn.addEventListener("click", () => {
      state.graphUi?.zoomBy(1.2);
    });
    els.zoomOut.addEventListener("click", () => {
      state.graphUi?.zoomBy(0.83);
    });
    [els.graphMode, els.graphMaxEdges, els.showCandidates, els.showHard, els.showConstraints].forEach(input => {
      input.addEventListener("change", () => loadGraph().catch(() => {}));
    });
    els.graphSearch.addEventListener("input", () => {
      if (state.graph) renderGraph(state.graph);
    });
    [els.limit, els.topK, els.pairLimit, els.openrouterWorkers].forEach(input => input.addEventListener("input", updateCallEstimate));
    updateCallEstimate();
    loadGraph().catch(() => {});
  </script>
</body>
</html>
"""
