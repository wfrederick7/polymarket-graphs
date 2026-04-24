from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import Config
from .pipeline import (
    build_candidates,
    classify_hard_relations,
    embed_markets,
    fetch_orderbooks,
    import_soft_relations,
    ingest_markets,
    init_store,
    list_opportunities,
    load_demo,
    run_all,
    scan_opportunities,
)
from .webapp import serve


def main(argv: list[str] | None = None) -> None:
    try:
        _main(argv)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        raise SystemExit(1)


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="poly-arb")
    parser.add_argument("--db", help="SQLite DB path. Defaults to POLY_ARB_DB or data/poly_arb.sqlite3.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Initialize the SQLite database.")

    subparsers.add_parser("demo", help="Load synthetic data and run the scanner without API keys.")

    ingest = subparsers.add_parser("ingest-markets", help="Fetch active markets from Polymarket Gamma.")
    ingest.add_argument("--limit", type=int, default=250)
    ingest.add_argument("--offset", type=int, default=0)

    books = subparsers.add_parser("fetch-orderbooks", help="Fetch ask/bid books from CLOB /books.")
    books.add_argument("--market-limit", type=int)
    books.add_argument("--batch-size", type=int, default=100)

    embed = subparsers.add_parser("embed-markets", help="Embed markets with Cohere.")
    embed.add_argument("--market-limit", type=int)

    candidates = subparsers.add_parser("build-candidates", help="Build Cohere and structural candidate pairs.")
    candidates.add_argument("--market-limit", type=int)
    candidates.add_argument("--top-k", type=int, default=8)
    candidates.add_argument("--min-similarity", type=float, default=0.5)

    classify = subparsers.add_parser("classify-hard-relations", help="Create hard literal implication edges.")
    classify.add_argument("--pair-limit", type=int)

    research = subparsers.add_parser("research-soft-relations", help="Import research-agent soft relation JSONL.")
    research.add_argument("--input", required=True)

    scan = subparsers.add_parser("scan-opportunities", help="Scan risk-free and robust-EV opportunities.")
    scan.add_argument("--target-payout", type=float, default=1.0)
    scan.add_argument("--min-profit-buffer", type=float, default=0.0)
    scan.add_argument("--min-ev-buffer", type=float, default=0.0)
    scan.add_argument("--max-markets-per-component", type=int, default=12)
    scan.add_argument("--max-soft-path-length", type=int, default=3)

    opps = subparsers.add_parser("opportunities", help="Print stored opportunities JSON.")
    opps.add_argument("--limit", type=int)

    run = subparsers.add_parser("run-all", help="Run live ingest, orderbooks, Cohere embeddings, relations, and scan.")
    run.add_argument("--limit", type=int, default=500)
    run.add_argument("--offset", type=int, default=0)
    run.add_argument("--top-k", type=int, default=8)
    run.add_argument("--min-similarity", type=float, default=0.5)
    run.add_argument("--pair-limit", type=int)
    run.add_argument("--soft-input")
    run.add_argument("--max-markets-per-component", type=int, default=12)
    run.add_argument("--openrouter-workers", type=int, default=8)

    serve_parser = subparsers.add_parser("serve", help="Start the local web UI.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = Config.from_env()
    if args.db:
        config = Config(
            db_path=args.db,
            gamma_url=config.gamma_url,
            clob_url=config.clob_url,
            cohere_api_key=config.cohere_api_key,
            cohere_model=config.cohere_model,
            cohere_base_url=config.cohere_base_url,
            openrouter_api_key=config.openrouter_api_key,
            openrouter_model=config.openrouter_model,
            openrouter_base_url=config.openrouter_base_url,
            openrouter_site_url=config.openrouter_site_url,
            openrouter_app_name=config.openrouter_app_name,
        )

    if args.command == "init":
        store = init_store(config)
        store.close()
        print(f"initialized {config.db_path}")
    elif args.command == "demo":
        print(json.dumps(load_demo(config), indent=2, sort_keys=True))
    elif args.command == "ingest-markets":
        print(json.dumps({"markets": ingest_markets(config, args.limit, args.offset)}))
    elif args.command == "fetch-orderbooks":
        print(json.dumps({"orderbooks": fetch_orderbooks(config, args.market_limit, args.batch_size)}))
    elif args.command == "embed-markets":
        print(json.dumps({"embeddings": embed_markets(config, args.market_limit)}))
    elif args.command == "build-candidates":
        print(json.dumps({"candidate_pairs": build_candidates(config, args.market_limit, args.top_k, args.min_similarity)}))
    elif args.command == "classify-hard-relations":
        edge_count, constraint_count = classify_hard_relations(config, args.pair_limit)
        print(json.dumps({"hard_edges": edge_count, "group_constraints": constraint_count}))
    elif args.command == "research-soft-relations":
        print(json.dumps({"soft_edges": import_soft_relations(config, args.input)}))
    elif args.command == "scan-opportunities":
        opportunities = scan_opportunities(
            config,
            target_payout=args.target_payout,
            min_profit_buffer=args.min_profit_buffer,
            min_ev_buffer=args.min_ev_buffer,
            max_markets_per_component=args.max_markets_per_component,
            max_soft_path_length=args.max_soft_path_length,
        )
        print(json.dumps(opportunities, indent=2, sort_keys=True))
    elif args.command == "opportunities":
        print(json.dumps(list_opportunities(config, args.limit), indent=2, sort_keys=True))
    elif args.command == "run-all":
        print(
            json.dumps(
                run_all(
                    config,
                    limit=args.limit,
                    offset=args.offset,
                    top_k=args.top_k,
                    min_similarity=args.min_similarity,
                    pair_limit=args.pair_limit,
                    soft_input=args.soft_input,
                    max_markets_per_component=args.max_markets_per_component,
                    openrouter_workers=args.openrouter_workers,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "serve":
        serve(config, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
