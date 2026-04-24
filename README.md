# Polymarket Literal Arbitrage

Python detector for Polymarket literal-graph opportunities. It does not place
trades.

The system separates two result types:

- `risk_free_arbitrage`: guaranteed under hard logical constraints.
- `robust_ev_opportunity`: positive worst-case expected value under soft
  conditional-probability assumptions, but not risk-free.

## CLI

```bash
python3 -m poly_arbitrage ingest-markets --limit 250
python3 -m poly_arbitrage fetch-orderbooks
python3 -m poly_arbitrage embed-markets
python3 -m poly_arbitrage build-candidates --top-k 8 --min-similarity 0.18
python3 -m poly_arbitrage classify-hard-relations
python3 -m poly_arbitrage research-soft-relations --input soft_edges.jsonl
python3 -m poly_arbitrage scan-opportunities
```

Environment variables:

```text
POLY_ARB_DB=data/poly_arb.sqlite3
POLYMARKET_GAMMA_URL=https://gamma-api.polymarket.com
POLYMARKET_CLOB_URL=https://clob.polymarket.com
COHERE_API_KEY=...
COHERE_EMBED_MODEL=embed-v4.0
```

`embed-markets` requires Cohere. There is no local embedding fallback in this
implementation.

## Soft Edge JSONL

`research-soft-relations` can import agent-produced edges:

```json
{"src_market_id":"a","src_outcome":"yes","dst_market_id":"b","dst_outcome":"yes","probability":0.8,"probability_lower":0.75,"probability_upper":0.9,"confidence":0.7,"evidence":["..."],"risks":["..."]}
```

