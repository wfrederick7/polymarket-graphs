from poly_arbitrage.candidates import build_candidate_pairs
from poly_arbitrage.models import Market
from poly_arbitrage.storage import Store


def test_store_round_trips_markets_and_embeddings(tmp_path):
    store = Store(str(tmp_path / "arb.sqlite3"))
    store.init()
    try:
        count = store.upsert_markets(
            [
                Market(
                    id="a",
                    question="Will event A happen?",
                    clob_token_ids={"yes": "ay", "no": "an"},
                    event_id="event-1",
                )
            ]
        )
        store.upsert_embedding("a", [1.0, 0.0])

        assert count == 1
        assert store.list_markets()[0].clob_token_ids == {"yes": "ay", "no": "an"}
        assert store.list_embeddings() == {"a": [1.0, 0.0]}
    finally:
        store.close()


def test_candidate_builder_uses_cohere_vectors_and_structural_pairs():
    markets = [
        Market(id="a", question="Will A happen?", event_id="event-1"),
        Market(id="b", question="Will B happen?", event_id="event-1"),
        Market(id="c", question="Will C happen?", event_id="event-2"),
    ]
    embeddings = {
        "a": [1.0, 0.0],
        "b": [0.99, 0.01],
        "c": [0.0, 1.0],
    }

    pairs = build_candidate_pairs(markets, embeddings, top_k=1, min_similarity=0.5)

    assert any({pair.market_a_id, pair.market_b_id} == {"a", "b"} for pair in pairs)


def test_candidate_builder_excludes_same_parent_group_siblings():
    markets = [
        Market(
            id="germany",
            question="Will Germany win the World Cup?",
            event_id="world-cup-winner",
            group_item_title="Germany",
            neg_risk_market_id="winner-group",
        ),
        Market(
            id="sweden",
            question="Will Sweden win the World Cup?",
            event_id="world-cup-winner",
            group_item_title="Sweden",
            neg_risk_market_id="winner-group",
        ),
        Market(id="other", question="Will Germany qualify?", event_id="qualify"),
    ]
    embeddings = {
        "germany": [1.0, 0.0],
        "sweden": [0.99, 0.01],
        "other": [0.97, 0.03],
    }

    pairs = build_candidate_pairs(markets, embeddings, top_k=1, min_similarity=0.5)

    assert not any({pair.market_a_id, pair.market_b_id} == {"germany", "sweden"} for pair in pairs)
    assert any({pair.market_a_id, pair.market_b_id} == {"germany", "other"} for pair in pairs)
