import json

from poly_arbitrage.models import Market
from poly_arbitrage.relations import HardRelationClassifier


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "edges": [
                                        {
                                            "src_market_id": "a",
                                            "src_outcome": "yes",
                                            "dst_market_id": "b",
                                            "dst_outcome": "yes",
                                            "relation_type": "temporal",
                                            "confidence": 0.95,
                                            "evidence": ["A earlier deadline implies B later deadline."],
                                            "risks": [],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")


def test_openrouter_classifier_parses_literal_edges(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout, context):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("poly_arbitrage.relations.urllib.request.urlopen", fake_urlopen)

    edges = HardRelationClassifier(
        openrouter_api_key="key",
        openrouter_model="test/model",
        openrouter_base_url="https://openrouter.test/api/v1",
    ).classify(
        Market(id="a", question="Will X happen before February 16?", end_date="2026-02-16"),
        Market(id="b", question="Will X happen before February 28?", end_date="2026-02-28"),
        siblings=[],
    )

    assert captured["url"] == "https://openrouter.test/api/v1/chat/completions"
    assert captured["body"]["model"] == "test/model"
    assert len(edges) == 1
    assert edges[0].src_market_id == "a"
    assert edges[0].src_outcome == "yes"
    assert edges[0].dst_market_id == "b"
    assert edges[0].dst_outcome == "yes"
    assert edges[0].is_hard


def test_openrouter_classifier_skips_same_parent_group(monkeypatch):
    def fake_urlopen(_request, _timeout, _context):
        raise AssertionError("same-parent siblings must not be sent to OpenRouter")

    monkeypatch.setattr("poly_arbitrage.relations.urllib.request.urlopen", fake_urlopen)

    edges = HardRelationClassifier(openrouter_api_key="key").classify(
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
        siblings=[],
    )

    assert edges == []


def test_openrouter_classifier_only_applies_structural_output_guards(monkeypatch):
    class ContradictoryResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "edges": [
                                            {
                                                "src_market_id": "a",
                                                "src_outcome": "yes",
                                                "dst_market_id": "a",
                                                "dst_outcome": "no",
                                                "relation_type": "deterministic_implication",
                                                "confidence": 1.0,
                                                "evidence": ["There is no deterministic implication."],
                                                "risks": ["Does not imply."],
                                            },
                                            {
                                                "src_market_id": "b",
                                                "src_outcome": "yes",
                                                "dst_market_id": "a",
                                                "dst_outcome": "no",
                                                "relation_type": "deterministic_implication",
                                                "confidence": 1.0,
                                                "evidence": ["B YES does not imply A NO without an extra fact."],
                                                "risks": [],
                                            },
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(_request, timeout, context):
        return ContradictoryResponse()

    monkeypatch.setattr("poly_arbitrage.relations.urllib.request.urlopen", fake_urlopen)

    edges = HardRelationClassifier(openrouter_api_key="key").classify(
        Market(id="a", question="Will Jesus return before GTA VI releases?", end_date="2026-07-31"),
        Market(id="b", question="Will GTA VI release before June 2026?", end_date="2026-05-31"),
        siblings=[],
    )

    assert len(edges) == 1
    assert edges[0].src_market_id == "b"
    assert edges[0].dst_market_id == "a"
