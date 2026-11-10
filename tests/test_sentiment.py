from importlib import import_module

import numpy as np
import pytest

S = import_module("02_preprocessing.sentiment")


def count(text):
    return len(text.split())


def test_body_chunks_respects_budget_without_overlap():
    body = "a b c\nd e\nf g h i j k l\nm"
    chunks = S.body_chunks(body, count, budget=4)
    assert all(count(c) <= 4 for c in chunks)
    assert " ".join(" ".join(c.split()) for c in chunks).split() == body.split()


def test_label_order_maps_aliases_and_rejects_unknown():
    assert S.label_order({0: "POSITIVE", 1: "NEUTRAL", 2: "NEGATIVE"}) == ["positif", "netral", "negatif"]
    with pytest.raises(ValueError):
        S.label_order({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


def test_aggregate_token_weighted():
    p = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    assert np.allclose(S.aggregate(p, [3, 1]), [0.75, 0, 0.25])


class FakeScorer:
    device, max_len = "cpu", 512
    calls = 0

    def __init__(self, cfg):
        self.cfg = cfg

    def score_articles(self, arts):
        FakeScorer.calls += 1
        if FakeScorer.calls == 2 and FakeScorer.crash:
            raise RuntimeError("listrik mati")
        return [{"article_id": a["article_id"], "text_sha256": S.text_sha(a["title"], a["body"]),
                 "revision": self.cfg["model"]["revision"], "sentiment": len(a["title"]) / 10,
                 "p_positif": 0, "p_netral": 0, "p_negatif": 0, "n_chunks": 1} for a in arts]


def test_score_all_resumes_after_crash(tmp_path):
    arts = [{"article_id": str(i), "title": "x" * i, "body": ""} for i in range(10)]
    cache = tmp_path / "c.jsonl"
    FakeScorer.calls, FakeScorer.crash = 0, True
    with pytest.raises(RuntimeError):
        S.score_all(arts, cache, FakeScorer, per_flush=4)
    assert len(S.read_cache(cache)) == 4
    FakeScorer.calls, FakeScorer.crash = 0, False
    res = S.score_all(arts, cache, FakeScorer, per_flush=4)
    assert sorted(res) == sorted(a["article_id"] for a in arts)
    assert FakeScorer.calls == 2                              # hanya 6 artikel sisa (2 batch)
