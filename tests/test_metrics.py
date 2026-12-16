import pytest

from app.evaluation import metrics as M
from app.evaluation.dataset import BenchItem, load_items, save_items
from app.evaluation.report import render


def test_hit_and_mrr():
    ranks = [1, 3, None, 2]
    assert M.hit_at_k(ranks, 1) == 0.25
    assert M.hit_at_k(ranks, 3) == 0.75
    assert abs(M.mrr(ranks) - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-9


def test_first_rank_and_majority():
    assert M.first_rank([False, True, True]) == 2
    assert M.first_rank([False]) is None
    assert M.majority_doc(["a", "b", "a"]) == "a"
    assert M.majority_doc([]) is None


def test_gate_rows_and_best():
    rows = M.gate_rows([2.0, 3.0, 0.5], [-3.0, -2.0, -0.5], [-1.0, 0.0, 2.0])
    by_t = {r["threshold"]: r for r in rows}
    assert by_t[0.0]["answerable_kept"] == 1.0
    assert by_t[0.0]["offtopic_rejected"] == 1.0
    assert M.best_row(rows)["threshold"] == 0.0


def test_dataset_roundtrip(tmp_path):
    items = [
        BenchItem(id="q001", question="Qu'est-ce que S3 ?", doc_id="AWS/x", page_start=1, page_end=2),
        BenchItem(id="o01", question="hors sujet", in_scope=False),
    ]
    path = tmp_path / "b.jsonl"
    save_items(path, items)
    assert load_items(path) == items


def test_render_handles_missing_sections():
    assert "Rapport de benchmark" in render(None, None, {"a": 1})

FLAGS = [True, False, True, False, False]  # pertinents aux rangs 1 et 3


def test_precision_at_k():
    assert M.precision_at_k(FLAGS, 1) == 1.0
    assert M.precision_at_k(FLAGS, 5) == pytest.approx(0.4)


def test_recall_at_k():
    assert M.recall_at_k(FLAGS, 4, 1) == pytest.approx(0.25)
    assert M.recall_at_k(FLAGS, 4, 5) == pytest.approx(0.5)
    assert M.recall_at_k(FLAGS, 0, 5) is None


def test_average_precision():
    assert M.average_precision(FLAGS) == pytest.approx((1 + 2 / 3) / 2)
    assert M.average_precision([False, False]) == 0.0
    # les passages utiles classés en premier donnent un meilleur score
    assert M.average_precision([True, False]) > M.average_precision([False, True])


def test_mean_ignores_none():
    assert M.mean([1.0, None, 0.0]) == 0.5
    assert M.mean([None]) is None