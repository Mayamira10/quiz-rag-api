from app.generation import graph
from app.generation.context import select_context
from app.generation.schemas import GeneratedQuestion, Options
from app.retrieval.retriever import RetrievedChunk


def _chunk(i, n=500):
    return RetrievedChunk(chunk_id=f"d::{i}", doc_id="d", course="c", chapter="ch",
                          source="d.pdf", page_start=i, page_end=i, text="x" * n)


def _q(ref="S1", correct="B"):
    return GeneratedQuestion(
        question="Quelle est la bonne réponse ?",
        options=Options(A="un", B="deux", C="trois", D="quatre"),
        correct_answer=correct, explanation="Parce que.", difficulty="easy", source_ref=ref,
    )


def test_select_context_keeps_all_when_small():
    chunks = [_chunk(i, 100) for i in range(5)]
    assert select_context(chunks, budget=5000) == chunks


def test_select_context_samples_whole_chapter():
    chunks = [_chunk(i) for i in range(40)]
    sel = select_context(chunks, budget=5000)
    assert len(sel) == 10
    assert sel[0] is chunks[0] and sel[-1].page_start > 30


def test_validation_rules():
    refs = {"S1": _chunk(1)}
    assert graph._is_valid(_q(), refs)
    assert not graph._is_valid(_q(ref="S9"), refs)
    dup = _q()
    dup.options.B = "un"
    assert not graph._is_valid(dup, refs)


def test_finalize_keeps_correct_answer_after_shuffle():
    state = {
        "meta": {"doc_id": "d", "course": "c", "chapter": "ch"},
        "valid": [_q(correct="B")], "refs": {"S1": _chunk(1)}, "n_questions": 1,
    }
    result = graph.finalize(state)["result"]
    q = result.questions[0]
    assert result.status == "ok"
    assert q.options[q.correct_answer] == "deux"
    