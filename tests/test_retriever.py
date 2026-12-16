
from langchain_core.documents import Document

from app.retrieval import retriever


def _doc(i):
    return Document(
        page_content="x",
        metadata={
            "chunk_id": f"c{i}",
            "doc_id": "a/b",
            "course": "a",
            "chapter": "b",
            "source": "b.pdf",
            "page_start": 1,
            "page_end": 1,
        },
    )


class FakeStore:
    def similarity_search_with_score(self, q, k, filter=None):
        return [
            (_doc(1), 0.1),
            (_doc(2), 0.2),
        ]


def test_out_of_scope_returns_empty(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_vectorstore",
        lambda: FakeStore(),
    )

    monkeypatch.setattr(
        retriever,
        "rerank",
        lambda q, docs, n: [(docs[0], -3.0)],
    )

    result = retriever.retrieve(
        "hors sujet",
        use_reranker=True,
    )

    assert result == []


def test_in_scope_returns_chunks(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_vectorstore",
        lambda: FakeStore(),
    )

    monkeypatch.setattr(
        retriever,
        "rerank",
        lambda q, docs, n: [(docs[0], 2.0)],
    )

    result = retriever.retrieve(
        "question",
        use_reranker=True,
    )

    assert len(result) == 1
    assert result[0].rerank_score == 2.0
