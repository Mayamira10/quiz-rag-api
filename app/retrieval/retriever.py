from pydantic import BaseModel

from app.config import settings
from app.retrieval.reranker import rerank
from app.retrieval.store import get_vectorstore


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    course: str
    chapter: str
    source: str
    page_start: int
    page_end: int
    text: str
    vector_distance: float | None = None
    rerank_score: float | None = None

    @property
    def citation(self) -> str:
        return f"{self.course}/{self.chapter} ({self.source}, p.{self.page_start}-{self.page_end})"


def _make(text: str, meta: dict, distance=None, score=None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=meta["chunk_id"],
        doc_id=meta["doc_id"],
        course=meta["course"],
        chapter=meta["chapter"],
        source=meta["source"],
        page_start=meta["page_start"],
        page_end=meta["page_end"],
        text=text,
        vector_distance=distance,
        rerank_score=score,
    )


def build_filter(course: str | None = None, doc_id: str | None = None) -> dict | None:
    conds = []
    if course:
        conds.append({"course": course})
    if doc_id:
        conds.append({"doc_id": doc_id})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def retrieve(
    query: str,
    course: str | None = None,
    doc_id: str | None = None,
    k: int | None = None,
    top_n: int | None = None,
    use_reranker: bool | None = None,
) -> list[RetrievedChunk]:
    k = k or settings.retrieval_k
    top_n = top_n or settings.rerank_top_n
    use_reranker = settings.use_reranker if use_reranker is None else use_reranker

    results = get_vectorstore().similarity_search_with_score(
        query, k=k, filter=build_filter(course, doc_id)
    )
    if not results:
        return []

    if use_reranker:
        distances = {d.metadata["chunk_id"]: s for d, s in results}
        ranked = rerank(query, [d for d, _ in results], top_n)
        if not ranked or ranked[0][1] < settings.min_rerank_score:
            return []  # hors périmètre
        return [
            _make(d.page_content, d.metadata, distances[d.metadata["chunk_id"]], score)
            for d, score in ranked
        ]

    if results[0][1] > settings.max_vector_distance:
        return []  # hors périmètre
    return [_make(d.page_content, d.metadata, s) for d, s in results[:top_n]]


def list_documents() -> list[dict]:
    """Catalogue des chapitres indexés."""
    metas = get_vectorstore(with_embeddings=False).get(include=["metadatas"])["metadatas"]
    docs: dict[str, dict] = {}
    for m in metas:
        d = docs.setdefault(
            m["doc_id"],
            {"doc_id": m["doc_id"], "course": m["course"], "chapter": m["chapter"],
             "source": m["source"], "n_chunks": 0},
        )
        d["n_chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["doc_id"])


def get_chapter_chunks(doc_id: str) -> list[RetrievedChunk]:
    """Tous les chunks d'un chapitre, dans l'ordre du cours."""
    data = get_vectorstore(with_embeddings=False).get(
        where={"doc_id": doc_id}, include=["documents", "metadatas"]
    )
    items = sorted(zip(data["documents"], data["metadatas"]), key=lambda x: x[1]["chunk_index"])
    return [_make(text, meta) for text, meta in items]