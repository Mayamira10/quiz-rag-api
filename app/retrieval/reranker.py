from functools import lru_cache

from langchain_core.documents import Document

from app.config import settings


@lru_cache
def get_reranker():
    from sentence_transformers import CrossEncoder  # import lourd, fait au 1er usage

    return CrossEncoder(settings.reranker_model, max_length=512)


def rerank(query: str, docs: list[Document], top_n: int) -> list[tuple[Document, float]]:
    if not docs:
        return []
    scores = get_reranker().predict([(query, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [(d, float(s)) for d, s in ranked[:top_n]]