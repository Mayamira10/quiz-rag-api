from app.config import settings
from app.retrieval.retriever import RetrievedChunk


def total_chars(chunks: list[RetrievedChunk]) -> int:
    return sum(len(c.text) for c in chunks)


def select_context(chunks: list[RetrievedChunk], budget: int | None = None):
    """Garde tout le chapitre s'il tient dans le budget, sinon échantillonne
    régulièrement pour couvrir le chapitre de bout en bout."""
    budget = budget or settings.max_context_chars
    total = total_chars(chunks)
    if total <= budget:
        return chunks
    n = max(1, int(budget // (total / len(chunks))))
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def format_context(chunks: list[RetrievedChunk]):
    refs: dict[str, RetrievedChunk] = {}
    parts = []
    for i, c in enumerate(chunks, 1):
        ref = f"S{i}"
        refs[ref] = c
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
        parts.append(f"[{ref}] ({pages})\n{c.text}")
    return "\n\n".join(parts), refs