from pathlib import Path

from pydantic import BaseModel

from app.config import settings


class BenchItem(BaseModel):
    id: str
    question: str
    in_scope: bool = True
    doc_id: str | None = None
    chunk_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    reference_answer: str | None = None


def load_items(path) -> list[BenchItem]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [BenchItem.model_validate_json(line) for line in lines if line.strip()]


def save_items(path, items: list[BenchItem]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(i.model_dump_json() for i in items) + "\n", encoding="utf-8")


def eligible_doc_ids() -> list[str]:
    """Chapitres avec assez de texte (exclut les PDF scannés comme GAN)."""
    from app.retrieval.retriever import get_chapter_chunks, list_documents

    ids = []
    for d in list_documents():
        total = sum(len(c.text) for c in get_chapter_chunks(d["doc_id"]))
        if total >= settings.min_doc_chars:
            ids.append(d["doc_id"])
    return ids