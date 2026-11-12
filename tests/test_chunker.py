#vérifie que le découpage du texte en morceaux conserve la bonne plage de pages (page_start à page_end) pour chaque morceau
from langchain_core.documents import Document

from app.ingestion.chunker import chunk_documents


def _page(n, text):
    return Document(
        page_content=text,
        metadata={"doc_id": "c/d", "course": "c", "chapter": "d", "source": "d.pdf", "page": n},
    )


def test_chunks_keep_page_range():
    pages = [_page(i, f"Page {i} " + "mot " * 200) for i in range(1, 6)]
    chunks = chunk_documents(pages)
    assert len(chunks) > 1
    for c in chunks:
        assert c.metadata["page_start"] <= c.metadata["page_end"]
        assert c.metadata["chunk_id"].startswith("c/d::")
    assert chunks[0].metadata["page_start"] == 1
    assert chunks[-1].metadata["page_end"] == 5