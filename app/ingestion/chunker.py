from bisect import bisect_right
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

PAGE_SEP = "\n\n"


def chunk_documents(pages: list[Document]) -> list[Document]:
    by_doc: dict[str, list[Document]] = defaultdict(list)
    for p in pages:
        by_doc[p.metadata["doc_id"]].append(p)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for doc_id, doc_pages in by_doc.items():
        doc_pages.sort(key=lambda d: d.metadata["page"])

        text, starts = "", []
        for p in doc_pages:
            starts.append(len(text))
            text += p.page_content + PAGE_SEP

        base = {k: v for k, v in doc_pages[0].metadata.items() if k != "page"}

        for i, c in enumerate(splitter.create_documents([text], metadatas=[base])):
            start = max(c.metadata["start_index"], 0)
            end = start + len(c.page_content) - 1
            c.metadata.update(
                chunk_index=i,
                chunk_id=f"{doc_id}::{i}",
                page_start=doc_pages[bisect_right(starts, start) - 1].metadata["page"],
                page_end=doc_pages[bisect_right(starts, end) - 1].metadata["page"],
            )
            chunks.append(c)
    return chunks