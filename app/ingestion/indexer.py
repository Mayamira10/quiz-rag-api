#remplir la base vectorielle avec les chunks des documents.
from langchain_core.documents import Document

from app.retrieval.store import get_vectorstore

BATCH = 128


def build_index(chunks: list[Document], reset: bool = True):
    vs = get_vectorstore()
    if reset:
        vs.reset_collection()
    ids = [c.metadata["chunk_id"] for c in chunks]
    for i in range(0, len(chunks), BATCH):
        vs.add_documents(chunks[i : i + BATCH], ids=ids[i : i + BATCH])
    return vs