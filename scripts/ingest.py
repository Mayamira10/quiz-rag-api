#donne combien de chunk dans  chapitre puis les enregister dans chromaDB
from collections import Counter

from app.config import settings
from app.ingestion.chunker import chunk_documents
from app.ingestion.indexer import build_index
from app.ingestion.loader import load_corpus

MIN_CHARS_PER_DOC = 1500

pages = load_corpus(settings.raw_data_dir)
chunks = chunk_documents(pages)

per_doc = Counter(c.metadata["doc_id"] for c in chunks)
chars = Counter()
for c in chunks:
    chars[c.metadata["doc_id"]] += len(c.page_content)

print(f"{len(pages)} pages -> {len(chunks)} chunks\n")
for doc_id, n in per_doc.items():
    flag = "  [!] trop peu de texte (scan ?)" if chars[doc_id] < MIN_CHARS_PER_DOC else ""
    print(f"{doc_id:60s} {n:4d} chunks{flag}")

build_index(chunks)
print("\nIndex Chroma construit dans", settings.chroma_dir)