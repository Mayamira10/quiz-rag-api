import os
import time

os.environ["MIN_RERANK_SCORE"] = "-100"  # désactive le seuil : on veut voir les scores

t0 = time.time()


def lap(msg):
    print(f"{time.time() - t0:6.1f} s  {msg}", flush=True)


import chromadb  # noqa: E402

from app.config import settings  # noqa: E402

col = chromadb.PersistentClient(path=settings.chroma_dir).get_collection("courses")
lap(f"Chroma direct (sans torch) : {col.count()} chunks")

from app.tools.functions import list_chapters  # noqa: E402

n = len(list_chapters())
lap(f"list_chapters : {n} chapitres")

from app.retrieval.retriever import retrieve  # noqa: E402

lap("import retriever OK")

QUERIES = [
    ("ALB vs NLB", "AWS"),
    ("Quelle est la différence entre un Application Load Balancer et un Network Load Balancer ?", "AWS"),
    ("manager vs entrepreneur", None),
]
for q, course in QUERIES:
    chunks = retrieve(q, course=course, top_n=3, use_reranker=True)
    lap(f"requête : {q[:50]!r}")
    for c in chunks[:2]:
        print(f"           score={c.rerank_score:.2f}  {c.citation}", flush=True)