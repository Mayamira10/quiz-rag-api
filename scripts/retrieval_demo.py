import argparse

from app.config import NO_ANSWER_MESSAGE
from app.retrieval.retriever import retrieve

p = argparse.ArgumentParser()
p.add_argument("query")
p.add_argument("--course")
p.add_argument("--doc")
a = p.parse_args()

for label, flag in [("SANS reranker", False), ("AVEC reranker", True)]:
    print(f"\n=== {label} ===")
    chunks = retrieve(a.query, course=a.course, doc_id=a.doc, use_reranker=flag)
    if not chunks:
        print(NO_ANSWER_MESSAGE)
        continue
    for c in chunks:
        score = f"{c.rerank_score:.3f}" if c.rerank_score is not None else f"dist={c.vector_distance:.3f}"
        print(f"[{score}] {c.citation}\n    {c.text[:120]!r}")