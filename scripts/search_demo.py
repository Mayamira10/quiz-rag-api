import os
import sys

from app.retrieval.store import get_vectorstore

query = " ".join(sys.argv[1:]) or "Qu'est-ce qu'une instance EC2 ?"
vs = get_vectorstore()

for doc, score in vs.similarity_search_with_score(query, k=4):
    m = doc.metadata
    print(f"[dist={score:.3f}] {m['course']} / {m['chapter']} p.{m['page_start']}-{m['page_end']}")
    print(doc.page_content[:200].replace("\n", " "), "\n")

# Quitte sans passer par le nettoyage de multiprocess (évite l'erreur RLock)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)