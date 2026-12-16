#donne pdf , nre caractre, nbre page
from collections import defaultdict

from app.config import settings
from app.ingestion.loader import load_corpus

docs = load_corpus(settings.raw_data_dir)

stats = defaultdict(lambda: {"pages": 0, "chars": 0})
for d in docs:
    s = stats[d.metadata["doc_id"]]
    s["pages"] += 1
    s["chars"] += len(d.page_content)

print(f"{len(stats)} documents, {len(docs)} pages exploitables\n")
for doc_id, s in stats.items():
    print(f"{doc_id:50s} {s['pages']:4d} pages  {s['chars']:7d} caractères")