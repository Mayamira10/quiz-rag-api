from pathlib import Path

from pydantic import BaseModel

from app.config import settings
from app.evaluation.dataset import BenchItem, eligible_doc_ids, save_items
from app.evaluation.llm_utils import invoke_with_retry, structured_llm
from app.retrieval.retriever import get_chapter_chunks, list_documents

MIN_CHUNK_CHARS = 400

OUT_OF_SCOPE = [
    "Quelle est la différence entre un manager et un entrepreneur ?",
    "Comment préparer une pâte à crêpes ?",
    "Qui a gagné la Coupe du monde de football en 2018 ?",
    "Quelles sont les causes de la Révolution française ?",
    "Comment fonctionne la photosynthèse chez les plantes ?",
    "Quel est le capital minimum pour créer une SARL en Tunisie ?",
    "Quels sont les symptômes de la grippe ?",
    "Comment négocier son salaire lors d'un entretien d'embauche ?",
    "Peux-tu expliquer la théorie de la relativité restreinte ?",
    "Quelle est la capitale de l'Australie ?",
    "Comment apprendre à jouer de la guitare ?",
    "Quelles sont les étapes d'un plan marketing ?",
    "Comment une loi est-elle ratifiée par un parlement ?",
    "Quel est le meilleur moyen de cultiver des tomates ?",
    "Comment fonctionne un moteur à combustion interne ?",
    "Quelle est la différence entre un CDI et un CDD ?",
]

SYSTEM = """Tu prépares un jeu de test pour un moteur de recherche de cours.
Pour CHAQUE extrait fourni, écris UNE question qui :
- trouve sa réponse dans cet extrait ;
- se comprend seule : n'écris jamais « selon le texte », « dans l'extrait », « dans ce cours »
  et ne cite pas les identifiants S1, S2... ;
- est précise : elle contient le sujet concret (service, concept, méthode, formule), pas une formulation générique ;
- est rédigée dans la langue de l'extrait.
Donne aussi la réponse de référence en une phrase. chunk_ref = identifiant de l'extrait (S1, S2...)."""


class GenQ(BaseModel):
    chunk_ref: str
    question: str
    reference_answer: str


class GenQBatch(BaseModel):
    items: list[GenQ]


def _pick(chunks, n):
    good = [c for c in chunks if len(c.text) >= MIN_CHUNK_CHARS]
    if len(good) <= n:
        return good
    step = len(good) / n
    return [good[int(i * step)] for i in range(n)]


def build_dataset(per_doc: int = 4):
    llm = structured_llm(GenQBatch)
    docs = {d["doc_id"]: d for d in list_documents()}
    items: list[BenchItem] = []

    for doc_id in eligible_doc_ids():
        refs = {f"S{i}": c for i, c in enumerate(_pick(get_chapter_chunks(doc_id), per_doc), 1)}
        context = "\n\n".join(f"[{r}]\n{c.text}" for r, c in refs.items())
        header = f"Cours : {docs[doc_id]['course']} / chapitre : {docs[doc_id]['chapter']}"
        out = invoke_with_retry(llm, [("system", SYSTEM), ("human", f"{header}\n\nExtraits :\n\n{context}")])
        before = len(items)
        for g in out.items:
            c = refs.get(g.chunk_ref)
            if c is None or len(g.question.strip()) < 15:
                continue
            items.append(
                BenchItem(
                    id=f"q{len(items) + 1:03d}",
                    question=g.question.strip(),
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    reference_answer=g.reference_answer.strip(),
                )
            )
        print(f"{doc_id}: {len(items) - before} questions", flush=True)

    for k, q in enumerate(OUT_OF_SCOPE, 1):
        items.append(BenchItem(id=f"o{k:02d}", question=q, in_scope=False))

    path = Path(settings.benchmark_dir) / "benchmark.jsonl"
    save_items(path, items)
    print(f"\n{len(items)} questions ecrites dans {path}\n")
    for it in items:
        print(f"{it.id}  {it.question}")
        