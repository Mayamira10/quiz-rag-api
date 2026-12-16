"""Métriques jugées par un LLM (définitions inspirées de RAGAS)."""
from typing import Literal

from pydantic import BaseModel

from app.evaluation.llm_utils import invoke_with_retry
from app.evaluation.metrics import average_precision

# ---------- context precision ----------
CONTEXT_SYSTEM = """Tu évalues un moteur de recherche de cours.
On te donne une question, sa réponse de référence et des passages (P1, P2...).
Pour CHAQUE passage, useful = true seulement s'il contient une information qui permet
d'établir la réponse de référence. Un passage sur le même thème mais sans cette
information n'est pas utile."""


class ChunkVerdict(BaseModel):
    ref: str
    useful: bool


class ContextVerdicts(BaseModel):
    verdicts: list[ChunkVerdict]


def context_precision(judge, question: str, reference: str, rankings: dict[str, list]) -> dict:
    """rankings : {"vector": [Document...], "rerank": [Document...]}.
    Chaque passage n'est jugé qu'une fois, même s'il figure dans les deux classements.
    Retourne {nom: score}, ou {} si le juge a oublié des passages."""
    unique = {d.metadata["chunk_id"]: d for docs in rankings.values() for d in docs}
    refs = {f"P{i}": cid for i, cid in enumerate(unique, 1)}
    passages = "\n\n".join(f"[{ref}]\n{unique[cid].page_content}" for ref, cid in refs.items())
    human = f"Question : {question}\nRéponse de référence : {reference}\n\n{passages}"
    out = invoke_with_retry(judge, [("system", CONTEXT_SYSTEM), ("human", human)])
    useful = {refs[v.ref]: v.useful for v in out.verdicts if v.ref in refs}
    if len(useful) < len(refs):
        return {}
    return {
        name: average_precision([useful[d.metadata["chunk_id"]] for d in docs])
        for name, docs in rankings.items()
    }


# ---------- faithfulness + answer relevancy ----------
QCM_SYSTEM = """Tu évalues des QCM générés à partir d'extraits de cours. Deux jugements séparés.

1. claims (fidélité) : découpe « bonne réponse + explication », lues avec la question,
   en affirmations élémentaires. Pour chacune, supported = true seulement si l'extrait
   la confirme. N'utilise pas tes connaissances : vrai mais absent de l'extrait = false.

2. relevancy (pertinence de la réponse, sans tenir compte de l'extrait) :
   la bonne réponse et l'explication répondent-elles à la question posée ?
   5 = réponse directe et complète
   4 = directe mais un peu imprécise
   3 = partielle
   2 = surtout à côté
   1 = ne répond pas à la question"""


class Claim(BaseModel):
    claim: str
    supported: bool


class QcmVerdict(BaseModel):
    id: str
    claims: list[Claim]
    relevancy: Literal[1, 2, 3, 4, 5]


class QcmVerdicts(BaseModel):
    verdicts: list[QcmVerdict]


def judge_qcm(judge, items, batch: int = 5) -> dict:
    """items : liste de (question QCM, passage cité).
    Retourne {id: {"faithfulness", "answer_relevancy", "unsupported"}}."""
    scores = {}
    for i in range(0, len(items), batch):
        parts = [
            f"### {q.id}\nExtrait :\n{passage}\n\nQuestion : {q.question}\n"
            f"Bonne réponse : {q.options[q.correct_answer]}\nExplication : {q.explanation}"
            for q, passage in items[i : i + batch]
        ]
        try:
            out = invoke_with_retry(
                judge, [("system", QCM_SYSTEM), ("human", "\n\n".join(parts))]
            )
        except Exception as e:  # un lot raté ne doit pas arrêter tout le benchmark
            print(f"  juge : lot ignoré ({type(e).__name__})", flush=True)
            continue
        for v in out.verdicts:
            n = len(v.claims)
            scores[v.id] = {
                "faithfulness": sum(c.supported for c in v.claims) / n if n else None,
                "answer_relevancy": (v.relevancy - 1) / 4,  # ramené entre 0 et 1
                "unsupported": [c.claim for c in v.claims if not c.supported],
            }
    return scores