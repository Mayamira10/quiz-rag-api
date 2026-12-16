import time
from collections import Counter
from typing import Literal

from pydantic import BaseModel

from app.config import settings
from app.evaluation.judge_metrics import QcmVerdicts, judge_qcm
from app.evaluation.metrics import mean
from app.evaluation.llm_utils import invoke_with_retry, structured_llm
from app.generation.graph import generate_quiz
from app.retrieval.retriever import get_chapter_chunks, list_documents

BATCH = 5
MAX_QUESTION_CHARS, MAX_OPTION_CHARS = 140, 60

SOLVER_SYSTEM = """Tu réponds à des QCM en te basant UNIQUEMENT sur l'extrait de cours fourni avec chaque question.
Si l'extrait ne permet pas de répondre avec certitude, réponds NONE.
Sinon réponds par la lettre (A, B, C ou D) de la seule bonne proposition."""


class SolverAnswer(BaseModel):
    id: str
    answer: Literal["A", "B", "C", "D", "NONE"]


class SolverBatch(BaseModel):
    answers: list[SolverAnswer]


def _passage(citation, cache: dict) -> str:
    """Le chunk exact que le générateur a cité."""
    if citation.doc_id not in cache:
        cache[citation.doc_id] = get_chapter_chunks(citation.doc_id)
    return next(c.text for c in cache[citation.doc_id] if c.chunk_id == citation.chunk_id)


def _format(batch) -> str:
    parts = []
    for q, passage in batch:
        opts = "\n".join(f"{k}) {v}" for k, v in q.options.items())
        parts.append(f"### {q.id}\nExtrait :\n{passage}\n\nQuestion : {q.question}\n{opts}")
    return "\n\n".join(parts)


def _solve(solver, items) -> dict:
    answers = {}
    for i in range(0, len(items), BATCH):
        out = invoke_with_retry(
            solver, [("system", SOLVER_SYSTEM), ("human", _format(items[i : i + BATCH]))]
        )
        answers.update({a.id: a.answer for a in out.answers})
    return answers  # une question absente de la réponse sera comptée comme NONE


def run_generation_eval(doc_ids: list[str], n_questions: int = 10) -> dict:
    solver = structured_llm(SolverBatch, model=settings.judge_model)
    docs = {d["doc_id"]: d for d in list_documents()}
    judge = structured_llm(QcmVerdicts, model=settings.judge_model)
    cache: dict = {}
    per_doc, flagged, unfaithful = [], [], []
    faith, relevancy = [], []
    n_q = agree = none = fmt_ok = 0
    letters, levels = Counter(), Counter()

    for n, doc_id in enumerate(doc_ids, 1):
        print(f"[{n}/{len(doc_ids)}] {doc_id}", flush=True)
        start = time.time()
        try:
            result = generate_quiz(
                f"quiz sur le chapitre {docs[doc_id]['chapter']}",
                doc_id=doc_id,
                n_questions=n_questions,
            )
        except Exception as e:
            per_doc.append({"doc_id": doc_id, "status": "exception", "error": str(e)[:200]})
            continue

        entry = {
            "doc_id": doc_id,
            "status": result.status,
            "n_questions": len(result.questions),
            "seconds": round(time.time() - start, 1),
        }
        if result.questions:
            passages = [_passage(q.citation, cache) for q in result.questions]
            answers = _solve(solver, list(zip(result.questions, passages)))
            verdicts = judge_qcm(judge, list(zip(result.questions, passages)))
            d_agree = 0
            for q in result.questions:
                v = verdicts.get(q.id)
                if v:
                    faith.append(v["faithfulness"])
                    relevancy.append(v["answer_relevancy"])
                    if v["unsupported"]:
                        unfaithful.append(
                            {"doc_id": doc_id, "question": q.question, "claims": v["unsupported"]}
                        )
                got = answers.get(q.id, "NONE")
                ok = got == q.correct_answer
                n_q += 1
                agree += ok
                d_agree += ok
                none += got == "NONE"
                fmt_ok += len(q.question) <= MAX_QUESTION_CHARS and all(
                    len(v) <= MAX_OPTION_CHARS for v in q.options.values()
                )
                letters[q.correct_answer] += 1
                levels[q.difficulty] += 1
                if not ok:
                    flagged.append(
                        {
                            "doc_id": doc_id,
                            "question": q.question,
                            "key": q.correct_answer,
                            "solver": got,
                            "citation": f"p.{q.citation.page_start}-{q.citation.page_end}",
                        }
                    )
            entry["solver_agreement"] = d_agree / len(result.questions)
            got_v = [verdicts[q.id] for q in result.questions if q.id in verdicts]
            entry["faithfulness"] = mean([v["faithfulness"] for v in got_v])
            entry["answer_relevancy"] = mean([v["answer_relevancy"] for v in got_v])
        per_doc.append(entry)
        time.sleep(2)

    done = [d for d in per_doc if d["status"] != "exception"]
    return {
        "judge_model": settings.judge_model,
        "n_docs": len(doc_ids),
        "n_ok": sum(d["status"] == "ok" for d in done),
        "n_questions": n_q,
        "avg_seconds": sum(d["seconds"] for d in done) / len(done) if done else 0.0,
        "solver_agreement": agree / n_q if n_q else 0.0,
        "none_rate": none / n_q if n_q else 0.0,
        "format_ok": fmt_ok / n_q if n_q else 0.0,
        "letters": dict(letters),
        "levels": dict(levels),
        "per_doc": per_doc,
        "flagged": flagged,
        "faithfulness": mean(faith),
        "answer_relevancy": mean(relevancy),
        "n_judged": len(relevancy),
        "unfaithful": unfaithful,
    }