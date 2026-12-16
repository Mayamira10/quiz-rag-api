import logging
import random
import re
from collections import Counter
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import NO_ANSWER_MESSAGE, settings
from app.generation.context import format_context, select_context, total_chars
from app.generation.llm import get_quiz_llm
from app.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from app.generation.schemas import Citation, GeneratedQuestion, QuizQuestion, QuizResult
from app.retrieval.retriever import get_chapter_chunks, list_documents, retrieve

log = logging.getLogger(__name__)
LETTERS = ["A", "B", "C", "D"]
STOP_STATUSES = {"no_answer", "insufficient_content"}
BANNED = re.compile(r"(toutes|aucune) (les|des)|all of the above|none of the above", re.I)


class QuizState(TypedDict, total=False):
    prompt: str
    doc_id: str | None
    n_questions: int
    meta: dict
    refs: dict
    context_text: str
    candidates: list
    valid: list
    attempts: int
    last_error: str
    status: str
    message: str
    result: QuizResult


# ---------- noeuds ----------
def resolve_chapter(state: QuizState):
    docs = {d["doc_id"]: d for d in list_documents()}
    if state.get("doc_id"):
        if state["doc_id"] not in docs:
            return {"status": "no_answer", "message": f"Chapitre inconnu : {state['doc_id']}"}
        doc_id = state["doc_id"]
    else:
        hits = retrieve(state["prompt"])
        if not hits:
            return {"status": "no_answer", "message": NO_ANSWER_MESSAGE}
        doc_id = Counter(h.doc_id for h in hits).most_common(1)[0][0]
    return {"doc_id": doc_id, "meta": docs[doc_id], "status": "running"}


def build_context(state: QuizState):
    chunks = get_chapter_chunks(state["doc_id"])
    if total_chars(chunks) < settings.min_doc_chars:
        return {
            "status": "insufficient_content",
            "message": "Pas assez de texte exploitable dans ce document (PDF scanné ?).",
        }
    text, refs = format_context(select_context(chunks))
    return {"context_text": text, "refs": refs, "valid": [], "attempts": 0}


def generate(state: QuizState):
    missing = state["n_questions"] - len(state["valid"])
    user = build_user_prompt(
        chapter=state["meta"]["chapter"],
        course=state["meta"]["course"],
        request=state["prompt"],
        n=min(missing, 5),
        context=state["context_text"],
        existing=[q.question for q in state["valid"]],
    )
    candidates, error = [], ""
    try:
        batch = get_quiz_llm().invoke([("system", SYSTEM_PROMPT), ("human", user)])
        candidates = batch.questions if batch else []
    except Exception as e:  # JSON invalide, limite de débit, clé manquante...
        error = str(e)
        log.warning("Génération échouée : %s", error)
    return {"candidates": candidates, "attempts": state["attempts"] + 1, "last_error": error}


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _is_valid(q: GeneratedQuestion, refs: dict) -> bool:
    texts = [o.strip() for o in (q.options.A, q.options.B, q.options.C, q.options.D)]
    return (
        len(q.question.strip()) >= 10
        and all(texts)
        and len({t.lower() for t in texts}) == 4
        and not any(BANNED.search(t) for t in texts)
        and q.source_ref in refs
        and bool(q.explanation.strip())
    )


def validate(state: QuizState):
    valid = list(state["valid"])
    seen = {_norm(q.question) for q in valid}
    for q in state.get("candidates", []):
        if _is_valid(q, state["refs"]) and _norm(q.question) not in seen:
            valid.append(q)
            seen.add(_norm(q.question))
    return {"valid": valid[: state["n_questions"]], "candidates": []}


def finalize(state: QuizState):
    meta, refs = state["meta"], state["refs"]
    questions = []
    for i, q in enumerate(state["valid"], 1):
        opts = q.options.model_dump()
        correct_text = opts[q.correct_answer]
        texts = list(opts.values())
        random.shuffle(texts)
        shuffled = dict(zip(LETTERS, texts))
        new_correct = next(l for l, t in shuffled.items() if t == correct_text)
        c = refs[q.source_ref]
        questions.append(
            QuizQuestion(
                id=f"q{i}",
                question=q.question.strip(),
                options=shuffled,
                correct_answer=new_correct,
                explanation=q.explanation.strip(),
                difficulty=q.difficulty,
                citation=Citation(
                    chunk_id=c.chunk_id, doc_id=c.doc_id, course=c.course, chapter=c.chapter,
                    source=c.source, page_start=c.page_start, page_end=c.page_end,
                ),
            )
        )
    n = state["n_questions"]
    if len(questions) >= n:
        status, message = "ok", None
    elif questions:
        status, message = "partial", f"{len(questions)} questions valides sur {n} demandées."
    else:
        status, message = "error", state.get("last_error") or "Aucune question valide générée."
    return {
        "result": QuizResult(
            status=status, message=message, doc_id=meta["doc_id"],
            course=meta["course"], chapter=meta["chapter"], questions=questions,
        )
    }


def early_exit(state: QuizState):
    return {"result": QuizResult(status=state["status"], message=state.get("message"))}


# ---------- routage ----------
def _route_stop(state: QuizState):
    return "stop" if state.get("status") in STOP_STATUSES else "go"


def _route_validate(state: QuizState):
    done = len(state["valid"]) >= state["n_questions"]
    if done or state["attempts"] >= settings.max_generation_attempts:
        return "finalize"
    return "generate"


@lru_cache
def get_graph():
    g = StateGraph(QuizState)
    g.add_node("resolve_chapter", resolve_chapter)
    g.add_node("build_context", build_context)
    g.add_node("generate", generate)
    g.add_node("validate", validate)
    g.add_node("finalize", finalize)
    g.add_node("early_exit", early_exit)

    g.add_edge(START, "resolve_chapter")
    g.add_conditional_edges("resolve_chapter", _route_stop, {"go": "build_context", "stop": "early_exit"})
    g.add_conditional_edges("build_context", _route_stop, {"go": "generate", "stop": "early_exit"})
    g.add_edge("generate", "validate")
    g.add_conditional_edges("validate", _route_validate, {"generate": "generate", "finalize": "finalize"})
    g.add_edge("finalize", END)
    g.add_edge("early_exit", END)
    return g.compile()


def generate_quiz(prompt: str, doc_id: str | None = None, n_questions: int | None = None) -> QuizResult:
    out = get_graph().invoke(
        {"prompt": prompt, "doc_id": doc_id, "n_questions": n_questions or settings.questions_per_chapter}
    )
    return out["result"]