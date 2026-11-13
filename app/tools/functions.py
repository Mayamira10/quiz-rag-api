"""Logique des outils, partagée par l'agent LangChain et le serveur MCP.
Imports paresseux : le serveur MCP démarre vite, les modèles se chargent au premier appel.
Les logs vont sur stderr (stdout est réservé au protocole MCP)."""
import sys
import time


def _log(msg: str) -> None:
    print(f"[outils] {msg}", file=sys.stderr, flush=True)


def list_chapters() -> list[dict]:
    """Liste les cours et chapitres disponibles dans la base documentaire.
    À appeler pour savoir quels cours existent ou pour obtenir un doc_id."""
    t = time.time()
    _log("list_chapters : import du retriever...")
    from app.retrieval.retriever import list_documents

    docs = list_documents()
    _log(f"list_chapters : {len(docs)} chapitres en {time.time() - t:.1f} s")
    return [
        {"doc_id": d["doc_id"], "course": d["course"], "chapter": d["chapter"]}
        for d in docs
    ]


def search_course(
    query: str, course: str | None = None, doc_id: str | None = None, top_n: int = 4
) -> dict:
    """Recherche des passages de cours pertinents pour une question (RAG avec reranking).
    Renvoie found=false si la question est hors des documents indexés.

    Args:
        query: la question ou le sujet recherché (de préférence une phrase complète).
        course: nom du cours pour restreindre la recherche (optionnel).
        doc_id: identifiant d'un chapitre pour restreindre la recherche (optionnel).
        top_n: nombre de passages à renvoyer.
    """
    t = time.time()
    _log("search_course : import du retriever...")
    from app.config import NO_ANSWER_MESSAGE
    from app.retrieval.retriever import retrieve

    _log("search_course : recherche (charge embedding + reranker au 1er appel)...")
    chunks = retrieve(query, course=course, doc_id=doc_id, top_n=top_n)
    _log(f"search_course : {len(chunks)} passages en {time.time() - t:.1f} s")
    if not chunks:
        return {"found": False, "message": NO_ANSWER_MESSAGE, "passages": []}
    return {
        "found": True,
        "passages": [
            {
                "citation": c.citation,
                "text": c.text[:700],
                "score": round(c.rerank_score, 3) if c.rerank_score is not None else None,
            }
            for c in chunks
        ],
    }


def generate_quiz(prompt: str, doc_id: str | None = None, n_questions: int = 5) -> dict:
    """Génère un QCM (question, 4 propositions A-D, bonne réponse, explication, citation)
    à partir d'un chapitre de cours.

    Args:
        prompt: la demande, par exemple « quiz sur le chapitre S3 d'AWS ».
        doc_id: identifiant exact du chapitre (optionnel, sinon déduit du prompt).
        n_questions: nombre de questions, entre 1 et 20.
    """
    t = time.time()
    _log("generate_quiz : import du graphe...")
    from app.generation.graph import generate_quiz as _generate

    n_questions = max(1, min(n_questions, 20))
    result = _generate(prompt, doc_id=doc_id, n_questions=n_questions)
    _log(f"generate_quiz : {result.status} en {time.time() - t:.1f} s")
    return result.model_dump()