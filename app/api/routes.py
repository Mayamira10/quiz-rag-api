from fastapi import APIRouter, HTTPException

from app.api.schemas import DocumentInfo, QuizRequest
from app.generation.graph import generate_quiz
from app.generation.schemas import QuizResult
from app.retrieval.retriever import list_documents

router = APIRouter()


@router.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
def documents():
    """Chapitres indexés."""
    return list_documents()


@router.post("/quiz/generate", response_model=QuizResult, tags=["quiz"])
def quiz_generate(req: QuizRequest):
    """Génère un QCM (question, 4 propositions, bonne réponse, citation) à partir du corpus."""
    if req.doc_id and req.doc_id not in {d["doc_id"] for d in list_documents()}:
        raise HTTPException(status_code=404, detail=f"Chapitre inconnu : {req.doc_id}")

    result = generate_quiz(req.prompt, doc_id=req.doc_id, n_questions=req.n_questions)
    if result.status == "error":
        raise HTTPException(status_code=502, detail=result.message)
    return result