from pydantic import BaseModel, Field

#classe définit les informations que l'utilisateur doit envoyer à l'API pour demander un quiz.
class QuizRequest(BaseModel):
    prompt: str = Field(
        min_length=3,
        max_length=500,
        examples=["Génère un quiz sur le chapitre S3 d'AWS"],
    )
    doc_id: str | None = Field(
        default=None,
        description="Optionnel : force le chapitre (valeur issue de GET /documents).",
        examples=["AWS/AWS-CHAP4-S3"],
    )
    n_questions: int = Field(default=10, ge=1, le=20)

#Cette classe définit les informations retournées pour chaque document disponible dans notre système.
class DocumentInfo(BaseModel):
    doc_id: str
    course: str
    chapter: str
    source: str
    n_chunks: int