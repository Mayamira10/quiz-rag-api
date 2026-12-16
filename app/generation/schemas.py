from typing import Literal

from pydantic import BaseModel

Letter = Literal["A", "B", "C", "D"]
Difficulty = Literal["easy", "medium", "hard"]


# --- Ce que le LLM doit produire ---
class Options(BaseModel):
    A: str
    B: str
    C: str
    D: str


class GeneratedQuestion(BaseModel):
    question: str
    options: Options
    correct_answer: Letter
    explanation: str
    difficulty: Difficulty
    source_ref: str  # S1, S2... (extrait justifiant la réponse)


class GeneratedBatch(BaseModel):
    questions: list[GeneratedQuestion]


# --- Ce que l'API renvoie à l'app mobile ---
class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    course: str
    chapter: str
    source: str
    page_start: int
    page_end: int


class QuizQuestion(BaseModel):
    id: str
    question: str
    options: dict[str, str]
    correct_answer: Letter
    explanation: str
    difficulty: Difficulty
    citation: Citation


class QuizResult(BaseModel):
    status: Literal["ok", "partial", "no_answer", "insufficient_content", "error"]
    message: str | None = None
    doc_id: str | None = None
    course: str | None = None
    chapter: str | None = None
    questions: list[QuizQuestion] = []