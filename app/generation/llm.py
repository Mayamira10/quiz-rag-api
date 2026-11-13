from functools import lru_cache

from langchain_groq import ChatGroq

from app.config import settings
from app.generation.schemas import GeneratedBatch


@lru_cache
def get_quiz_llm():
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY manquante dans .env")
    llm = ChatGroq(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
    )
    return llm.with_structured_output(GeneratedBatch, method="json_schema")