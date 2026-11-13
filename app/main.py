import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings
from app.retrieval.reranker import get_reranker
from app.retrieval.retriever import list_documents
from app.retrieval.store import get_embeddings

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # charge les modèles une seule fois, au démarrage
    get_embeddings()
    if settings.use_reranker:
        get_reranker()
    n = len(list_documents())
    if n == 0:
        log.warning("Index vide : lance `python -m scripts.ingest`")
    else:
        log.info("%d chapitres indexés", n)
    yield


app = FastAPI(
    title="Quiz RAG API",
    version="0.2.0",
    description="Génère des QCM à partir de cours (RAG : Chroma + reranking + LangGraph + Groq).",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}