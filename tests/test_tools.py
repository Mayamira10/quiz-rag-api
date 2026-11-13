
import asyncio

from app.retrieval import retriever
from app.retrieval.retriever import RetrievedChunk
from app.tools import functions as f
from app.tools.langchain_tools import TOOLS
from app.tools.mcp_server import mcp

NAMES = {"list_chapters", "search_course", "generate_quiz"}


def test_search_course_out_of_scope(monkeypatch):
    monkeypatch.setattr(retriever, "retrieve", lambda *a, **k: [])

    out = f.search_course("hors sujet")

    assert out["found"] is False
    assert "Je ne trouve pas" in out["message"]


def test_search_course_returns_citation(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="d::0",
        doc_id="AWS/x",
        course="AWS",
        chapter="x",
        source="x.pdf",
        page_start=1,
        page_end=2,
        text="contenu",
        rerank_score=2.0,
    )

    monkeypatch.setattr(retriever, "retrieve", lambda *a, **k: [chunk])

    out = f.search_course("alb")

    assert out["found"] is True
    assert "p.1-2" in out["passages"][0]["citation"]


def test_langchain_tools_declared():
    assert {t.name for t in TOOLS} == NAMES


def test_mcp_tools_registered():
    assert NAMES <= {t.name for t in asyncio.run(mcp.list_tools())}
