from fastapi.testclient import TestClient

from app.api import routes
from app.generation.schemas import QuizResult
from app.main import app

# sans "with" : le warm-up des modèles (lifespan) n'est pas lancé
client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_documents(monkeypatch):
    docs = [{"doc_id": "AWS/x", "course": "AWS", "chapter": "x", "source": "x.pdf", "n_chunks": 3}]
    monkeypatch.setattr(routes, "list_documents", lambda: docs)
    r = client.get("/documents")
    assert r.status_code == 200 and r.json()[0]["doc_id"] == "AWS/x"


def test_generate_out_of_scope_is_200_with_status(monkeypatch):
    monkeypatch.setattr(
        routes, "generate_quiz",
        lambda *a, **k: QuizResult(status="no_answer", message="Je ne trouve pas cette information dans les documents fournis."),
    )
    r = client.post("/quiz/generate", json={"prompt": "hors sujet"})
    assert r.status_code == 200
    assert r.json()["status"] == "no_answer" and r.json()["questions"] == []


def test_generate_error_is_502(monkeypatch):
    monkeypatch.setattr(routes, "generate_quiz", lambda *a, **k: QuizResult(status="error", message="rate limit"))
    assert client.post("/quiz/generate", json={"prompt": "quiz AWS"}).status_code == 502


def test_unknown_doc_is_404(monkeypatch):
    monkeypatch.setattr(routes, "list_documents", lambda: [])
    r = client.post("/quiz/generate", json={"prompt": "quiz", "doc_id": "nope/nope"})
    assert r.status_code == 404


def test_invalid_request_is_422():
    assert client.post("/quiz/generate", json={"prompt": "a"}).status_code == 422
    assert client.post("/quiz/generate", json={"prompt": "quiz AWS", "n_questions": 0}).status_code == 422