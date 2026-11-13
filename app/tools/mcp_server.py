import argparse
import os

# modèles déjà en cache : aucun accès réseau Hugging Face
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import time  # noqa: E402
from pathlib import Path  # noqa: E402

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app.tools import functions as f  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOST, PORT = "127.0.0.1", 8765

mcp = FastMCP("quiz-rag", host=HOST, port=PORT)


@mcp.tool()
def ping() -> str:
    """Test de connexion : répond pong sans charger aucun modèle."""
    return "pong"


mcp.tool()(f.list_chapters)
mcp.tool()(f.search_course)
mcp.tool()(f.generate_quiz)


def warm_up():
    """Charge les modèles avant d'accepter des requêtes (mode HTTP)."""
    from app.retrieval.reranker import get_reranker
    from app.retrieval.retriever import list_documents
    from app.retrieval.store import get_embeddings

    t = time.time()
    print("Chargement du modele d'embedding...", flush=True)
    get_embeddings()
    print(f"  fait ({time.time() - t:.0f} s). Chargement du reranker...", flush=True)
    get_reranker()
    n = len(list_documents())
    print(f"  fait ({time.time() - t:.0f} s). {n} chapitres indexes.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true", help="transport stdio au lieu de HTTP")
    args = parser.parse_args()

    os.chdir(ROOT)  # .env et data/ se résolvent depuis la racine
    if args.stdio:
        mcp.run(transport="stdio")
    else:
        warm_up()
        print(f"Serveur MCP pret : http://{HOST}:{PORT}/mcp  (Ctrl+C pour arreter)", flush=True)
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()