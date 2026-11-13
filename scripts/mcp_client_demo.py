import argparse
import asyncio
import sys
import time
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

URL = "http://127.0.0.1:8765/mcp"
TIMEOUT = timedelta(seconds=300)


def open_transport(use_stdio: bool):
    if use_stdio:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "app.tools.mcp_server", "--stdio"]
        )
        return stdio_client(params)
    return streamablehttp_client(
        URL, timeout=timedelta(seconds=120), sse_read_timeout=timedelta(seconds=300)
    )


def show(result, limit=500):
    for c in result.content:
        print("   ", getattr(c, "text", str(c))[:limit].replace("\n", " "), flush=True)


async def call(session, name, args, limit=500):
    print(f"\n[{name}] appel en cours...", flush=True)
    start = time.time()
    try:
        result = await session.call_tool(name, args, read_timeout_seconds=TIMEOUT)
    except Exception as e:
        print(f"    ERREUR apres {time.time() - start:.1f} s : {type(e).__name__}: {e}", flush=True)
        return
    print(f"    (duree : {time.time() - start:.1f} s)", flush=True)
    show(result, limit)


async def main(use_stdio: bool):
    async with open_transport(use_stdio) as streams:
        read, write = streams[0], streams[1]  # HTTP renvoie un 3e élément, ignoré
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Outils exposes par le serveur MCP :", flush=True)
            for t in tools.tools:
                print(f" - {t.name} : {(t.description or '').splitlines()[0]}", flush=True)

            await call(session, "ping", {})
            await call(session, "list_chapters", {}, 300)
            await call(
                session,
                "search_course",
                {
                    "query": "Quelle est la difference entre un Application Load Balancer et un Network Load Balancer ?",
                    "course": "AWS",
                },
            )
            await call(
                session,
                "search_course",
                {"query": "Quelle est la difference entre un manager et un entrepreneur ?"},
            )
            await call(
                session,
                "generate_quiz",
                {"prompt": "quiz sur le chapitre S3", "doc_id": "AWS/AWS-CHAP4-S3", "n_questions": 3},
                700,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stdio", action="store_true", help="lance le serveur en stdio au lieu de se connecter en HTTP")
    asyncio.run(main(p.parse_args().stdio))