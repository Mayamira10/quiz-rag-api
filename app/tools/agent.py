import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from app.config import settings
from app.tools.langchain_tools import TOOLS

MAX_STEPS = 5

AGENT_SYSTEM = """Tu es l'assistant d'une base de cours (PDF). Tu disposes d'outils.

- Question sur le contenu d'un cours : appelle d'abord search_course, puis réponds
  UNIQUEMENT à partir des passages retournés et cite la source (fichier et pages).
- Si search_course renvoie found=false, réponds exactement :
  « Je ne trouve pas cette information dans les documents fournis. »
- Demande de quiz ou de QCM : appelle generate_quiz (5 questions maximum sauf demande
  explicite), puis résume : nombre de questions, chapitre, et la première question
  avec ses 4 propositions. Ne recopie pas tout le JSON.
- Pour savoir quels cours existent : list_chapters.
- Réponds dans la langue de l'utilisateur.
"""


def run_agent(question: str) -> dict:
    llm = ChatGroq(
        model=settings.llm_model, api_key=settings.groq_api_key, temperature=0
    ).bind_tools(TOOLS)
    by_name = {t.name: t for t in TOOLS}

    messages = [SystemMessage(AGENT_SYSTEM), HumanMessage(question)]
    trace = []
    for _ in range(MAX_STEPS):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return {"answer": ai.content, "tool_calls": trace}
        for call in ai.tool_calls:
            trace.append({"name": call["name"], "args": call["args"]})
            try:
                out = by_name[call["name"]].invoke(call["args"])
            except Exception as e:  # l'erreur est renvoyée au LLM, qui peut s'adapter
                out = {"error": str(e)}
            messages.append(
                ToolMessage(
                    content=json.dumps(out, ensure_ascii=False, default=str),
                    tool_call_id=call["id"],
                )
            )
    return {"answer": "Trop d'étapes d'outils, je m'arrête.", "tool_calls": trace}