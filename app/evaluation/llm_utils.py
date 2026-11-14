import time

from langchain_groq import ChatGroq

from app.config import settings


def structured_llm(schema, model: str | None = None, temperature: float = 0.0):
    llm = ChatGroq(
        model=model or settings.llm_model,
        api_key=settings.groq_api_key,
        temperature=temperature,
    )
    return llm.with_structured_output(schema, method="json_schema")


def invoke_with_retry(runnable, messages, tries: int = 4):
    """Réessaie avec attente croissante (limites de débit Groq, JSON invalide)."""
    for i in range(tries):
        try:
            return runnable.invoke(messages)
        except Exception as e:
            if i == tries - 1:
                raise
            wait = 5 * (2**i)
            print(f"  erreur ({type(e).__name__}), nouvel essai dans {wait} s", flush=True)
            time.sleep(wait)