import sys

from app.tools.agent import run_agent

DEFAULT = [
    "Quels cours sont disponibles ?",
    "Quelle est la différence entre un Application Load Balancer et un Network Load Balancer ?",
    "Génère 3 questions sur le chapitre S3 d'AWS",
    "Quelle est la différence entre manager et entrepreneur ?",
]

for q in sys.argv[1:] or DEFAULT:
    out = run_agent(q)
    print(f"\nQUESTION : {q}")
    for c in out["tool_calls"]:
        print(f"  outil -> {c['name']}({c['args']})")
    print(f"REPONSE  : {out['answer']}")