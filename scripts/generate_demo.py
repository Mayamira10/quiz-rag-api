import argparse
import json
from pathlib import Path

from app.generation.graph import generate_quiz

p = argparse.ArgumentParser()
p.add_argument("prompt")
p.add_argument("--doc")
p.add_argument("-n", type=int, default=None)
a = p.parse_args()

result = generate_quiz(a.prompt, doc_id=a.doc, n_questions=a.n)
data = result.model_dump()
print(json.dumps(data, ensure_ascii=False, indent=2))

if result.questions:
    name = result.doc_id.replace("/", "_").replace(" ", "_")
    out = Path("data/processed") / f"quiz_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSauvegardé : {out}")