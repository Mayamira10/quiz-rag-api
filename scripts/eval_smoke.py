"""Essai rapide des nouvelles métriques : 5 questions + 1 chapitre.
Lancer depuis la racine du projet : python -m scripts.eval_smoke"""
from pathlib import Path

from app.config import settings
from app.evaluation.dataset import eligible_doc_ids, load_items
from app.evaluation.generation_eval import run_generation_eval
from app.evaluation.report import config_snapshot, render
from app.evaluation.retrieval_eval import run_retrieval_eval

items = load_items(Path(settings.benchmark_dir) / "benchmark.jsonl")
sample = [i for i in items if i.in_scope][:5] + [i for i in items if not i.in_scope][:2]

retrieval = run_retrieval_eval(sample)
generation = run_generation_eval(eligible_doc_ids()[:1], n_questions=3)

out = Path(settings.benchmark_dir) / "report_smoke.md"
out.write_text(render(retrieval, generation, config_snapshot()), encoding="utf-8")
print(f"\nRapport : {out}")