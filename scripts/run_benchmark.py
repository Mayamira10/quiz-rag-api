import argparse
import json
from pathlib import Path

from app.config import settings

BENCH = Path(settings.benchmark_dir)
RESULTS = BENCH / "results"
REPORT = Path("docs/benchmark_report.md")


def _save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_report():
    from app.evaluation.report import config_snapshot, render

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(_load("retrieval"), _load("generation"), config_snapshot()), encoding="utf-8")
    print(f"Rapport ecrit : {REPORT}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("retrieval")
    rp.add_argument("--no-judge", action="store_true", help="sans context precision (aucun appel LLM)")
    g = sub.add_parser("generation")
    g.add_argument("--limit", type=int, default=None, help="nombre de chapitres testes")
    g.add_argument("-n", type=int, default=10, help="questions par chapitre")
    sub.add_parser("report")
    args = p.parse_args()

    if args.cmd == "retrieval":
        from app.evaluation.dataset import load_items
        from app.evaluation.retrieval_eval import run_retrieval_eval

        items = load_items(BENCH / "benchmark.jsonl")
        print(f"{len(items)} questions chargees", flush=True)
        _save("retrieval", run_retrieval_eval(items, judge=not args.no_judge))
        _write_report()
    elif args.cmd == "generation":
        from app.evaluation.dataset import eligible_doc_ids
        from app.evaluation.generation_eval import run_generation_eval

        ids = eligible_doc_ids()
        if args.limit:
            ids = ids[:: max(1, len(ids) // args.limit)][: args.limit]
        _save("generation", run_generation_eval(ids, args.n))
        _write_report()
    else:
        _write_report()


if __name__ == "__main__":
    main()