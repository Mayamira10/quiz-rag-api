from app.config import settings
from app.evaluation import metrics as M
from app.evaluation.dataset import BenchItem
from app.evaluation.judge_metrics import ContextVerdicts, context_precision
from app.evaluation.llm_utils import structured_llm
from app.retrieval.reranker import rerank
from app.retrieval.store import get_vectorstore

TOP_VOTE = 6  # nombre de passages utilisés pour deviner le chapitre (comme resolve_chapter)
K_VALUES = (1, 3, 5, 6)  # 6 = rerank_top_n, ce que reçoit réellement l'application


def _passage_ok(item: BenchItem, m: dict) -> bool:
    return (
        m["doc_id"] == item.doc_id
        and m["page_start"] <= item.page_end
        and m["page_end"] >= item.page_start
    )


def _summarize(records, key):
    p_ranks, d_ranks, routed = [], [], []
    precision = {k: [] for k in K_VALUES}
    recall = {k: [] for k in K_VALUES}
    for r in records:
        metas, item = r[f"metas_{key}"], r["item"]
        flags = [_passage_ok(item, m) for m in metas]
        for k in K_VALUES:
            precision[k].append(M.precision_at_k(flags, k))
            recall[k].append(M.recall_at_k(flags, r["n_relevant"], k))
        p_ranks.append(M.first_rank(flags))
        d_ranks.append(M.first_rank([m["doc_id"] == item.doc_id for m in metas]))
        routed.append(M.majority_doc([m["doc_id"] for m in metas[:TOP_VOTE]]) == item.doc_id)
    return {
        "hit@1": M.hit_at_k(p_ranks, 1),
        "hit@3": M.hit_at_k(p_ranks, 3),
        "hit@5": M.hit_at_k(p_ranks, 5),
        "mrr": M.mrr(p_ranks),
        "doc_hit@1": M.hit_at_k(d_ranks, 1),
        "chapter_resolution": sum(routed) / len(routed),
        **{f"precision@{k}": M.mean(precision[k]) for k in K_VALUES},
        **{f"recall@{k}": M.mean(recall[k]) for k in K_VALUES},
    }


def _judge_context(records) -> dict:
    judge = structured_llm(ContextVerdicts, model=settings.judge_model)
    top = settings.rerank_top_n
    scores = {"vector": [], "rerank": []}
    for n, r in enumerate(records, 1):
        item = r["item"]
        try:
            res = context_precision(
                judge,
                item.question,
                item.reference_answer,
                {"vector": r["docs_vector"][:top], "rerank": r["docs_rerank"][:top]},
            )
        except Exception as e:
            print(f"  juge : {item.id} ignorée ({type(e).__name__})", flush=True)
            continue
        for name, value in res.items():
            scores[name].append(value)
        if n % 10 == 0:
            print(f"  juge : {n}/{len(records)}", flush=True)
    return {
        "vector": M.mean(scores["vector"]),
        "rerank": M.mean(scores["rerank"]),
        "n_judged": len(scores["rerank"]),
    }


def run_retrieval_eval(items: list[BenchItem], judge: bool = True) -> dict:
    pool = settings.retrieval_k
    vs = get_vectorstore()
    all_metas = vs.get(include=["metadatas"])["metadatas"]  # pour compter les pertinents
    records = []
    for n, item in enumerate(items, 1):
        results = vs.similarity_search_with_score(item.question, k=pool)
        docs = [d for d, _ in results]
        ranked = rerank(item.question, docs, top_n=len(docs))
        records.append(
            {
                "item": item,
                "n_relevant": sum(_passage_ok(item, m) for m in all_metas) if item.in_scope else 0,
                "docs_vector": docs,
                "docs_rerank": [d for d, _ in ranked],
                "metas_vector": [d.metadata for d in docs],
                "metas_rerank": [d.metadata for d, _ in ranked],
                "top_distance": results[0][1],
                "top_rerank": ranked[0][1],
            }
        )
        if n % 10 == 0:
            print(f"  {n}/{len(items)} questions traitees", flush=True)

    inscope = [r for r in records if r["item"].in_scope]
    offscope = [r for r in records if not r["item"].in_scope]

    in_r, out_r = [r["top_rerank"] for r in inscope], [r["top_rerank"] for r in offscope]
    in_d, out_d = [r["top_distance"] for r in inscope], [r["top_distance"] for r in offscope]

    rerank_rows = M.gate_rows(in_r, out_r, [t / 2 for t in range(-16, 17)])
    vector_rows = M.gate_rows(
        in_d, out_d, [round(0.05 + 0.01 * i, 2) for i in range(36)], higher_is_relevant=False
    )

    failures = []
    for r in inscope:
        it, metas = r["item"], r["metas_rerank"]
        rank = M.first_rank([_passage_ok(it, m) for m in metas])
        if rank is None or rank > 3:
            top = metas[0]
            failures.append(
                {
                    "id": it.id,
                    "question": it.question,
                    "gold": f"{it.doc_id} p.{it.page_start}-{it.page_end}",
                    "top1": f"{top['doc_id']} p.{top['page_start']}-{top['page_end']}",
                    "rank": rank,
                }
            )

    context = _judge_context([r for r in inscope if r["item"].reference_answer]) if judge else None

    return {
        "context_precision": context,
        "top_n": settings.rerank_top_n,
        "k_values": list(K_VALUES),
        "pool": pool,
        "n_in_scope": len(inscope),
        "n_out_of_scope": len(offscope),
        "configs": {"vector": _summarize(inscope, "vector"), "rerank": _summarize(inscope, "rerank")},
        "gate_rerank": {
            "rows": rerank_rows,
            "best": M.best_row(rerank_rows),
            "current": M.gate_rows(in_r, out_r, [settings.min_rerank_score])[0],
        },
        "gate_vector": {
            "rows": vector_rows,
            "best": M.best_row(vector_rows),
            "current": M.gate_rows(
                in_d, out_d, [settings.max_vector_distance], higher_is_relevant=False
            )[0],
        },
        "failures": failures,
    }