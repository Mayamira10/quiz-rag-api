from app.config import settings


def config_snapshot() -> dict:
    s = settings
    return {
        "embedding_model": s.embedding_model,
        "reranker_model": s.reranker_model,
        "chunk_size / overlap": f"{s.chunk_size} / {s.chunk_overlap}",
        "candidats vectoriels": s.retrieval_k,
        "min_rerank_score (actuel)": s.min_rerank_score,
        "max_vector_distance (actuel)": s.max_vector_distance,
        "llm_model": s.llm_model,
        "judge_model": s.judge_model,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _opt(x) -> str:
    return "n/a" if x is None else _pct(x)


def _cell(text: str, n: int = 90) -> str:
    return str(text)[:n].replace("|", "/").replace("\n", " ")


def _gate_table(rows, current, best, picks, fmt):
    wanted = {r["threshold"]: r for r in rows if picks(r["threshold"])}
    wanted[current["threshold"]] = current
    wanted[best["threshold"]] = best
    lines = [
        "| Seuil | Questions du cours conservées | Hors-sujet rejetés | Exactitude équilibrée |",
        "|---|---|---|---|",
    ]
    for t in sorted(wanted):
        r = wanted[t]
        tags = []
        if t == best["threshold"]:
            tags.append("recommandé")
        if t == current["threshold"]:
            tags.append("actuel")
        label = fmt.format(t) + (f" ({', '.join(tags)})" if tags else "")
        lines.append(
            f"| {label} | {_pct(r['answerable_kept'])} | {_pct(r['offtopic_rejected'])} | {_pct(r['balanced_acc'])} |"
        )
    return lines


def render(retrieval, generation, config) -> str:
    out = ["# Rapport de benchmark", "", "## Configuration", ""]
    out += [f"- {k} : `{v}`" for k, v in config.items()]
    out.append("")

    if retrieval:
        r = retrieval
        out += [
            "## 1. Récupération des documents",
            "",
            f"{r['n_in_scope']} questions issues du corpus, {r['n_out_of_scope']} questions hors périmètre, "
            f"{r['pool']} candidats vectoriels avant reranking.",
            "Un passage est correct s'il appartient au bon chapitre et recouvre les pages de la source.",
            "",
            "| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Bon chapitre en top-1 | Chapitre résolu (vote top-6) |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, label in (("vector", "Recherche vectorielle seule"), ("rerank", "Vectoriel + reranking")):
            c = r["configs"][key]
            out.append(
                f"| {label} | {_pct(c['hit@1'])} | {_pct(c['hit@3'])} | {_pct(c['hit@5'])} | "
                f"{c['mrr']:.3f} | {_pct(c['doc_hit@1'])} | {_pct(c['chapter_resolution'])} |"
            )

        if r.get("k_values"):  # absent des résultats produits avant ces métriques
            out += ["", "### Precision@k et Recall@k", "",
                    "| k | Precision vectoriel | Precision reranking | Recall vectoriel | Recall reranking |",
                    "|---|---|---|---|---|"]
            v, rr = r["configs"]["vector"], r["configs"]["rerank"]
            for k in r["k_values"]:
                out.append(
                    f"| {k} | {_opt(v[f'precision@{k}'])} | {_opt(rr[f'precision@{k}'])} | "
                    f"{_opt(v[f'recall@{k}'])} | {_opt(rr[f'recall@{k}'])} |"
                )
            out += ["", "Une question a souvent peu de passages pertinents : la precision@k baisse "
                        "alors mécaniquement quand k augmente."]

        cp = r.get("context_precision")
        if cp:
            out += [
                "",
                f"### Context precision (juge LLM, top-{r['top_n']}, {cp['n_judged']} questions)",
                "",
                f"- Recherche vectorielle seule : {_opt(cp['vector'])}",
                f"- Vectoriel + reranking : {_opt(cp['rerank'])}",
            ]

        out += ["", "### Filtre « hors périmètre » (score du meilleur passage)", "", "Score du reranker :", ""]
        g = r["gate_rerank"]
        out += _gate_table(g["rows"], g["current"], g["best"], lambda t: t == int(t) and -6 <= t <= 4, "{:.1f}")
        out += ["", "Distance vectorielle (repli sans reranker) :", ""]
        g = r["gate_vector"]
        out += _gate_table(
            g["rows"], g["current"], g["best"], lambda t: round(t * 100) % 2 == 0 and 0.10 <= t <= 0.24, "{:.2f}"
        )

        if r["failures"]:
            out += [
                "",
                "### Questions mal classées (rang supérieur à 3 avec reranking)",
                "",
                "| id | question | attendu | top-1 obtenu | rang |",
                "|---|---|---|---|---|",
            ]
            for f in r["failures"][:10]:
                out.append(
                    f"| {f['id']} | {_cell(f['question'])} | {_cell(f['gold'], 60)} | {_cell(f['top1'], 60)} | {f['rank'] or '>20'} |"
                )
        out.append("")

    if generation:
        g = generation
        out += [
            "## 2. Génération des QCM",
            "",
            f"Un second modèle (`{g['judge_model']}`) répond à chaque QCM à partir du seul passage cité, "
            "sans connaître la bonne réponse.",
            "",
            "| Mesure | Résultat |",
            "|---|---|",
            f"| Chapitres testés | {g['n_docs']} |",
            f"| Chapitres avec le nombre de questions demandé | {g['n_ok']} / {g['n_docs']} |",
            f"| Questions générées | {g['n_questions']} |",
            f"| Temps moyen par chapitre | {g['avg_seconds']:.1f} s |",
            f"| Accord du solveur avec la bonne réponse | {_pct(g['solver_agreement'])} |",
            f"| Questions sans réponse possible depuis la source citée | {_pct(g['none_rate'])} |",
            f"| Format mobile respecté (question ≤ 140, propositions ≤ 60 caractères) | {_pct(g['format_ok'])} |",
            f"| Faithfulness ({g.get('n_judged', 0)} questions jugées) | {_opt(g.get('faithfulness'))} |",
            f"| Answer relevancy | {_opt(g.get('answer_relevancy'))} |",
            "",
            f"Répartition de la bonne réponse : {g['letters']}",
            f"Répartition des niveaux : {g['levels']}",
        ]
        if g["flagged"]:
            out += ["", "### Désaccords à vérifier à la main", ""]
            for f in g["flagged"][:10]:
                out.append(
                    f"- `{f['doc_id']}` {f['citation']} : « {_cell(f['question'], 110)} » "
                    f"(clé {f['key']}, solveur {f['solver']})"
                )
        if g.get("unfaithful"):
            out += ["", "### Affirmations non soutenues par la source", ""]
            for f in g["unfaithful"][:10]:
                out.append(
                    f"- `{f['doc_id']}` « {_cell(f['question'])} » : {_cell('; '.join(f['claims']), 160)}"
                )
        out.append("")

    out += [
        "## Limites",
        "",
        "- Les questions de test sont générées à partir des passages : elles sont plus proches du texte que des questions réelles, "
        "les scores de récupération sont donc optimistes.",
        "- Le solveur est un LLM : un désaccord peut venir de lui. Les désaccords listés sont à vérifier à la main.",
        "- Échantillon réduit (quelques dizaines de questions) : les écarts de quelques points ne sont pas significatifs.",
        "- Les requêtes très courtes (quelques mots) ne sont pas évaluées.",
        "",
    ]
    return "\n".join(out)