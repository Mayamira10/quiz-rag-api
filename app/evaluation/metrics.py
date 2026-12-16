from collections import Counter


def first_rank(relevant_flags):
    """Rang (à partir de 1) du premier résultat pertinent, None s'il n'y en a pas."""
    for i, ok in enumerate(relevant_flags, 1):
        if ok:
            return i
    return None


def hit_at_k(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks):
    return sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def majority_doc(doc_ids):
    return Counter(doc_ids).most_common(1)[0][0] if doc_ids else None


def gate_rows(in_scores, out_scores, thresholds, higher_is_relevant=True):
    """Pour chaque seuil : part des questions du cours conservées et part des hors-sujet rejetés."""
    rows = []
    for t in thresholds:
        if higher_is_relevant:
            kept = sum(s >= t for s in in_scores)
            rejected = sum(s < t for s in out_scores)
        else:
            kept = sum(s <= t for s in in_scores)
            rejected = sum(s > t for s in out_scores)
        keep_rate = kept / len(in_scores) if in_scores else 0.0
        reject_rate = rejected / len(out_scores) if out_scores else 0.0
        rows.append(
            {
                "threshold": t,
                "answerable_kept": keep_rate,
                "offtopic_rejected": reject_rate,
                "balanced_acc": (keep_rate + reject_rate) / 2,
            }
        )
    return rows


def best_row(rows):
    """Meilleure exactitude équilibrée ; en cas d'égalité, milieu du plateau."""
    top = max(round(r["balanced_acc"], 6) for r in rows)
    ties = [r for r in rows if round(r["balanced_acc"], 6) == top]
    return ties[len(ties) // 2]

def precision_at_k(flags, k):
    """Part des k premiers résultats qui sont pertinents."""
    return sum(flags[:k]) / k if k > 0 else 0.0


def recall_at_k(flags, n_relevant, k):
    """Part de tous les passages pertinents du corpus retrouvés dans les k premiers.
    None si aucun passage pertinent n'existe (benchmark périmé) : à exclure de la moyenne."""
    return sum(flags[:k]) / n_relevant if n_relevant else None


def average_precision(flags):
    """Context precision (définition RAGAS) : moyenne des precision@i aux rangs pertinents.
    Elle est haute quand les passages utiles sont classés en premier."""
    hits, total = 0, 0.0
    for i, ok in enumerate(flags, 1):
        if ok:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def mean(values):
    """Moyenne en ignorant les None ; None s'il ne reste rien."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None