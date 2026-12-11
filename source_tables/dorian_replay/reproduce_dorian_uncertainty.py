"""Calculate random-order expectations and paired, within-block road-unit intervals."""
import argparse
import csv
import gzip
import io
import math
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS = 5000
SEED = 202612041
BUDGETS = (5, 10)
METHODS = {"RGB": "score_rgb_ens", "Water + Lab": "score_water_plus_lab", "Water": "score_water"}
METRICS = ("hits", "units", "AP")


def budget_size(n, pct):
    return (n * pct + 99) // 100


def random_rows(rows):
    """Uniform random permutation of all eligible segments, without replacement."""
    n = len(rows)
    labels = Counter(r["final_label"] for r in rows)
    wet_per_unit = Counter(r["u2_edge_id"] for r in rows if r["final_label"] != "dry")
    p = labels["partial"] + labels["total"]
    harmonic = math.fsum(1 / i for i in range(1, n + 1))
    expected_ap = ((harmonic + (p - 1) * (n - harmonic) / (n - 1)) / n
                   if n > 1 and p else (1.0 if p else math.nan))
    for pct in BUDGETS:
        k = budget_size(n, pct)
        total_subsets = math.comb(n, k)
        coverage = math.fsum(1 - math.comb(n - m, k) / total_subsets
                             for m in wet_per_unit.values())
        yield dict(budget_pct=pct, N=n, K=k, positives=p, prevalence=p/n,
                   expected_hits=k*p/n, expected_units=coverage,
                   expected_partial_hits=k*labels["partial"]/n,
                   expected_total_hits=k*labels["total"]/n, expected_AP=expected_ap)


def evaluate(unit_rows, draws, positive, scores, seg_ids):
    """Expand repeated draws into distinct copies of their eligible segments."""
    indices = np.concatenate([unit_rows[u] for u in draws])
    copy_ids = np.repeat(np.arange(len(draws)), [len(unit_rows[u]) for u in draws])
    hits = positive[indices]
    n_pos = hits.sum()
    values = np.empty((len(scores), len(BUDGETS), len(METRICS)))
    for method, score in enumerate(scores):
        score_values = score[indices]
        order = np.lexsort((copy_ids, seg_ids[indices], -score_values))
        ranked = hits[order]
        sorted_scores = score_values[order]
        ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order)-1]
        cumulative_hits = ranked.cumsum()[ends]
        new_hits = np.diff(cumulative_hits, prepend=0)
        ap = np.dot(new_hits, cumulative_hits / (ends + 1)) / n_pos if n_pos else np.nan
        for b, pct in enumerate(BUDGETS):
            k = budget_size(len(order), pct)
            wet = order[:k][ranked[:k]]
            values[method, b] = (len(wet), len(np.unique(copy_ids[wet])), ap)
    return values


def bootstrap_rows(rows):
    u2 = np.array([r["u2_edge_id"] for r in rows])
    blocks = np.array([r["block_id"] for r in rows])
    ids = np.array([r["seg_id"] for r in rows])
    pos = np.array([r["final_label"] != "dry" for r in rows])
    scores = [np.array([float(r[column]) for r in rows]) for column in METHODS.values()]
    units, inverse = np.unique(u2, return_inverse=True)
    grouped_units = [np.unique(inverse[blocks == b]) for b in sorted(set(blocks))]
    if sum(map(len, grouped_units)) != len(units):
        raise ValueError("A unit spans multiple sampling blocks")
    unit_rows = [np.flatnonzero(inverse == i) for i in range(len(units))]
    point = evaluate(unit_rows, np.arange(len(units)), pos, scores, ids)
    draws = np.empty((DRAWS,) + point.shape)
    rng = np.random.default_rng(SEED)
    for i in range(DRAWS):
        sample = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in grouped_units])
        draws[i] = evaluate(unit_rows, sample, pos, scores, ids)
    for comp, name in enumerate(METHODS):
        if name == "RGB":
            continue
        for b, pct in enumerate(BUDGETS):
            for m, metric in enumerate(METRICS):
                diffs = draws[:, 0, b, m] - draws[:, comp, b, m]
                valid = diffs[np.isfinite(diffs)]
                lo, hi = np.percentile(valid, [2.5, 97.5], method="linear")
                yield dict(method="RGB", comparator=name, budget_pct=pct, metric=metric,
                           difference=point[0,b,m]-point[comp,b,m], ci_2p5=lo, ci_97p5=hi,
                           valid_draws=len(valid), n_draws=DRAWS, seed=SEED)


def handle_table(path, rows, write):
    rows = list(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{val:.6f}" if isinstance(val, (float, np.floating)) else val
                         for key, val in row.items()})
    text = buffer.getvalue()
    if write:
        path.write_text(text, encoding="utf-8")
    elif text != path.read_text(encoding="utf-8"):
        raise ValueError(f"Calculated values differ from {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the two tables.")
    args = parser.parse_args()
    with gzip.open(HERE / "segments.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["final_label"] != "unreadable"]
    handle_table(HERE / "dorian_random_expectations.tsv", random_rows(rows), args.write)
    handle_table(HERE / "dorian_paired_uncertainty.tsv", bootstrap_rows(rows), args.write)
    print(f"Calculated exact random expectations and {DRAWS} paired road-unit draws.")


if __name__ == "__main__":
    main()
