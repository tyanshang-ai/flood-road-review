"""Check the Dorian ranks, adjudicated metrics, block sensitivity and initial agreement."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = ("dry", "partial", "total", "unreadable")
FLOODED = {"partial", "total"}
METHODS = {
    "Water": "water",
    "B3 raw": "b3_raw",
    "B3 smoothed": "b3_smooth",
    "Water + Lab": "water_plus_lab",
    "RGB": "rgb_ens",
    "Water + RGB": "water_plus_rgb_ens",
    "Water + L*": "water_plus_lightness",
}
for seed in (42, 43, 44):
    METHODS[f"RGB (s{seed})"] = f"rgb_s{seed}"
    METHODS[f"Water + RGB (s{seed})"] = f"water_plus_rgb_s{seed}"


def check(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: calculated {actual!r}, expected {expected!r}")


def read_tsv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def counts(segments):
    return Counter(s["final_label"] for s in segments)


def order(segments, score):
    return sorted(segments, key=lambda s: (-s[score], s["seg_id"]))


def threshold_ap(ranked, score, n_positive):
    """Each unique threshold adds recall times cumulative precision (including ties)."""
    if not n_positive:
        return "N/A"
    retrieved = hits = 0
    contributions = []
    for _, group in groupby(ranked, key=itemgetter(score)):
        labels = [s["final_label"] for s in group]
        new_hits = sum(label in FLOODED for label in labels)
        retrieved += len(labels)
        hits += new_hits
        contributions.append(new_hits * (hits / retrieved))
    return round(math.fsum(contributions) / n_positive, 6)


def metrics(segments, pool_name):
    readable = [s for s in segments if s["final_label"] != "unreadable"]
    count = counts(readable)
    total_pos = count["partial"] + count["total"]
    units = {s["u2_edge_id"] for s in readable if s["final_label"] in FLOODED}
    for method, score in METHODS.items():
        ranked = order(readable, score)
        ap = threshold_ap(ranked, score, total_pos)
        for budget in (5, 10):
            k = (len(ranked) * budget + 99) // 100
            wet = [s for s in ranked[:k] if s["final_label"] in FLOODED]
            composition = counts(wet)
            yield dict(
                pool=pool_name, budget_pct=budget, N_eval=len(ranked), K=k,
                N_pos=total_pos, N_partial=count["partial"], N_total=count["total"],
                pos_U2_total=len(units), method=method, hits=len(wet),
                precision_at_K=round(len(wet) / k, 6) if k else "",
                pos_U2_covered=len({s["u2_edge_id"] for s in wet}),
                partial_hits=composition["partial"], total_hits=composition["total"], AP=ap,
            )


def check_table(records, name, keys):
    expected = read_tsv(name)
    key = itemgetter(*keys)
    observed = [{k: str(v) for k, v in row.items()} for row in records]
    check(sorted(observed, key=key), sorted(expected, key=key), name)
    return len(observed)


def agreement(matrix):
    total = sum(matrix.values())
    matches = sum(n for (a, b), n in matrix.items() if a == b)
    row_sums, col_sums = Counter(), Counter()
    for (a, b), n in matrix.items():
        row_sums[a] += n
        col_sums[b] += n
    chance_num = sum(n * col_sums[k] for k, n in row_sums.items())
    den = total * total - chance_num
    kappa = round((total * matches - chance_num) / den, 6) if den else None
    return total, matches, round(matches / total, 6) if total else None, kappa


def check_agreement():
    matrix = {(r["label_A"], r["label_B"]): int(r["n"])
              for r in read_tsv("initial_confusion.tsv")}
    check(set(matrix), {(a, b) for a in LABELS for b in LABELS}, "four-class cells")
    binary = Counter()
    for (a, b), n in matrix.items():
        if "unreadable" not in (a, b):
            binary[a in FLOODED, b in FLOODED] += n
    for rec, name in ((matrix, "four_class"), (binary, "binary_both_readable")):
        s = json.loads((HERE / "agreement.json").read_text())[name]
        check(agreement(rec), (s["n"], s["matches"], s["agreement"], s["kappa"]), name)


def main():
    with gzip.open(HERE / "segments.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    man = json.loads((HERE / "dorian_stage1_locked_manifest.json").read_text())
    check(len(rows), man["unfiltered_pool"]["n_scored_candidates"], "roster size")
    check(len({r["seg_id"] for r in rows}), len(rows), "unique IDs")
    if any(r["final_label"] not in LABELS for r in rows):
        raise ValueError("Unrecognized reference label")
    for score in METHODS.values():
        for r in rows:
            r[score] = float(r.pop("score_" + score))
        ids = "".join(r["seg_id"] + "\n" for r in order(rows, score))
        check(hashlib.sha256(ids.encode()).hexdigest(), man["full_order_sha256"][score], score)

    by_block = defaultdict(list)
    for s in rows:
        by_block[s["block_id"]].append(s)
    block_counts, positive = [], {}
    for block_id, group in by_block.items():
        label = counts(group)
        positive[block_id] = label["partial"] + label["total"]
        block_counts.append(dict(
            site=group[0]["site"], block_id=block_id, n_unfiltered=len(group),
            n_unreadable=label["unreadable"], n_readable=len(group) - label["unreadable"],
            n_dry=label["dry"], n_partial=label["partial"], n_total=label["total"],
            n_flood_pos=positive[block_id],
        ))
    check_table(block_counts, "dorian_per_block_label_distribution.tsv", ("block_id",))
    keys = ("pool", "method", "budget_pct")
    pooled = metrics(rows, "Dorian_4blocks_pooled")
    n_pool = check_table(pooled, "dorian_main_results_5pct_10pct.tsv", keys)
    sensitivity = []
    for block_id, n in positive.items():
        if n == max(positive.values()):
            subset = [s for s in rows if s["block_id"] != block_id]
            sensitivity.extend(metrics(subset, f"Drop_max_pos_block({block_id})"))
    n_drop = check_table(sensitivity, "dorian_drop_max_block_sensitivity.tsv", keys)
    check_agreement()
    print(f"Verified {len(rows)} segments, {len(METHODS)} frozen orders, {n_pool} pooled "
          f"rows, {n_drop} omission rows, {len(by_block)} blocks and both agreement summaries.")


if __name__ == "__main__":
    main()
