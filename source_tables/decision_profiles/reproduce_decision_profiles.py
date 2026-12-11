"""Recreate the task-specific method rankings from the distributed point estimates."""

import argparse
import csv
from collections import Counter
from itertools import combinations
from math import comb, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("Water", "B3 raw", "B3 smoothed", "Water + Lab", "Water + L*")
METRICS = ("hits", "units_hit", "partial_hits", "total_flood_hits", "ap_full")
COUNTS = ("n_eligible", "slots", "flooded_units", "partial_total", "total_flood_total")
POOLS = (
    "Laura", "Ida", "Ian", "Harvey", "Official full", "Official excluding SteinhatcheeRiver"
)
HURRICANES = Path("manuscript_jstars_budget/source_tables/paired_bootstrap/point_estimates_5pct_10pct.tsv")
OFFICIAL = Path("road_budget_joint_probe/external_review_20261203/r1_official12_frozen_verify")
INPUT_NAME = "profile_values.tsv"


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(hurricanes, official):
    sources = [
        (hurricanes, None),
        (official / "r1_fullpool_summary.tsv", "Official full"),
        (official / "r1_drop_dominant_summary.tsv", "Official excluding SteinhatcheeRiver"),
    ]
    rows = []
    for path, official_pool in sources:
        for row in read_tsv(path):
            rows.append({
                "pool": official_pool or row["event"],
                "budget_percent": row["budget_percent"],
                "method": row["method"],
                "evidence_stage": row.get("evidence_stage", "frozen_known_official_split"),
                "n_eligible": row["n_eligible"],
                "slots": row["slots"],
                "flooded_units": row.get("u2_denom", row.get("units_flooded_denom")),
                "partial_total": row["partial_total"],
                "total_flood_total": row["total_flood_total"],
                "hits": row["hits"],
                "units_hit": row.get("u2_hit", row.get("units_hit")),
                "partial_hits": row["partial_hits"],
                "total_flood_hits": row["total_flood_hits"],
                "ap_full": row["ap_full"],
            })
    return sorted(rows, key=lambda row: (
        POOLS.index(row["pool"]), int(row["budget_percent"]), METHODS.index(row["method"])
    ))


def group_rows(rows):
    groups = {}
    for row in rows:
        budget = int(row["budget_percent"])
        group = groups.setdefault((row["pool"], budget), {})
        method = row["method"]
        if method in group:
            raise ValueError(f"Duplicate method for {row['pool']} at {budget}%: {method}")
        numeric = {key: int(row[key]) for key in (*COUNTS, *METRICS[:-1])}
        numeric["ap_full"] = float(row["ap_full"])
        assert numeric["hits"] == numeric["partial_hits"] + numeric["total_flood_hits"]
        assert numeric["slots"] == (budget * numeric["n_eligible"] + 99) // 100
        assert 0 <= numeric["units_hit"] <= min(numeric["hits"], numeric["flooded_units"])
        assert numeric["partial_hits"] <= numeric["partial_total"]
        assert numeric["total_flood_hits"] <= numeric["total_flood_total"]
        assert 0 <= numeric["ap_full"] <= 1
        group[method] = numeric
    assert set(groups) == {(pool, budget) for pool in POOLS for budget in (5, 10)}
    for (pool, _), group in groups.items():
        assert set(group) == set(METHODS)
        for col in COUNTS:
            assert len({group[m][col] for m in METHODS}) == 1
        for m in METHODS:
            assert groups[(pool, 5)][m]["ap_full"] == groups[(pool, 10)][m]["ap_full"]
    return groups


def compare_orderings(group, methods, x, y):
    counts = Counter()
    pairs = []
    for a, b in combinations(methods, 2):
        dx = group[a][x] - group[b][x]
        dy = group[a][y] - group[b][y]
        if dx == 0 and dy == 0:
            kind = "tied_both"
        elif dx == 0:
            kind = "tied_x_only"
        elif dy == 0:
            kind = "tied_y_only"
        elif (dx > 0) == (dy > 0):
            kind = "concordant"
        else:
            kind = "discordant"
        counts[kind] += 1
        pairs.append({
            "metric_x": x, "metric_y": y, "method_a": a, "method_b": b,
            "includes_lightness": int("Water + L*" in (a, b)),
            "x_a": group[a][x], "x_b": group[b][x], "y_a": group[a][y], "y_b": group[b][y],
            "ordering": kind,
        })
    p, q = counts["concordant"], counts["discordant"]
    denominator = sqrt((p + q + counts["tied_x_only"]) * (p + q + counts["tied_y_only"]))
    assert sum(counts.values()) == comb(len(methods), 2)
    return {
        "metric_x": x,
        "metric_y": y,
        "method_pairs": comb(len(methods), 2),
        "concordant": p,
        "discordant": q,
        "tied_x_only": counts["tied_x_only"],
        "tied_y_only": counts["tied_y_only"],
        "tied_both": counts["tied_both"],
        "kendall_tau_b": f"{(p - q) / denominator:.6f}" if denominator else "NA",
    }, pairs


def method_ranking(group, methods, metric):
    values = sorted({group[m][metric] for m in methods}, reverse=True)
    tiers = [[m for m in methods if group[m][metric] == v] for v in values]
    return {
        "metric": metric,
        "maximum": f"{values[0]:.6f}" if metric == "ap_full" else values[0],
        "winner_count": len(tiers[0]),
        "winners": " = ".join(tiers[0]),
        "method_order": " > ".join(" = ".join(t) for t in tiers),
    }


def exchange(group, a, b):
    dh = group[b]["hits"] - group[a]["hits"]
    du = group[b]["units_hit"] - group[a]["units_hit"]
    extra = abs(du)
    if extra:
        high = b if du > 0 else a
        directed_hits = dh if du > 0 else -dh
        hits_gained = max(directed_hits, 0) / extra
        hits_forgone = max(-directed_hits, 0) / extra
    return {
        "method_a": a,
        "method_b": b,
        "delta_hits_b_minus_a": dh,
        "delta_units_b_minus_a": du,
        "higher_coverage_method": high if extra else "NA",
        "net_extra_units": extra,
        "net_hits_gained_per_extra_unit": f"{hits_gained:.6f}" if extra else "NA",
        "net_hits_forgone_per_extra_unit": f"{hits_forgone:.6f}" if extra else "NA",
    }


def calculate(rows):
    orders, agreements, exchanges, pair_details = [], [], [], []
    groups = group_rows(rows)
    for pool in POOLS:
        for budget in (5, 10):
            group = groups[(pool, budget)]
            header = {"pool": pool, "budget_percent": budget, "slots": group["Water"]["slots"]}
            for name, methods in [("primary_four", METHODS[:4]), ("sensitivity_five", METHODS)]:
                context = dict(header, method_set=name)
                for metric in METRICS:
                    orders.append({**context, **method_ranking(group, methods, metric)})
                for x, y in combinations(METRICS, 2):
                    agreement, details = compare_orderings(group, methods, x, y)
                    agreements.append({**context, **agreement})
                    if name == "sensitivity_five":
                        pair_details.extend({**header, **pair} for pair in details)
            for a, b in combinations(METHODS, 2):
                exchanges.append({**header, "includes_lightness": int(b == "Water + L*"),
                                  **exchange(group, a, b)})
    return {
        "method_rankings.tsv": orders,
        "rank_agreement.tsv": agreements,
        "pairwise_exchanges.tsv": exchanges,
        "pair_order_details.tsv": pair_details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Read the three original summary tables under the project root.")
    parser.add_argument("--out", type=Path, default=HERE / "recomputed")
    args = parser.parse_args()
    if args.project:
        rows = summary_rows(args.project / HURRICANES, args.project / OFFICIAL)
    else:
        rows = summary_rows(
            HERE.parent / "paired_bootstrap" / "point_estimates_5pct_10pct.tsv",
            HERE.parent / "official_replay",
        )
    outputs = calculate(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, result in {INPUT_NAME: rows, **outputs}.items():
        write_tsv(args.out / filename, result)


if __name__ == "__main__":
    main()
