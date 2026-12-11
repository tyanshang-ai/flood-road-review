"""Re-score the frozen CRASAR lists and reproduce both paired cluster bootstraps.

Run from any directory: python reproduce_official.py
To omit the bootstraps: python reproduce_official.py --points-only
Uses Python 3.10+, NumPy, pandas and scikit-learn. No network or project paths.
"""

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
METHODS = {
    "Water": "score_water", "B3 raw": "score_b3_raw",
    "B3 smoothed": "score_b3_smooth", "Water + Lab": "score_water_plus_lab",
    "Water + L*": "score_water_plus_lightness",
}
METRICS = ("hits", "units_hit", "partial_hits", "total_flood_hits",
           "ap_full", "ap_partial_vs_nonflood", "ap_total_vs_nonflood")
SEEDS = {"full_pool": 202612035, "drop_dominant": 202612036}
PRIMARY = "Partial Flooding"
TOTAL = "Total Flooding"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def id_digest(ids):
    return digest(("\n".join(ids) + "\n").encode())


def require_inputs(*names):
    if not __debug__:
        raise SystemExit("Verification requires Python assertions. Run Python without -O or -OO.")
    missing = [name for name in names if not (HERE / name).is_file()]
    if missing:
        raise SystemExit("Missing official_replay files: " + ", ".join(missing))


def read_inputs():
    require_inputs("stage1_locked_manifest.json", "r1_freeze_inputs.json",
                   "frozen_six_for_harvey.json", "frozen_scores.csv.gz",
                   "reference_labels.tsv.gz")
    manifest = json.loads((HERE / "stage1_locked_manifest.json").read_text())
    freeze_path = HERE / "r1_freeze_inputs.json"
    freeze = json.loads(freeze_path.read_text())
    assert digest(freeze_path.read_bytes()) == manifest["freeze_inputs_sha256"]
    assert digest((HERE / "frozen_six_for_harvey.json").read_bytes()) == freeze["feature_recipe_file_sha256"]
    score_bytes = gzip.decompress((HERE / "frozen_scores.csv.gz").read_bytes())
    assert digest(score_bytes) == manifest["scores_csv_sha256"]
    df = pd.read_csv(io.BytesIO(score_bytes), float_precision="round_trip")
    assert not {"label", "maj_lbl"}.intersection(df)
    assert df.seg_id.is_unique and id_digest(sorted(df.seg_id)) == manifest["ordered_id_sha256"]
    assert df[list(METHODS.values())].notna().all().all()
    assert df.groupby("ortho").size().to_dict() == freeze["orthos"]
    labels = pd.read_table(HERE / "reference_labels.tsv.gz")
    assert labels.seg_id.is_unique and set(df.seg_id) == set(labels.seg_id)
    assert labels.label.isin([0,1]).all() and labels.maj_lbl.notna().all()
    assert (labels.label.eq(1) == labels.maj_lbl.isin([PRIMARY, TOTAL])).all()
    return manifest, df.merge(labels, on="seg_id", validate="one_to_one")


def check_points(pool, df, manifest, queues):
    points_file = "r1_fullpool_summary.tsv" if pool == "full_pool" else "r1_drop_dominant_summary.tsv"
    points = pd.read_table(HERE / points_file).set_index(["budget_percent", "method"])
    images = pd.read_table(HERE / "r1_by_ortho_slots_and_hits.tsv")
    images = images[images.pool == pool].set_index(["budget_percent", "method", "ortho"])
    turnover = pd.read_table(HERE / "r1_turnover_vs_water.tsv")
    turnover = turnover[turnover.pool == pool]
    water = df.sort_values([METHODS["Water"], "seg_id"], ascending=[False, True])
    wet_images = set(df.loc[df.label == 1, "ortho"])
    for method, col in METHODS.items():
        ranked = df.sort_values([col, "seg_id"], ascending=[False, True])
        key = col.removeprefix("score_")
        assert id_digest(ranked.seg_id) == manifest["full_order_sha256"][f"{pool}__{key}"]
        for pct in (5, 10):
            k = math.ceil(pct * len(df) / 100)
            queue_name = f"r1_{pool}_{key}_{pct}pct_K{k}.csv"
            content = queues.read(queue_name)
            assert digest(content) == manifest["queue_sha256"][queue_name]
            queue = pd.read_csv(io.BytesIO(content))
            top = ranked.iloc[:k]
            assert queue.seg_id.tolist() == top.seg_id.tolist()
            assert queue["rank"].tolist() == list(range(1, k + 1))
            winning = top[top.label.eq(1)]
            pos = df[df.label.eq(1)]
            base_k = water.iloc[:k]
            ref_ids = set(base_k.loc[base_k.label.eq(1), "seg_id"])
            found = set(winning.seg_id)
            row = points.loc[(pct, method)]
            assert row.n_eligible == len(df) and row.slots == k and row.pos_total == len(pos)
            assert row.hits == len(winning) and row.vs_water_delta_hits == len(found) - len(ref_ids)
            assert row.vs_water_gained_pos == len(found - ref_ids) and row.vs_water_lost_pos == len(ref_ids - found)
            assert row.u2_hit == winning.u2_edge_id.nunique() and row.u2_denom == pos.u2_edge_id.nunique()
            assert row.orig_line_hit == winning.orig_line_key.nunique() and row.orig_line_denom == pos.orig_line_key.nunique()
            assert row.partial_total == pos.maj_lbl.eq(PRIMARY).sum() and row.total_flood_total == pos.maj_lbl.eq(TOTAL).sum()
            assert row.partial_hits == winning.maj_lbl.eq(PRIMARY).sum() and row.total_flood_hits == winning.maj_lbl.eq(TOTAL).sum()
            assert row.dry_ortho_slots == (~top.ortho.isin(wet_images)).sum()
            ap = [average_precision_score(df.label, df[col])]
            for subtype in [PRIMARY, TOTAL]:
                subset = df[df.label.eq(0) | df.maj_lbl.eq(subtype)]
                ap.append(average_precision_score(subset.label, subset[col]))
            np.testing.assert_allclose(ap, row[list(METRICS[4:])].astype(float), atol=5.1e-7, rtol=0)
            for ortho, d in df.groupby("ortho"):
                g = top[top.ortho.eq(ortho)]
                w, actual = g[g.label.eq(1)], images.loc[(pct, method, ortho)]
                truths = d[d.label.eq(1)]
                counts = [len(d), len(truths), truths.maj_lbl.eq(PRIMARY).sum(), truths.maj_lbl.eq(TOTAL).sum(),
                          truths.u2_edge_id.nunique(), truths.orig_line_key.nunique(), len(g), len(w),
                          w.maj_lbl.eq(PRIMARY).sum(), w.maj_lbl.eq(TOTAL).sum(), w.u2_edge_id.nunique(),
                          w.orig_line_key.nunique()]
                assert counts == actual.iloc[2:].tolist(), (pool, method, pct, ortho, actual.index)
            if method != "Water":
                changes = turnover[turnover.method.eq(method) & turnover.budget_percent.eq(pct)]
                for direction, ids in [("gained", found - ref_ids), ("lost", ref_ids - found)]:
                    selection = changes[changes.direction.eq(direction)]
                    assert set(selection.seg_id) == ids
                    for item in selection.itertuples():
                        assert water.iloc[item.water_rank-1].seg_id == item.seg_id
                        assert ranked.iloc[item.method_rank-1].seg_id == item.seg_id
    print(f"{pool}: 5 full-order hashes, 10 ordered prefixes, all point estimates, image breakdown and turnover passed.", flush=True)


class WeightedOrder:
    """Compute exact counts for sampled road copies and tie-group average precision."""

    def __init__(self, data, col, unit):
        order = np.lexsort((data.seg_id.to_numpy(), -data[col].to_numpy()))
        self.units = unit[order]
        self.scores = data[col].to_numpy()[order]
        self.pos = data.label.to_numpy(dtype=bool)[order]
        self.partial = data.maj_lbl.eq(PRIMARY).to_numpy()[order]
        self.total = data.maj_lbl.eq(TOTAL).to_numpy()[order]
        self.first_hit = np.zeros(len(order), dtype=int)
        positive = np.flatnonzero(self.pos)
        _, first = np.unique(self.units[positive], return_index=True)
        self.first_hit[positive[first]] = 1
        self.indices = []
        for eligible, positive_mask in [(np.ones(len(order), dtype=bool), self.pos),
                                         (~self.total, self.partial), (~self.partial, self.total)]:
            included = np.flatnonzero(eligible)
            positions = np.flatnonzero(positive_mask[included])
            scores = -self.scores[included]
            last_of_tie = np.searchsorted(scores, scores[positions], side="right") - 1
            last_positive_of_tie = np.searchsorted(positions, last_of_tie, side="right") - 1
            self.indices.append((included, positions, last_of_tie, last_positive_of_tie))

    def evaluate(self, counts, budgets):
        weight = counts[self.units]
        cumulative = np.cumsum(weight)
        aps = []
        for included, pos, tie_end, positive_end in self.indices:
            eligible_weight = weight[included]
            positive_weight = eligible_weight[pos]
            total_positive = positive_weight.sum()
            if total_positive == 0:
                aps.append(np.nan)
                continue
            use = positive_weight > 0
            numerator = positive_weight.cumsum()[positive_end[use]]
            denominator = eligible_weight.cumsum()[tie_end[use]]
            aps.append((positive_weight[use] * numerator / denominator).sum() / total_positive)
        result = []
        for k in budgets:
            boundary = int(np.searchsorted(cumulative, k))
            inspected = weight[:boundary + 1].copy()
            inspected[-1] -= cumulative[boundary] - k
            counts_at_k = [int(inspected @ values[:boundary+1]) for values in
                           [self.pos, self.first_hit, self.partial, self.total]]
            result.append(counts_at_k + aps)
        return np.array(result)

    def physical_check(self, counts, budgets, expected):
        copies = np.repeat(np.arange(len(self.units)), counts[self.units])
        # Segments sharing one road unit keep the same range of copy identifiers.
        serial = np.concatenate([np.arange(n) for n in counts[self.units] if n])
        ap = []
        for eligible, pos in [(np.ones(len(self.pos), dtype=bool), self.pos),
                              (~self.total, self.partial), (~self.partial, self.total)]:
            rows = copies[eligible[copies]]
            ap.append(average_precision_score(pos[rows], self.scores[rows]) if pos[rows].any() else np.nan)
        for i, k in enumerate(budgets):
            r = copies[:k]
            selected = self.pos[r]
            roads = set(zip(self.units[r[selected]], serial[:k][selected]))
            actual = [selected.sum(), len(roads), self.partial[r].sum(), self.total[r].sum(), *ap]
            np.testing.assert_allclose(expected[i], actual, atol=1e-12, rtol=0, equal_nan=True)


def check_bootstrap(pool, df):
    groups = [sorted(g.u2_edge_id.unique()) for _, g in df.groupby("ortho", sort=True)]
    boundaries = np.cumsum([0, *map(len, groups)])
    codes = {u:i for i, u in enumerate(road for group in groups for road in group)}
    unit = df.u2_edge_id.map(codes).to_numpy(dtype=int)
    sizes = np.bincount(unit)
    orders = [WeightedOrder(df, c, unit) for c in METHODS.values()]
    rng = np.random.default_rng(SEEDS[pool])
    samples = np.empty((5000, len(orders), 2, len(METRICS)))
    truth = np.array([order.evaluate(np.ones_like(sizes), [math.ceil(len(df)*q) for q in (.05,.1)])
                      for order in orders])
    for draw in range(len(samples)):
        picked = np.concatenate([rng.integers(lo, hi, size=hi-lo, dtype=np.int64)
                                 for lo, hi in zip(boundaries[:-1], boundaries[1:])])
        counts = np.bincount(picked, minlength=len(sizes))
        n = int(counts @ sizes)
        budgets = [math.ceil(n*q) for q in (.05,.1)]
        for j, order in enumerate(orders):
            result = order.evaluate(counts, budgets)
            samples[draw,j] = result
            if draw in [0, 2499, 4999]:
                order.physical_check(counts, budgets, result)
    original = pd.read_table(HERE / "r1_paired_bootstrap_vs_water.tsv")
    original = original[original.pool.eq(pool)].set_index(["comparison", "budget_percent", "metric"])
    for j, method in enumerate(METHODS):
        if j == 0:
            continue
        delta = samples[:,j] - samples[:,0]
        for k, pct in enumerate((5, 10)):
            for metric_idx, metric in enumerate(METRICS):
                d = delta[:,k,metric_idx]
                valid = d[np.isfinite(d)]
                row = original.loc[(method + " - Water", pct, metric)]
                assert len(valid) == row.n_valid_draws
                lo, med, hi = np.percentile(valid, [2.5,50,97.5])
                test = [truth[j,k,metric_idx], truth[0,k,metric_idx], truth[j,k,metric_idx]-truth[0,k,metric_idx],
                        lo,med,hi,1-len(valid)/len(d)]
                reference = row[["method_point","water_point","point_diff","ci_low_2p5","boot_median_diff",
                                 "ci_high_97p5","missing_rate"]].to_numpy(dtype=float)
                np.testing.assert_allclose(test, reference, atol=5.1e-7, rtol=0)
    print(f"{pool}: all 56 interval rows, missing counts and three physical expansions per method passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points-only", action="store_true")
    args = parser.parse_args()
    require_inputs("r1_fullpool_summary.tsv", "r1_drop_dominant_summary.tsv",
                   "r1_by_ortho_slots_and_hits.tsv", "r1_turnover_vs_water.tsv",
                   "locked_inspection_lists.zip")
    if not args.points_only:
        require_inputs("r1_paired_bootstrap_vs_water.tsv")
    manifest, df = read_inputs()
    pools = {"full_pool": df, "drop_dominant": df[df.ortho.ne(manifest["excluded_dominant_ortho"])]}
    with zipfile.ZipFile(HERE / "locked_inspection_lists.zip") as queues:
        assert set(queues.namelist()) == set(manifest["queue_sha256"])
        for name, data in pools.items():
            check_points(name, data, manifest, queues)
    if not args.points_only:
        for name, data in pools.items():
            check_bootstrap(name, data)


if __name__ == "__main__":
    main()
