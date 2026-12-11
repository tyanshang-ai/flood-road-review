#!/usr/bin/env python3
"""Check the frozen queues, seven methods, three training seeds and coverage exchanges."""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
SCORES = "r02_locked_scores_nolabel.csv.gz"
FOLDS = "R02_fold_manifest.json"
SEEDS = (42, 43, 44)
BASE = {"Water": "score_water", "B3 raw": "score_b3_raw", "B3 smoothed": "score_b3_smooth",
        "Water + Lab": "score_water_plus_lab", "Water + L*": "score_water_plus_lightness"}
LEARNED = {}
for name, stem in (("RGB", "score_rgb"), ("Water + RGB", "score_water_plus_rgb")):
    LEARNED[name] = stem + "_ens"
    LEARNED.update({f"{name} (s{s})": f"{stem}_s{s}" for s in SEEDS})
METHODS = {**BASE, **LEARNED}
COUNT_COLS = ["n_eligible", "slots", "pos_total", "u2_denom", "partial_total", "total_flood_total",
              "hits", "u2_hit", "partial_hits", "total_flood_hits", "dry_ortho_slots"]
AP_COLS = ["ap_full", "ap_partial_vs_nonflood", "ap_total_vs_nonflood"]


def table(name):
    return pd.read_csv(HERE / name, sep="\t")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def id_digest(ids):
    return digest(("\n".join(ids) + "\n").encode())


def read_frozen_inputs():
    fold = json.loads((HERE / FOLDS).read_text())
    lock = json.loads((HERE / "r02_stage1_locked_manifest.json").read_text())
    assert digest((HERE / FOLDS).read_bytes()) == lock["r02_fold_manifest_sha256"]
    assert digest((HERE / SCORES).read_bytes()) == lock["locked_scores_csv_gz_sha256"]
    members = HERE / fold["table"]
    assert digest(members.read_bytes()) == fold["compressed_file_sha256"]
    member_ids = table(fold["table"])
    data = pd.read_csv(HERE / SCORES, float_precision="round_trip")
    assert "label" not in data and "maj_lbl" not in data
    assert data.seg_id.is_unique and member_ids.seg_id.is_unique
    assert id_digest(sorted(data.seg_id)) == fold["all_ids_sha256"]
    keys = ["pool", "ortho", "seg_id"]
    assert len(data.merge(member_ids, on=keys, validate="one_to_one")) == len(data) == len(member_ids) == 30124
    fit_records = json.loads((HERE / "train_12weights_summary.json").read_text())
    assert fit_records["manifest_sha256"] == lock["r02_fold_manifest_sha256"]
    records = {(r["fold"], r["seed"]): r for r in fit_records["weights"]}
    assert len(fit_records["weights"]) == len(records) == 12
    for name, spec in fold["folds"].items():
        train = data[data.ortho.isin(spec["training_image_names"])]
        test = data[data.pool.isin(spec["eval_pools"])]
        assert set(train.ortho).isdisjoint(test.ortho) and set(train.seg_id).isdisjoint(test.seg_id)
        assert id_digest(sorted(test.seg_id)) == spec["eval_union_id_set_sha256"]
        assert id_digest(sorted(train.seg_id)) == spec["train_id_set_sha256"]
        assert len(train) == spec["train_n"] and set(test.fold) == {name}
        for seed in SEEDS:
            rec = records[name, seed]
            assert rec["train_n"] == len(train) and rec["train_id_set_sha256"] == spec["train_id_set_sha256"]
            assert [r["epoch"] for r in rec["epoch_logs"]] == list(range(1, 13))
    return data, fold, lock


def check_smoothing(data, smoothing):
    seed_cols = [f"rgb_logit_s{s}" for s in SEEDS]
    rgb = data[seed_cols].to_numpy()
    np.testing.assert_allclose(rgb.mean(axis=1), data.rgb_logit_mean, rtol=0, atol=1e-10)
    rgb = np.column_stack((data.rgb_logit_mean, rgb))
    water = data.water_logit.to_numpy()[:, None]
    raw = np.column_stack((water, rgb, (water + rgb) / 2))
    tags = ["ens", *(f"s{s}" for s in SEEDS)]
    columns = ["score_water", *(f"score_rgb_{s}" for s in tags), *(f"score_water_plus_rgb_{s}" for s in tags)]
    rebuilt = raw.copy()
    alpha, decay, radius = (smoothing[k] for k in ("alpha", "decay", "max_k"))
    for _, group in data.groupby(["ortho", "road_line"], sort=False):
        idx = group.index.to_numpy()
        if len(idx) < 2:
            continue
        pos = group.seg_idx.to_numpy()
        distance = np.abs(pos[:, None] - pos)
        weights = np.where((distance > 0) & (distance <= radius), decay ** distance, 0.0)
        totals = weights.sum(axis=1)
        active = totals > 0
        neighbors = (weights[active] @ raw[idx]) / totals[active, None]
        rebuilt[idx[active]] = (1 - alpha) * raw[idx[active]] + alpha * neighbors
    np.testing.assert_allclose(rebuilt, data[columns], atol=1e-10, rtol=0)


def candidate_pools(data, fold):
    pools = {p: data[data.pool == p] for p in fold["pool_order"]}
    omit = fold["official_sensitivity"]["exclude_ortho"]
    pools["Official-12 (no Steinhatchee)"] = pools["Official-12"].loc[lambda df: df.ortho != omit]
    return pools


def check_queues(pools, lock, fold):
    seen, orders = set(), set()
    with zipfile.ZipFile(HERE / "locked_lists.zip") as archive:
        assert len(archive.namelist()) == len(lock["queue_sha256"]) == 96
        for pool, frame in pools.items():
            spec = fold["pools"].get(pool, fold["official_sensitivity"])
            assert len(frame) == spec["n"] and id_digest(sorted(frame.seg_id)) == spec["id_set_sha256"]
            slug = pool.lower().replace(" ", "_").replace("-", "").replace("(", "").replace(")", "")
            for col in LEARNED.values():
                method = col.removeprefix("score_")
                ranked = frame.sort_values([col, "seg_id"], ascending=[False, True])
                key = f"{pool}__{method}"
                assert id_digest(ranked.seg_id) == lock["full_order_sha256"][key], key
                orders.add(key)
                for pct in (5, 10):
                    k = math.ceil(len(frame) * pct / 100)
                    assert k == spec[f"k{pct}"]
                    fname = f"r02_{slug}_{method}_{pct}pct_K{k}.csv"
                    raw = archive.read(fname)
                    assert digest(raw) == lock["queue_sha256"][fname], fname
                    queue = pd.read_csv(io.BytesIO(raw), float_precision="round_trip")
                    assert queue["rank"].tolist() == list(range(1, k + 1))
                    for column in ["pool", "ortho", "seg_id", "road_line", "u2_edge_id"]:
                        assert queue[column].tolist() == ranked.iloc[:k][column].tolist(), fname
                    np.testing.assert_array_equal(queue.score, ranked.iloc[:k][col])
                    seen.add(fname)
    assert seen == set(lock["queue_sha256"]) and orders == set(lock["full_order_sha256"])


def check_points(pools):
    main = table("r02_main_summary_5pct_10pct.tsv")
    seeds = table("r02_per_seed_summary_5pct_10pct.tsv")
    expected = pd.concat([main, seeds]).set_index(["pool", "method", "budget_percent"], verify_integrity=True)
    assert (len(main), len(seeds)) == (84, 72)
    by_image = table("r02_by_ortho_slots_and_hits.tsv").set_index(
        ["pool", "method", "budget_percent", "ortho"], verify_integrity=True)
    image_checks = 0
    for pool, frame in pools.items():
        dry = set(frame.groupby("ortho").label.sum().loc[lambda sums: sums == 0].index)
        is_partial = frame.maj_lbl == "Partial Flooding"
        is_total = frame.maj_lbl == "Total Flooding"
        is_wet = frame.label == 1
        assert np.array_equal(is_partial | is_total, is_wet)
        for name, col in METHODS.items():
            ranked = frame.sort_values([col, "seg_id"], ascending=[False, True])
            aps = [average_precision_score(mask[keep], frame.loc[keep, col])
                   for mask, keep in [(is_wet, frame.label.notna()), (is_partial, ~is_total), (is_total, ~is_partial)]]
            for pct in (5, 10):
                k = math.ceil(len(frame) * pct / 100)
                top = ranked.iloc[:k]
                wet = top[top.label == 1]
                u2_cols = ["ortho", "u2_edge_id"]
                counts = [len(frame), k, is_wet.sum(), len(frame.loc[is_wet, u2_cols].drop_duplicates()),
                          is_partial.sum(), is_total.sum(), len(wet), len(wet[u2_cols].drop_duplicates()),
                          (wet.maj_lbl == "Partial Flooding").sum(), (wet.maj_lbl == "Total Flooding").sum(),
                          top.ortho.isin(dry).sum()]
                row = expected.loc[(pool, name, pct)]
                np.testing.assert_array_equal(counts, row[COUNT_COLS].to_numpy(dtype=int))
                np.testing.assert_allclose(aps, row[AP_COLS].to_numpy(dtype=float), atol=1e-12, rtol=0)
                if name in BASE or name in ("RGB", "Water + RGB"):
                    for ortho, group in frame.groupby("ortho"):
                        selected = top[top.ortho == ortho]
                        pos = selected[selected.label == 1]
                        v = [len(group), group.label.sum(), len(selected), len(pos), pos.u2_edge_id.nunique()]
                        ref = by_image.loc[(pool, name, pct, ortho)]
                        np.testing.assert_array_equal(v, ref[["n_eligible", "pos_denom", "slots", "hits", "u2_hit"]])
                        image_checks += 1
    assert image_checks == len(by_image) == 504
    return expected


def check_decisions(points):
    exchanges = table("r02_pairwise_exchanges_with_rgb.tsv")
    assert len(exchanges) == 180
    for row in exchanges.itertuples():
        a = points.loc[(row.pool, row.method_a, row.budget_percent)]
        b = points.loc[(row.pool, row.method_b, row.budget_percent)]
        assert (a.hits, a.u2_hit, b.hits, b.u2_hit) == (row.hits_a, row.units_a, row.hits_b, row.units_b)
        du, dh = int(b.u2_hit - a.u2_hit), int(b.hits - a.hits)
        if du == 0:
            assert row.exchange_type == "equal_units" and row.extra_units == 0
        else:
            h = dh if du > 0 else -dh
            kind = "tradeoff_hits_forgone" if h < 0 else ("joint_gain" if h > 0 else "zero_cost_unit_gain")
            assert row.exchange_type == kind and row.extra_units == abs(du)
            assert row.higher_coverage_method == (row.method_b if du > 0 else row.method_a)
            np.testing.assert_allclose([row.hits_forgone_per_extra_unit, row.hits_gained_per_extra_unit],
                                       [max(-h, 0) / abs(du), max(h, 0) / abs(du)], atol=1e-12)
    original = ["Water", "B3 raw", "B3 smoothed", "Water + Lab"]
    expanded = original + ["RGB", "Water + RGB"]
    sets = {"primary_four": original, "six_with_rgb": expanded,
            "seven_with_rgb_and_lstar": expanded + ["Water + L*"]}
    rank = table("r02_rank_agreement_with_rgb.tsv")
    assert len(rank) == 144
    for row in rank.itertuples():
        counts = dict(concordant=0, discordant=0, tied_x_only=0, tied_y_only=0, tied_both=0)
        for first, second in combinations(sets[row.method_set], 2):
            a, b = (points.loc[(row.pool, m, row.budget_percent)] for m in (first, second))
            x, y = (a[t] - b[t] for t in (row.metric_x, row.metric_y))
            if abs(x) <= 1e-12:
                key = "tied_both" if abs(y) <= 1e-12 else "tied_x_only"
            elif abs(y) <= 1e-12:
                key = "tied_y_only"
            else:
                key = "concordant" if x * y > 0 else "discordant"
            counts[key] += 1
        assert all(getattr(row, key) == n for key, n in counts.items()) and row.pairs == sum(counts.values())
        c, d = counts["concordant"], counts["discordant"]
        divisor = math.sqrt((c + d + counts["tied_x_only"]) * (c + d + counts["tied_y_only"]))
        np.testing.assert_allclose((c - d) / divisor if divisor else np.nan, row.kendall_tau_b, atol=1e-12)
    ranges = table("r02_seed_range_summary.tsv")
    assert len(ranges) == 24
    for row in ranges.itertuples():
        ensemble = points.loc[(row.pool, row.method, row.budget_percent)]
        seed_rows = points.loc[[(row.pool, f"{row.method} (s{s})", row.budget_percent) for s in SEEDS]]
        for stem, metric in [("hits", "hits"), ("u2", "u2_hit"), ("partial", "partial_hits"),
                             ("total", "total_flood_hits"), ("ap", "ap_full")]:
            vals = [ensemble[metric], seed_rows[metric].min(), seed_rows[metric].max()]
            ref = [getattr(row, col) for col in (f"ens_{stem}", f"seed_{stem}_min", f"seed_{stem}_max")]
            np.testing.assert_allclose(np.round(vals, 6), ref, atol=1e-12, rtol=0)
    return exchanges


def main():
    data, fold, lock = read_frozen_inputs()
    check_smoothing(data, lock["smoothing"])
    check_queues(candidate_pools(data, fold), lock, fold)
    labels = table("reference_labels.tsv.gz")
    data = data.merge(labels, on="seg_id", validate="one_to_one")
    assert len(data) == len(labels) == 30124
    records = json.loads((HERE / "train_12weights_summary.json").read_text())["weights"]
    for rec in records:
        train = data[data.ortho.isin(fold["folds"][rec["fold"]]["training_image_names"])]
        positives = int(train.label.sum())
        assert rec["train_pos"] == positives
        assert math.isclose(rec["pos_w"], min(3.5, max(1, (len(train) - positives) / positives)))
    crop = table("r02_25orthos_crop_audit.tsv").set_index("ortho", verify_integrity=True).sort_index()
    assert len(crop) == 25
    np.testing.assert_array_equal(crop.n_segs, data.groupby("ortho").size())
    np.testing.assert_array_equal(crop.vfrac_eq0, (data.lab20_vfrac == 0).groupby(data.ortho).sum())
    points = check_points(candidate_pools(data, fold))
    exchanges = check_decisions(points)
    print("Verified 30,124 segments, 25 images, four folds and 12 training records.")
    print("Verified nine smoothed score columns, 48 full orders and 96 inspection lists.")
    print("Verified 84 main results, 72 individual-seed results, 24 seed ranges and 504 image allocations.")
    print("Verified 144 rank-agreement rows and 180 pairwise coverage comparisons.")
    print(exchanges.groupby(["budget_percent", "exchange_type"]).size().unstack(fill_value=0).to_string())
    print(points.loc[("Official-12", ["Water", "RGB", "Water + RGB"], 5), ["hits", "u2_hit", "ap_full"]].to_string())


if __name__ == "__main__":
    main()
