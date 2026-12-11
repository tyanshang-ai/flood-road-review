"""Reproduce zero-valid-pixel window counts and a train-fold imputation diagnostic."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent
sys.path.insert(0, str(TABLES / "official_replay"))
from check_frozen_scores import logit, smooth

FEATURES = ["water", "L", "a", "b"]
COLORS = FEATURES[1:]
RAW = ["seg_id", "road_line", "seg_idx", "WaterBuf_blend", "lab20_L", "lab20_a", "lab20_b", "lab20_vfrac"]
SOURCE = HERE / "four_hurricane_window_features.tsv.gz"


def collect(project):
    probe = project / "road_budget_joint_probe"
    sources = sorted((probe / "round6_target_color_fullpool/ortho_data").glob("*/color_features_nolabel.csv"))
    sources += sorted((probe / "round8_harvey_frozen_verify/ortho_data").glob("*/harvey_features_nolabel.csv"))
    rows = pd.concat([pd.read_csv(p, usecols=RAW, float_precision="round_trip") for p in sources])
    assert len(sources) == 13 and rows.seg_id.nunique() == len(rows) == 14184
    tsv = rows[RAW].sort_values("seg_id").to_csv(index=False, sep="\t", lineterminator="\n")
    SOURCE.write_bytes(gzip.compress(tsv.encode(), compresslevel=9, mtime=0))


def select(frame, score):
    slots = (len(frame) + 19) // 20
    return frame.assign(q_score=score).sort_values(["q_score", "seg_id"], ascending=[False, True]).head(slots)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh-from", type=Path, help="Re-export hurricane scalar features from a complete project.")
    p.add_argument("--out", type=Path, default=HERE / "recomputed")
    args = p.parse_args()
    if args.refresh_from:
        collect(args.refresh_from)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = pd.read_table(TABLES / "paired_bootstrap/four_hurricane_full_scores.tsv.gz", float_precision="round_trip")
    src = pd.read_table(SOURCE, float_precision="round_trip")
    dev = dev.merge(src, validate="one_to_one", on="seg_id")
    assert len(dev) == len(src) == 14184
    official = pd.read_csv(TABLES / "official_replay/frozen_scores.csv.gz", float_precision="round_trip")
    official = official.merge(pd.read_table(TABLES / "official_replay/reference_labels.tsv.gz"), on="seg_id", validate="one_to_one")
    official["event"] = "Official full"
    official.rename(columns={"score_water_plus_lab":"score_water_lab", "score_b3_smooth":"score_b3_smoothed",
                             "score_water_plus_lightness":"score_water_lstar"}, inplace=True)
    assert len(official) == 15940
    df = pd.concat([dev, official], ignore_index=True)
    df["water"] = logit(df.WaterBuf_blend)
    df["L"], df["a"], df["b"] = df.lab20_L / 2.55, df.lab20_a - 128, df.lab20_b - 128
    df["empty"] = df.lab20_vfrac == 0
    assert (df.loc[df["empty"], ["lab20_L", "lab20_a", "lab20_b"]] == 0).all().all()
    cfg = json.loads((TABLES / "official_replay/r1_freeze_inputs.json").read_text())
    folds = json.loads((TABLES / "official_replay/frozen_six_for_harvey.json").read_text())["training_orthos"]
    res, empty_ids, fold_stats, archive_counts = [], [], [], []
    for event, group in df.groupby("event", sort=False):
        test = group.reset_index(drop=True).copy()
        tr = dev.loc[dev.ortho.isin(folds) & dev.event.ne(event), "seg_id"]
        train = df.loc[df.seg_id.isin(tr)].sort_values("seg_id").copy()
        assert set(train.seg_id).isdisjoint(set(test.seg_id))
        mu = train.loc[~train["empty"], COLORS].mean()
        fold_stats.append(dict(event=event, train_n=len(train), train_valid=int((~train["empty"]).sum()),
                               **{f"valid_mean_{k}": mu[k] for k in COLORS}))
        fixed = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        fixed.fit(train[FEATURES], train.label)
        test["rebuilt_raw"] = fixed.decision_function(test[FEATURES])
        test_mean = test[FEATURES].copy()
        test_mean.loc[test["empty"], COLORS] = mu.to_numpy()
        test["fixed_raw"] = fixed.decision_function(test_mean)
        train_mean = train[FEATURES].copy()
        train_mean.loc[train["empty"], COLORS] = mu.to_numpy()
        refit = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        refit.fit(train_mean, train.label)
        test["refit_raw"] = refit.decision_function(test_mean)
        scores = smooth(test, ["rebuilt_raw", "fixed_raw", "refit_raw"], cfg["smoothing"])
        baseline = select(test, test.score_water_lab)
        assert list(baseline.seg_id) == list(select(test, scores[:,0]).seg_id)
        np.testing.assert_allclose(scores[:,0], test.score_water_lab, atol=1e-8, rtol=0)
        rules = {"archived_zero": test.score_water_lab, "mean_fixed_coefficients": scores[:,1],
                 "mean_refit": scores[:,2]}
        empty_rows = test.loc[test["empty"], ["event","ortho","seg_id","u2_edge_id","label","maj_lbl"]].copy()
        for method, column in [("Water","score_water"), ("B3 raw","score_b3_raw"), ("B3 smoothed","score_b3_smoothed"),
                               ("Water + Lab","score_water_lab"), ("Water + L*","score_water_lstar")]:
            top = select(test, test[column])
            selected_empty = top[top["empty"]]
            archive_counts.append(dict(event=event, method=method, slots=len(top), empty_n=int(test["empty"].sum()),
                                       empty_pos=int(test.loc[test["empty"],"label"].sum()), empty_at_5pct=len(selected_empty),
                                       positive_empty_at_5pct=int(selected_empty.label.sum())))
            empty_rows[column + "_top5"] = empty_rows.seg_id.isin(top.seg_id).astype(int)
        for rule, score in rules.items():
            selected = select(test, score)
            pos = selected[selected.label.eq(1)]
            emp = selected[selected["empty"]]
            empty_rows[rule + "_top5"] = empty_rows.seg_id.isin(selected.seg_id).astype(int)
            res.append(dict(event=event, rule=rule, n=len(test), slots=len(selected), empty_n=int(test["empty"].sum()),
                empty_positive=int(test.loc[test["empty"],"label"].sum()), empty_selected=len(emp),
                empty_positive_selected=int(emp.label.sum()), hits=len(pos), flooded_units=pos.u2_edge_id.nunique(),
                partial=int(pos.maj_lbl.eq("Partial Flooding").sum()), total=int(pos.maj_lbl.eq("Total Flooding").sum()),
                ap_full=average_precision_score(test.label,score),
                replacements_vs_archive=len(set(selected.seg_id)-set(baseline.seg_id))))
        empty_ids.append(empty_rows)
    for name, data in [("missing_window_sensitivity",pd.DataFrame(res)),("empty_segments",pd.concat(empty_ids)),
                       ("training_valid_color_means",pd.DataFrame(fold_stats)), ("archived_empty_by_method",pd.DataFrame(archive_counts))]:
        data.to_csv(args.out / (name + ".tsv"), sep="\t",index=False,float_format="%.9f",lineterminator="\n")


if __name__ == "__main__":
    main()
