"""Recreate five frozen scores and compare archived/metric water features with matched smoothing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from reproduce_official import HERE, METHODS, read_inputs, require_inputs


def logit(value):
    p = np.clip(value, 1e-6, 1 - 1e-6)
    return np.log(p / (1-p))


def linear(features, model):
    return (features - model["mean"]) / model["scale"] @ model["coef"] + model["intercept"]


def smooth(frame, columns, settings):
    raw = frame[columns].to_numpy()
    scores = raw.copy()
    delta = settings["decay"]
    alpha = settings["alpha"]
    k = settings["max_k"]
    for _, group in frame.groupby(["ortho","road_line"], sort=False):
        pos = group.index.to_numpy()
        seq = group.seg_idx.to_numpy()
        distance = abs(seq[:, None] - seq[None, :])
        w = np.where((distance > 0) & (distance <= k), delta**distance, 0)
        have = w.sum(axis=1) > 0
        if have.any():
            avg = (w[have] @ raw[pos]) / w[have].sum(axis=1)[:,None]
            scores[pos[have]] = raw[pos[have]] * (1-alpha) + alpha * avg
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-comparison", action="store_true")
    args = parser.parse_args()
    require_inputs("archived_water_scores.tsv.gz")
    if not args.save_comparison:
        require_inputs("posthoc_water_extractor_and_smoothing.tsv")
    manifest, data = read_inputs()
    old = pd.read_table(HERE / "archived_water_scores.tsv.gz", float_precision="round_trip")
    assert set(old.seg_id) == set(data.seg_id)
    d = data.merge(old, on="seg_id", validate="one_to_one")
    config = json.loads((HERE / "r1_freeze_inputs.json").read_text())
    d["raw_water_logit"] = logit(d.WaterBuf_blend)
    d["archive_water_logit"] = logit(d.archived_WaterBuf_blend)
    d["raw_b3_logit"] = logit(d.B3)
    d["L"] = d.lab20_L / 2.55
    d["a"] = d.lab20_a - 128
    d["b"] = d.lab20_b - 128
    d["raw_lab"] = linear(d[["raw_water_logit","L","a","b"]].to_numpy(), config["water_plus_lab"])
    d["raw_lightness"] = linear(d[["raw_water_logit","L"]].to_numpy(), config["water_plus_lightness"])
    columns = ["raw_water_logit","raw_b3_logit","raw_lab","raw_lightness","archive_water_logit"]
    reconstructed = smooth(d, columns, config["smoothing"])
    for i, name in enumerate(["Water","B3 smoothed","Water + Lab","Water + L*"]):
        np.testing.assert_allclose(reconstructed[:,i], d[METHODS[name]], atol=1e-12, rtol=0)
    assert np.array_equal(d.B3, d.score_b3_raw)
    d["archived_plus_smoothing"] = reconstructed[:, -1]
    checks = []
    for pool, p in [("full_pool",d), ("drop_dominant",d[d.ortho!=manifest["excluded_dominant_ortho"]])]:
        for origin, smoothed, col in [("archived", False, "archived_WaterBuf_blend"),
                                      ("archived", True, "archived_plus_smoothing"),
                                      ("explicit_0p20m", False, "WaterBuf_blend"),
                                      ("explicit_0p20m", True, "score_water")]:
            order = p.sort_values([col,"seg_id"], ascending=[False,True])
            for pct in [5,10]:
                k = (len(p)*pct+99)//100
                top = order.iloc[:k]
                pos = top[top.label.eq(1)]
                checks.append([pool,origin,smoothed,pct,k,len(pos),pos.u2_edge_id.nunique(),
                               average_precision_score(p.label,p[col])])
    results = pd.DataFrame(checks,columns=["pool","feature_source","road_smoothed","budget_percent","slots",
                                           "hits","u2_hit","ap_full"])
    output = HERE / "posthoc_water_extractor_and_smoothing.tsv"
    if args.save_comparison:
        results.to_csv(output, sep="\t", index=False, float_format="%.9f")
    else:
        pd.testing.assert_frame_equal(results, pd.read_table(output), atol=5.1e-10, rtol=0)
    print(results.to_string(index=False))
    print("All five score vectors match the frozen model recipe to 1e-12.")


if __name__ == "__main__":
    main()
