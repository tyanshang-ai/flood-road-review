#!/usr/bin/env python3
"""Recompute the archived within-orthomosaic paired road-unit bootstrap."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_BOOT = 5000
BOOT_SEEDS = {
    "Laura": 202612031,
    "Ida": 202612032,
    "Ian": 202612033,
    "Harvey": 202612034,
    "Official-12": 202612035,
    "Official-12 (no Steinhatchee)": 202612036,
}

NEW_SCORE_SPECS = [
    ("RGB", "score_rgb_ens", "ensemble_mean"),
    ("Water + RGB", "score_water_plus_rgb_ens", "ensemble_mean"),
    ("RGB (s42)", "score_rgb_s42", "seed_42"),
    ("Water + RGB (s42)", "score_water_plus_rgb_s42", "seed_42"),
    ("RGB (s43)", "score_rgb_s43", "seed_43"),
    ("Water + RGB (s43)", "score_water_plus_rgb_s43", "seed_43"),
    ("RGB (s44)", "score_rgb_s44", "seed_44"),
    ("Water + RGB (s44)", "score_water_plus_rgb_s44", "seed_44"),
]

def fast_weighted_ap(
    gid: np.ndarray,
    n_groups: int,
    w_elig: np.ndarray,
    w_pos: np.ndarray,
) -> float:
    """Exact tie-aware AP identical to sklearn average_precision_score on expanded copies."""
    tot_pos = float(w_pos.sum())
    if tot_pos <= 0.0:
        return float("nan")
    tp_g = np.bincount(gid, weights=w_pos, minlength=n_groups)
    tot_g = np.bincount(gid, weights=w_elig, minlength=n_groups)
    cum_tp = np.cumsum(tp_g)
    cum_tot = np.cumsum(tot_g)
    nz = tp_g > 0.0
    return float(np.sum((tp_g[nz] / tot_pos) * (cum_tp[nz] / cum_tot[nz])))


def prepare_method_struct(
    scores: np.ndarray,
    seg_ids: np.ndarray,
    unit_idx: np.ndarray,
    is_pos: np.ndarray,
    is_p: np.ndarray,
    is_t: np.ndarray,
) -> dict:
    """Precompute exact ordering and tie-group mapping for one method on one event."""
    order = np.lexsort((seg_ids, -scores))
    # Unique descending score groups for tie-aware AP (aligned to original row index)
    uniq_neg, gid = np.unique(-scores, return_inverse=True)
    n_groups = len(uniq_neg)
    return {
        "ord_unit": unit_idx[order],
        "ord_pos": is_pos[order].astype(np.int64),
        "ord_p": is_p[order].astype(np.int64),
        "ord_t": is_t[order].astype(np.int64),
        "gid": gid,
        "n_groups": n_groups,
        "is_pos_f": is_pos.astype(np.float64),
        "is_p_f": is_p.astype(np.float64),
        "is_t_f": is_t.astype(np.float64),
        "elig_p_f": (is_p | (~is_pos)).astype(np.float64),
        "elig_t_f": (is_t | (~is_pos)).astype(np.float64),
    }


def eval_draw_fast(
    ms: dict,
    unit_counts: np.ndarray,
    seg_counts_orig: np.ndarray,
    n_total: int,
    k_list: List[int],
) -> Dict[str, float]:
    """Evaluate one draw (defined by unit_counts) for one method across budgets + APs."""
    ord_u = ms["ord_unit"]
    cnt_ord = unit_counts[ord_u]
    cs = np.cumsum(cnt_ord)
    assert int(cs[-1]) == n_total

    out: Dict[str, float] = {}
    for pct, k in zip((5, 10), k_list):
        cut = int(np.searchsorted(cs, k, side="left"))
        prev = int(cs[cut - 1]) if cut > 0 else 0
        rem = k - prev  # 1 <= rem <= cnt_ord[cut]

        # Exact hits, P hits, T hits
        if cut > 0:
            c_full = cnt_ord[:cut]
            p_hits = int(np.dot(c_full, ms["ord_p"][:cut]))
            t_hits = int(np.dot(c_full, ms["ord_t"][:cut]))
            hits = int(np.dot(c_full, ms["ord_pos"][:cut]))
        else:
            p_hits = t_hits = hits = 0

        if ms["ord_pos"][cut]:
            hits += rem
            if ms["ord_p"][cut]:
                p_hits += rem
            elif ms["ord_t"][cut]:
                t_hits += rem
        assert hits == p_hits + t_hits

        # Exact copy-level discovered road units:
        # Any unit u having at least one positive segment in order[:cut] has ALL unit_counts[u] copies hit.
        # If cut itself is positive and belongs to unit u_cut not hit in order[:cut], it adds exactly rem copies.
        if cut > 0:
            pos_mask = (ms["ord_pos"][:cut] == 1) & (cnt_ord[:cut] > 0)
            hit_units = np.unique(ord_u[:cut][pos_mask])
            units_found = int(unit_counts[hit_units].sum())
        else:
            hit_units = np.empty(0, dtype=np.int64)
            units_found = 0

        if ms["ord_pos"][cut]:
            u_cut = int(ord_u[cut])
            if not np.any(hit_units == u_cut):
                units_found += rem

        assert units_found <= hits
        out[f"hits_{pct}"] = hits
        out[f"units_{pct}"] = units_found
        out[f"p_hits_{pct}"] = p_hits
        out[f"t_hits_{pct}"] = t_hits

    # Tie-aware APs (full pool, partial vs nonflood, total vs nonflood)
    out["ap_full"] = fast_weighted_ap(
        ms["gid"], ms["n_groups"], seg_counts_orig, seg_counts_orig * ms["is_pos_f"]
    )
    out["ap_partial"] = fast_weighted_ap(
        ms["gid"], ms["n_groups"], seg_counts_orig * ms["elig_p_f"], seg_counts_orig * ms["is_p_f"]
    )
    out["ap_total"] = fast_weighted_ap(
        ms["gid"], ms["n_groups"], seg_counts_orig * ms["elig_t_f"], seg_counts_orig * ms["is_t_f"]
    )
    return out


def run_paired_bootstrap_for_pool(
    pname: str,
    pdf: pd.DataFrame,
    method_cols: List[Tuple[str, str]],
    seed: int,
) -> pd.DataFrame:
    """Exact within-image U2 road-unit paired bootstrap (5,000 draws) vs Water AND vs Water + Lab."""
    pdf = pdf.sort_values(["ortho", "u2_edge_id", "seg_id"]).reset_index(drop=True)
    # Build integer unit index per (ortho, u2_edge_id)
    ukey = pdf["ortho"].astype(str) + "||" + pdf["u2_edge_id"].astype(str)
    uniq_u, u_idx = np.unique(ukey.to_numpy(), return_inverse=True)
    n_units = len(uniq_u)
    unit_sizes = np.bincount(u_idx, minlength=n_units)

    # Units grouped by orthomosaic
    ortho_unit_arrays = []
    for _, g in pdf.groupby("ortho", sort=True):
        u_in_o = np.unique(u_idx[g.index.to_numpy()])
        ortho_unit_arrays.append(u_in_o)

    seg_ids = pdf["seg_id"].to_numpy()
    is_pos = (pdf["label"].to_numpy() == 1)
    is_p = (pdf["maj_lbl"].to_numpy() == "Partial Flooding")
    is_t = (pdf["maj_lbl"].to_numpy() == "Total Flooding")

    structs = {}
    for mlabel, scol in method_cols:
        structs[mlabel] = prepare_method_struct(
            pdf[scol].to_numpy(dtype=np.float64), seg_ids, u_idx, is_pos, is_p, is_t
        )

    # Point estimates on original data
    ones_u = np.ones(n_units, dtype=np.int64)
    ones_s = np.ones(len(pdf), dtype=np.float64)
    k_orig = [math.ceil(0.05 * len(pdf)), math.ceil(0.10 * len(pdf))]
    pt = {m: eval_draw_fast(structs[m], ones_u, ones_s, len(pdf), k_orig) for m, _ in method_cols}

    # Draw 5,000 paired samples
    rng = np.random.default_rng(seed)
    metrics = [
        ("hits_5", 5, "hits"), ("units_5", 5, "units_hit"), ("p_hits_5", 5, "partial_hits"), ("t_hits_5", 5, "total_flood_hits"),
        ("hits_10", 10, "hits"), ("units_10", 10, "units_hit"), ("p_hits_10", 10, "partial_hits"), ("t_hits_10", 10, "total_flood_hits"),
        ("ap_full", 5, "ap_full"), ("ap_partial", 5, "ap_partial_vs_nonflood"), ("ap_total", 5, "ap_total_vs_nonflood"),
    ]
    targets = [m for m, _ in method_cols if m not in ("Water", "Water + Lab")]
    baselines = ["Water", "Water + Lab"]

    diffs: Dict[Tuple[str, str, str], np.ndarray] = {
        (t, b, mk): np.empty(N_BOOT, dtype=np.float64)
        for t in targets for b in baselines for mk, _, _ in metrics
    }

    for draw_i in range(N_BOOT):
        drawn_chunks = [u_arr[rng.integers(0, len(u_arr), size=len(u_arr))] for u_arr in ortho_unit_arrays]
        drawn = np.concatenate(drawn_chunks)
        ucnt = np.bincount(drawn, minlength=n_units)
        scnt = ucnt[u_idx].astype(np.float64)
        n_b = int(np.dot(ucnt, unit_sizes))
        k_b = [math.ceil(0.05 * n_b), math.ceil(0.10 * n_b)]

        res_b = {m: eval_draw_fast(structs[m], ucnt, scnt, n_b, k_b) for m, _ in method_cols}
        for t in targets:
            rt = res_b[t]
            for b in baselines:
                rb = res_b[b]
                for mk, _, _ in metrics:
                    diffs[(t, b, mk)][draw_i] = rt[mk] - rb[mk]

    rows = []
    for t in targets:
        for b in baselines:
            for mk, pct, mname in metrics:
                arr = diffs[(t, b, mk)]
                valid = arr[np.isfinite(arr)]
                pdiff = float(pt[t][mk] - pt[b][mk])
                rows.append({
                    "pool": pname,
                    "budget_percent": pct,
                    "method": t,
                    "baseline": b,
                    "comparison": f"{t} - {b}",
                    "metric": mname,
                    "method_point": float(pt[t][mk]),
                    "baseline_point": float(pt[b][mk]),
                    "point_diff": pdiff,
                    "boot_median_diff": float(np.median(valid)) if len(valid) else float("nan"),
                    "ci_low_2p5": float(np.percentile(valid, 2.5)) if len(valid) else float("nan"),
                    "ci_high_97p5": float(np.percentile(valid, 97.5)) if len(valid) else float("nan"),
                    "n_valid_draws": int(len(valid)),
                    "missing_rate": float(1.0 - len(valid) / N_BOOT),
                })
    return pd.DataFrame(rows)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=list(BOOT_SEEDS), help="check one pool (default: all six)")
    args = parser.parse_args()
    scores = pd.read_csv(HERE / "r02_locked_scores_nolabel.csv.gz")
    labels = pd.read_csv(HERE / "reference_labels.tsv.gz", sep="\t")
    frame = scores.merge(labels, on="seg_id", validate="one_to_one")
    assert len(frame) == len(scores) == len(labels) == 30124
    method_cols = [("Water", "score_water"), ("Water + Lab", "score_water_plus_lab")]
    method_cols.extend((name, column) for name, column, _ in NEW_SCORE_SPECS)
    checks = pd.read_csv(HERE / "r02_paired_bootstrap_vs_water_and_lab.tsv", sep="\t")
    excluded = json.loads((HERE / "R02_fold_manifest.json").read_text())["official_sensitivity"]["exclude_ortho"]
    for pool in [args.pool] if args.pool else BOOT_SEEDS:
        if pool == "Official-12 (no Steinhatchee)":
            sub = frame[(frame.pool == "Official-12") & (frame.ortho != excluded)]
        else:
            sub = frame[frame.pool == pool]
        got = run_paired_bootstrap_for_pool(pool, sub, method_cols, BOOT_SEEDS[pool])
        expected = checks[checks.pool == pool].reset_index(drop=True)
        assert len(got) == len(expected) == 176
        pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-12, atol=1e-12)
        print(f"{pool}: verified {len(got)} interval rows from {N_BOOT} paired draws.", flush=True)


if __name__ == "__main__":
    main()
