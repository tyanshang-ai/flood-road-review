"""Reproduce the four flood-road bootstrap result tables from distributed segment scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score


DATA_DIR = Path(__file__).resolve().parent
N_BOOT = 5000
EVENT_SEEDS = {
    "Laura": 202612031,
    "Ida": 202612032,
    "Ian": 202612033,
    "Harvey": 202612034,
}
METHODS = ["Water", "B3 raw", "B3 smoothed", "Water + Lab", "Water + L*"]
COMPARE_METHODS = ["Water + Lab", "B3 raw", "B3 smoothed", "Water + L*"]
BUDGETS = [(5, 0.05), (10, 0.10)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence_stage(event_short: str, method: str) -> str:
    if event_short != "Harvey":
        return "development_event_held_out"
    return "post_hoc_source_fit" if method == "Water + L*" else "frozen_historical"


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
    is_neg = (~is_pos).astype(np.float64)
    return {
        "scores": scores,
        "order": order,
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
        "is_neg_f": is_neg,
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


def eval_draw_bruteforce(
    df: pd.DataFrame,
    scores: np.ndarray,
    drawn_units: np.ndarray,
    unit_to_rows: List[np.ndarray],
) -> Dict[str, float]:
    """Explicit copy-expanded brute-force evaluator using lexsort + sklearn AP (for cross-check)."""
    row_chunks = []
    copy_chunks = []
    for copy_id, u in enumerate(drawn_units):
        r = unit_to_rows[int(u)]
        row_chunks.append(r)
        copy_chunks.append(np.full(len(r), copy_id, dtype=np.int64))
    rows = np.concatenate(row_chunks)
    copies = np.concatenate(copy_chunks)
    sc = scores[rows]
    sids = df["seg_id"].to_numpy()[rows]
    lbl = df["label"].to_numpy()[rows]
    maj = df["maj_lbl"].to_numpy()[rows]

    order = np.lexsort((copies, sids, -sc))
    n_tot = len(rows)
    out: Dict[str, float] = {}
    for pct, q in BUDGETS:
        k = math.ceil(q * n_tot)
        idx = order[:k]
        l_k = lbl[idx]
        m_k = maj[idx]
        c_k = copies[idx]
        hits = int(l_k.sum())
        p_hits = int((m_k == "Partial Flooding").sum())
        t_hits = int((m_k == "Total Flooding").sum())
        units = int(len(np.unique(c_k[l_k == 1])))
        assert hits == p_hits + t_hits
        out[f"hits_{pct}"] = hits
        out[f"units_{pct}"] = units
        out[f"p_hits_{pct}"] = p_hits
        out[f"t_hits_{pct}"] = t_hits

    out["ap_full"] = float(average_precision_score(lbl, sc)) if lbl.sum() > 0 else float("nan")
    mp = (maj == "Partial Flooding") | (lbl == 0)
    yp = (maj[mp] == "Partial Flooding").astype(int)
    out["ap_partial"] = float(average_precision_score(yp, sc[mp])) if yp.sum() > 0 else float("nan")
    mt = (maj == "Total Flooding") | (lbl == 0)
    yt = (maj[mt] == "Total Flooding").astype(int)
    out["ap_total"] = float(average_precision_score(yt, sc[mt])) if yt.sum() > 0 else float("nan")
    return out


def run_synthetic_repeated_unit_test() -> dict:
    """Tiny deterministic unit test checking repeated-unit copy counting & boundary tie splitting."""
    # 3 road units:
    #   U0: 2 segments, both Partial Flooding, scores 0.90 and 0.80
    #   U1: 2 segments, both Total Flooding, scores 0.80 and 0.70 (tie at 0.80 with U0's second seg)
    #   U2: 16 dry segments, scores 0.10..0.25 (so N=20 -> 5% K=1, 10% K=2)
    # Draw U0 TWICE (copy 0 and copy 1), U1 once (copy 2), U2 once (copy 3) -> N_b = 22, K5 = 2, K10 = 3.
    # Top-2 (K5=2): both copies of (U0, S0, score=0.90) -> hits=2, units=2 (copy 0 and copy 1!), P=2, T=0.
    # Top-3 (K10=3): both copies of (U0, S0, 0.90) + copy 0 of (U0, S1, 0.80) [splits U0's two copies at K=3!]
    #                -> hits=3, units=2 (copy 0 already hit by S0, so S1 adds 0 new units!), P=3, T=0.
    # Also test boundary split where a newly hit unit is split at K:
    # Make U0's S0 dry (0.95) and S1 Partial (0.80) -> draw U0 twice + U2 once -> N=20, K5=1 (dry), K10=2 (2 dry);
    # with K=3 (15%), copy 0 of (U0, S1) enters -> hits=1, units=1 (NOT 2!).
    rows = [
        ("O|A|S0", 0, 1, "Partial Flooding", 0.90),
        ("O|A|S1", 0, 1, "Partial Flooding", 0.80),
        ("O|B|S0", 1, 1, "Total Flooding", 0.80),
        ("O|B|S1", 1, 1, "Total Flooding", 0.70),
    ] + [(f"O|C|S{i}", 2, 0, "Road Line", 0.10 + 0.005 * i) for i in range(16)]
    df = pd.DataFrame(rows, columns=["seg_id", "u_idx", "label", "maj_lbl", "score"])
    unit_to_rows = [df.index[df["u_idx"] == u].to_numpy() for u in range(3)]
    drawn = np.array([0, 0, 1, 2], dtype=np.int64)
    ucnt = np.bincount(drawn, minlength=3)
    scnt = ucnt[df["u_idx"].to_numpy()].astype(np.float64)
    ms = prepare_method_struct(
        df["score"].to_numpy(),
        df["seg_id"].to_numpy(),
        df["u_idx"].to_numpy(),
        df["label"].to_numpy() == 1,
        df["maj_lbl"].to_numpy() == "Partial Flooding",
        df["maj_lbl"].to_numpy() == "Total Flooding",
    )
    n_b = int(scnt.sum())  # 22
    fast_res = eval_draw_fast(ms, ucnt, scnt, n_b, [math.ceil(0.05 * n_b), math.ceil(0.10 * n_b)])
    bf_res = eval_draw_bruteforce(df, df["score"].to_numpy(), drawn, unit_to_rows)
    for k in fast_res:
        if k.startswith("ap"):
            assert abs(fast_res[k] - bf_res[k]) < 1e-12, f"Synthetic AP diff {k}: {fast_res[k]} vs {bf_res[k]}"
        else:
            assert fast_res[k] == bf_res[k], f"Synthetic count diff {k}: {fast_res[k]} vs {bf_res[k]}"
    assert fast_res["hits_5"] == 2 and fast_res["units_5"] == 2
    assert fast_res["hits_10"] == 3 and fast_res["units_10"] == 2

    # Case 2: boundary cuts a newly-hit repeated unit in half (rem = 1 out of 2 copies)
    rows2 = [
        ("O|A|S0", 0, 0, "Road Line", 0.95),
        ("O|A|S1", 0, 1, "Partial Flooding", 0.80),
    ] + [(f"O|C|S{i}", 1, 0, "Road Line", 0.10 + 0.005 * i) for i in range(19)]
    df2 = pd.DataFrame(rows2, columns=["seg_id", "u_idx", "label", "maj_lbl", "score"])
    u2r = [df2.index[df2["u_idx"] == u].to_numpy() for u in range(2)]
    drawn2 = np.array([0, 0, 1], dtype=np.int64)  # N_b = 23 -> K5 = 2 (both dry S0), K10 = 3 (1 copy of S1!)
    ucnt2 = np.bincount(drawn2, minlength=2)
    scnt2 = ucnt2[df2["u_idx"].to_numpy()].astype(np.float64)
    ms2 = prepare_method_struct(
        df2["score"].to_numpy(),
        df2["seg_id"].to_numpy(),
        df2["u_idx"].to_numpy(),
        df2["label"].to_numpy() == 1,
        df2["maj_lbl"].to_numpy() == "Partial Flooding",
        df2["maj_lbl"].to_numpy() == "Total Flooding",
    )
    n_b2 = int(scnt2.sum())  # 23
    fast_res2 = eval_draw_fast(ms2, ucnt2, scnt2, n_b2, [math.ceil(0.05 * n_b2), math.ceil(0.10 * n_b2)])
    bf_res2 = eval_draw_bruteforce(df2, df2["score"].to_numpy(), drawn2, u2r)
    for k in fast_res2:
        if k.startswith("ap"):
            if math.isnan(fast_res2[k]) and math.isnan(bf_res2[k]):
                continue
            assert abs(fast_res2[k] - bf_res2[k]) < 1e-12
        else:
            assert fast_res2[k] == bf_res2[k]
    assert fast_res2["hits_5"] == 0 and fast_res2["units_5"] == 0
    assert fast_res2["hits_10"] == 1 and fast_res2["units_10"] == 1
    return {
        "case1_repeated_unit_dedup": {k: (round(v, 6) if isinstance(v, float) and not math.isnan(v) else v) for k, v in fast_res.items()},
        "case2_boundary_copy_split": {k: (round(v, 6) if isinstance(v, float) and not math.isnan(v) else v) for k, v in fast_res2.items()},
        "status": "PASSED",
    }



def load_all_events(score_file: Path) -> tuple[dict, dict]:
    score_columns = ["score_water", "score_b3_raw", "score_b3_smoothed", "score_water_lab", "score_water_lstar"]
    data = pd.read_csv(score_file, sep="\t", float_precision="round_trip", keep_default_na=False)
    if not data["seg_id"].is_unique or not np.isfinite(data[score_columns].to_numpy()).all():
        raise ValueError("All segment IDs must be unique and every score must be finite.")
    flooded = data["maj_lbl"].isin(["Partial Flooding", "Total Flooding"])
    if not np.array_equal(flooded.astype(int), data["label"]):
        raise ValueError("Binary and subtype labels disagree.")
    events_df = {}
    events_scores = {}
    for event, part in data.groupby("event", sort=True):
        name = event.removeprefix("Hurricane ")
        events_df[name] = part[["seg_id", "ortho", "u2_edge_id", "maj_lbl", "label"]].reset_index(drop=True)
        events_scores[name] = {
            method: part[column].to_numpy(dtype=np.float64)
            for method, column in zip(METHODS, score_columns)
        }
    if events_df.keys() != EVENT_SEEDS.keys():
        raise ValueError("The score file must contain all four hurricanes.")
    return events_df, events_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "recomputed")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    if out_dir == DATA_DIR:
        parser.error("Choose a different directory from the reference tables.")
    score_file = DATA_DIR / "four_hurricane_full_scores.tsv.gz"
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Running synthetic repeated-unit & boundary-split unit test...")
    synth_report = run_synthetic_repeated_unit_test()
    print("  Synthetic test PASSED:", synth_report)

    print("Step 2: Loading all 4 events (14,184 segments) and fixed scores...")
    events_df, events_scores = load_all_events(score_file)
    total_segs = sum(len(df) for df in events_df.values())
    assert total_segs == 14184, f"Expected 14184 total segments, got {total_segs}"

    point_rows = []
    diff_rows_5 = []
    diff_rows_10 = []
    single_ci_rows = []
    per_event_audit = {}

    for ev_short in ["Laura", "Ida", "Ian", "Harvey"]:
        t_ev = time.time()
        df = events_df[ev_short]
        sc_dict = events_scores[ev_short]
        n_orig = len(df)

        # Build canonical unit indexing grouped by orthomosaic
        df = df.copy()
        df["unit_key"] = df["ortho"] + "||" + df["u2_edge_id"]
        # Sort orthos deterministically, units within ortho deterministically
        ortho_unit_slices: List[Tuple[str, int, int]] = []
        unit_keys_ordered: List[str] = []
        ortho_audit = []
        cur = 0
        for ortho, g in df.groupby("ortho", sort=True):
            ukeys = sorted(g["unit_key"].unique().tolist())
            u_m = len(ukeys)
            unit_keys_ordered.extend(ukeys)
            ortho_unit_slices.append((ortho, cur, cur + u_m))
            cur += u_m
            ortho_audit.append({
                "orthomosaic": ortho,
                "n_segments": int(len(g)),
                "n_units_total": int(u_m),
                "n_units_pos": int(g[g["label"] == 1]["u2_edge_id"].nunique()),
                "n_units_partial": int(g[g["maj_lbl"] == "Partial Flooding"]["u2_edge_id"].nunique()),
                "n_units_total_flood": int(g[g["maj_lbl"] == "Total Flooding"]["u2_edge_id"].nunique()),
                "n_partial": int((g["maj_lbl"] == "Partial Flooding").sum()),
                "n_total_flood": int((g["maj_lbl"] == "Total Flooding").sum()),
            })
        n_units = len(unit_keys_ordered)
        ukey_to_idx = {uk: i for i, uk in enumerate(unit_keys_ordered)}
        unit_idx = df["unit_key"].map(ukey_to_idx).to_numpy(dtype=np.int64)
        unit_seg_len = np.bincount(unit_idx, minlength=n_units)
        unit_to_rows = [np.flatnonzero(unit_idx == u) for u in range(n_units)]

        is_pos = df["label"].to_numpy() == 1
        is_p = df["maj_lbl"].to_numpy() == "Partial Flooding"
        is_t = df["maj_lbl"].to_numpy() == "Total Flooding"
        seg_ids = df["seg_id"].to_numpy()

        denom_u2 = int(df[df["label"] == 1]["unit_key"].nunique())
        n_p_orig = int(is_p.sum())
        n_t_orig = int(is_t.sum())

        m_structs = {
            m: prepare_method_struct(sc_dict[m], seg_ids, unit_idx, is_pos, is_p, is_t)
            for m in METHODS
        }

        # Point estimates assign one copy to every unit.
        ones_u = np.ones(n_units, dtype=np.int64)
        ones_s = np.ones(n_orig, dtype=np.float64)
        k_orig = [math.ceil(0.05 * n_orig), math.ceil(0.10 * n_orig)]
        orig_res = {}
        for m in METHODS:
            res = eval_draw_fast(m_structs[m], ones_u, ones_s, n_orig, k_orig)
            orig_res[m] = res
            for pct, k_val in zip((5, 10), k_orig):
                point_rows.append({
                    "event": ev_short,
                    "evidence_stage": evidence_stage(ev_short, m),
                    "budget_percent": pct,
                    "method": m,
                    "n_eligible": n_orig,
                    "n_units_total": n_units,
                    "slots": k_val,
                    "hits": res[f"hits_{pct}"],
                    "units_hit": res[f"units_{pct}"],
                    "units_flooded_denom": denom_u2,
                    "partial_hits": res[f"p_hits_{pct}"],
                    "partial_total": n_p_orig,
                    "total_flood_hits": res[f"t_hits_{pct}"],
                    "total_flood_total": n_t_orig,
                    "ap_full": res["ap_full"],
                    "ap_partial_vs_nonflood": res["ap_partial"],
                    "ap_total_vs_nonflood": res["ap_total"],
                })

        # Step 3b: Paired 5,000-draw road-unit bootstrap (stratified within each orthomosaic)
        rng = np.random.default_rng(EVENT_SEEDS[ev_short])
        metrics_keys = [
            "hits_5", "units_5", "p_hits_5", "t_hits_5",
            "hits_10", "units_10", "p_hits_10", "t_hits_10",
            "ap_full", "ap_partial", "ap_total",
        ]
        boot = {m: {k: np.empty(N_BOOT, dtype=np.float64) for k in metrics_keys} for m in METHODS}
        draw_n = np.empty(N_BOOT, dtype=np.int64)
        draw_pos = np.empty(N_BOOT, dtype=np.int64)
        draw_p = np.empty(N_BOOT, dtype=np.int64)
        draw_t = np.empty(N_BOOT, dtype=np.int64)

        unit_pos_cnt = np.bincount(unit_idx, weights=is_pos.astype(np.int64), minlength=n_units).astype(np.int64)
        unit_p_cnt = np.bincount(unit_idx, weights=is_p.astype(np.int64), minlength=n_units).astype(np.int64)
        unit_t_cnt = np.bincount(unit_idx, weights=is_t.astype(np.int64), minlength=n_units).astype(np.int64)

        bf_checks_done = 0
        bf_max_ap_err = 0.0
        check_indices = {0, 1, 2, 1234, 4999}

        for b in range(N_BOOT):
            drawn_parts = [
                rng.integers(lo, hi, size=hi - lo, dtype=np.int64)
                for (_, lo, hi) in ortho_unit_slices
            ]
            drawn = np.concatenate(drawn_parts)
            ucnt = np.bincount(drawn, minlength=n_units)
            n_b = int(np.dot(ucnt, unit_seg_len))
            draw_n[b] = n_b
            draw_pos[b] = int(np.dot(ucnt, unit_pos_cnt))
            draw_p[b] = int(np.dot(ucnt, unit_p_cnt))
            draw_t[b] = int(np.dot(ucnt, unit_t_cnt))
            k_b = [math.ceil(0.05 * n_b), math.ceil(0.10 * n_b)]
            scnt = ucnt[unit_idx].astype(np.float64)

            for m in METHODS:
                res = eval_draw_fast(m_structs[m], ucnt, scnt, n_b, k_b)
                for k in metrics_keys:
                    boot[m][k][b] = res[k]

                if b in check_indices:
                    bf = eval_draw_bruteforce(df, sc_dict[m], drawn, unit_to_rows)
                    for k in metrics_keys:
                        if k.startswith("ap"):
                            if math.isnan(res[k]) and math.isnan(bf[k]):
                                continue
                            err = abs(res[k] - bf[k])
                            bf_max_ap_err = max(bf_max_ap_err, err)
                            assert err < 1e-12, f"Bruteforce AP mismatch {ev_short} b={b} {m} {k}: {err}"
                        else:
                            assert res[k] == bf[k], f"Bruteforce count mismatch {ev_short} b={b} {m} {k}: {res[k]} vs {bf[k]}"
                    bf_checks_done += 1

        # Summarize single-method intervals
        for m in METHODS:
            for pct in (5, 10):
                for metric_name, bkey in [
                    ("hits", f"hits_{pct}"),
                    ("units_hit", f"units_{pct}"),
                    ("partial_hits", f"p_hits_{pct}"),
                    ("total_flood_hits", f"t_hits_{pct}"),
                    ("ap_full", "ap_full"),
                    ("ap_partial_vs_nonflood", "ap_partial"),
                    ("ap_total_vs_nonflood", "ap_total"),
                ]:
                    arr = boot[m][bkey]
                    valid = arr[~np.isnan(arr)]
                    n_val = int(len(valid))
                    p25, p50, p975 = (
                        np.percentile(valid, [2.5, 50.0, 97.5]) if n_val > 0 else (float("nan"), float("nan"), float("nan"))
                    )
                    single_ci_rows.append({
                        "event": ev_short,
                        "evidence_stage": evidence_stage(ev_short, m),
                        "budget_percent": pct,
                        "method": m,
                        "metric": metric_name,
                        "point_estimate": orig_res[m][bkey],
                        "boot_mean": float(np.mean(valid)) if n_val > 0 else float("nan"),
                        "boot_median": float(p50),
                        "ci_low_2p5": float(p25),
                        "ci_high_97p5": float(p975),
                        "n_valid_draws": n_val,
                        "n_missing_draws": N_BOOT - n_val,
                        "missing_rate": (N_BOOT - n_val) / N_BOOT,
                    })

        # Summarize paired differences vs Water
        for pct, out_list in ((5, diff_rows_5), (10, diff_rows_10)):
            for m in COMPARE_METHODS:
                is_primary = (m == "Water + Lab")
                for metric_name, bkey in [
                    ("hits", f"hits_{pct}"),
                    ("units_hit", f"units_{pct}"),
                    ("partial_hits", f"p_hits_{pct}"),
                    ("total_flood_hits", f"t_hits_{pct}"),
                    ("ap_full", "ap_full"),
                    ("ap_partial_vs_nonflood", "ap_partial"),
                    ("ap_total_vs_nonflood", "ap_total"),
                ]:
                    pt_m = orig_res[m][bkey]
                    pt_w = orig_res["Water"][bkey]
                    pt_diff = pt_m - pt_w
                    arr_m = boot[m][bkey]
                    arr_w = boot["Water"][bkey]
                    both_valid = (~np.isnan(arr_m)) & (~np.isnan(arr_w))
                    diffs = arr_m[both_valid] - arr_w[both_valid]
                    n_val = int(both_valid.sum())
                    p25, p50, p975 = (
                        np.percentile(diffs, [2.5, 50.0, 97.5]) if n_val > 0 else (float("nan"), float("nan"), float("nan"))
                    )
                    # Note when positive class can be absent
                    conditional_note = ""
                    if n_val < N_BOOT:
                        conditional_note = f"conditional_on_positive_present ({n_val}/{N_BOOT} draws)"
                    out_list.append({
                        "event": ev_short,
                        "comparison": f"{m} - Water",
                        "comparison_role": "primary" if is_primary else "supplementary",
                        "evidence_stage": evidence_stage(ev_short, m),
                        "budget_percent": pct,
                        "metric": metric_name,
                        "method_point": pt_m,
                        "water_point": pt_w,
                        "point_diff": pt_diff,
                        "boot_mean_diff": float(np.mean(diffs)) if n_val > 0 else float("nan"),
                        "boot_median_diff": float(p50),
                        "ci_low_2p5": float(p25),
                        "ci_high_97p5": float(p975),
                        "prob_diff_gt0": float(np.mean(diffs > 0)) if n_val > 0 else float("nan"),
                        "prob_diff_lt0": float(np.mean(diffs < 0)) if n_val > 0 else float("nan"),
                        "n_valid_draws": n_val,
                        "n_missing_draws": N_BOOT - n_val,
                        "missing_rate": (N_BOOT - n_val) / N_BOOT,
                        "note": conditional_note,
                    })

        per_event_audit[ev_short] = {
            "seed": EVENT_SEEDS[ev_short],
            "n_eligible_orig": n_orig,
            "n_units_total": n_units,
            "n_units_flooded": denom_u2,
            "n_partial_orig": n_p_orig,
            "n_total_flood_orig": n_t_orig,
            "draw_N_summary": {
                "min": int(draw_n.min()),
                "median": float(np.median(draw_n)),
                "max": int(draw_n.max()),
            },
            "draws_zero_any_pos": int((draw_pos == 0).sum()),
            "draws_zero_partial": int((draw_p == 0).sum()),
            "draws_zero_total_flood": int((draw_t == 0).sum()),
            "draws_zero_total_flood_rate": float((draw_t == 0).mean()),
            "bruteforce_crosschecks": bf_checks_done,
            "bruteforce_max_ap_err": bf_max_ap_err,
            "orthos": ortho_audit,
            "elapsed_sec": round(time.time() - t_ev, 2),
        }
        print(
            f"  [{ev_short:6s}] 5,000 draws done in {per_event_audit[ev_short]['elapsed_sec']}s | "
            f"zero_any={per_event_audit[ev_short]['draws_zero_any_pos']}, "
            f"zero_P={per_event_audit[ev_short]['draws_zero_partial']}, "
            f"zero_T={per_event_audit[ev_short]['draws_zero_total_flood']} "
            f"({per_event_audit[ev_short]['draws_zero_total_flood_rate']*100:.2f}%) | "
            f"bf_checks={bf_checks_done}, max_ap_err={bf_max_ap_err:.2e}"
        )

    # Write outputs
    pd.DataFrame(point_rows).to_csv(out_dir / "point_estimates_5pct_10pct.tsv", sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(diff_rows_5).to_csv(out_dir / "paired_diffs_vs_water_5pct.tsv", sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(diff_rows_10).to_csv(out_dir / "paired_diffs_vs_water_10pct.tsv", sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(single_ci_rows).to_csv(out_dir / "single_method_bootstrap_ci.tsv", sep="\t", index=False, float_format="%.6f")

    ian_theo_zero_t = (58.0 / 60.0) ** 60
    manifest = {
        "protocol": "README.md",
        "n_bootstrap_draws": N_BOOT,
        "event_seeds": EVENT_SEEDS,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "synthetic_repeated_unit_test": synth_report,
        "ian_total_flood_zero_draw_check": {
            "sanibel_units_total": 60,
            "sanibel_total_flood_units": 2,
            "sanibel_total_flood_segments_per_unit": [4, 2],
            "theoretical_zero_prob": round(ian_theo_zero_t, 6),
            "observed_zero_draws": per_event_audit["Ian"]["draws_zero_total_flood"],
            "observed_zero_rate": round(per_event_audit["Ian"]["draws_zero_total_flood_rate"], 6),
        },
        "events": per_event_audit,
        "score_file": score_file.name,
        "score_file_sha256": sha256_file(score_file),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    filenames = (
        "point_estimates_5pct_10pct.tsv", "paired_diffs_vs_water_5pct.tsv",
        "paired_diffs_vs_water_10pct.tsv", "single_method_bootstrap_ci.tsv",
    )
    for name in filenames:
        if (out_dir / name).read_bytes() != (DATA_DIR / name).read_bytes():
            raise RuntimeError(f"Recalculated table differs from the published table: {name}")
    manifest["verified_tables"] = {name: sha256_file(out_dir / name) for name in filenames}
    # The synthetic boundary test has no positive Total Flooding segment.
    # Standard JSON encodes its undefined AP as null.
    for case in synth_report.values():
        if isinstance(case, dict):
            for key, value in case.items():
                if isinstance(value, float) and math.isnan(value):
                    case[key] = None
    with (out_dir / "reproduction_audit.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    print("All four recalculated TSV files match the distributed tables byte for byte.")
    print(f"\nAll outputs written to {out_dir} in {manifest['total_elapsed_sec']}s.")


if __name__ == "__main__":
    main()
