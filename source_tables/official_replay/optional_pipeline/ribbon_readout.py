"""Read frozen water probabilities and RGB colour features from a 0.20 m road ribbon."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def extract_valid_only_column_p90(
    w_band: np.ndarray,
    valid_mask: np.ndarray,
    empty_fill: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed v2 transverse column P90 extractor (Section 8 fix, exact vectorized linear quantile).

    Computes 90th percentile STRICTLY over valid pixels per column (never fills -1 into quantile!).
    Returns (w_p90: float32[W], has_valid: bool[W]).
    """
    if w_band.shape != valid_mask.shape or w_band.ndim != 2:
        raise ValueError("w_band and valid_mask must be 2D arrays with identical shape")
    H, W = w_band.shape
    counts = valid_mask.sum(axis=0).astype(np.int64)
    has_valid = counts > 0
    w_p90 = np.full(W, float(empty_fill), dtype=np.float32)
    if not np.any(has_valid):
        return w_p90, has_valid
    # Place +inf on invalid pixels so valid pixels sort into indices [0 .. count-1]
    arr = np.where(valid_mask, w_band.astype(np.float64), np.inf)
    s = np.sort(arr, axis=0)
    cols = np.where(has_valid)[0]
    k = counts[cols]
    pos = 0.90 * (k - 1).astype(np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    frac = pos - lo
    v_lo = s[lo, cols]
    v_hi = s[hi, cols]
    w_p90[cols] = (v_lo * (1.0 - frac) + v_hi * frac).astype(np.float32)
    return w_p90, has_valid


def extract_profile_v2_and_baselines(rib: np.ndarray, wmap: np.ndarray, is_bridge: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fixed v2 extractor (Section 8 valid-pixel-only P90) + clean B1/B2/B3/WaterBuf baselines."""
    import cv2

    rib_c = rib[24:136]  # (112, 200, 3)
    w_c = wmap[24:136]   # (112, 200)
    vm = (rib_c.sum(axis=2) > 0)

    # Separate FOV nd_frac over central +-16m ribbon (cols 20:180)
    nd_frac = float((rib[:, 20:180].sum(axis=2) == 0).mean())

    rgb = rib_c.astype(np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    val = cmax
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mean_g = cv2.boxFilter(gray, -1, (7, 7))
    mean_g2 = cv2.boxFilter(gray * gray, -1, (7, 7))
    lstd = np.sqrt(np.maximum(0.0, mean_g2 - mean_g * mean_g))
    exg = 2.0 * g - r - b

    dry_asph = (sat < 0.15) & (np.abs(r - b) < 0.065) & (val > 0.30) & (val < 0.86) & (exg < 0.03) & vm
    bright_mk = (val > 0.72) & (sat < 0.16) & (lstd > 0.045) & vm
    brown_w = (r > g + 0.01) & (g > b + 0.015) & ((r - b) > 0.055) & (sat > 0.16) & (sat < 0.75) & (val > 0.14) & (val < 0.65) & (lstd < 0.055) & vm
    dark_w = (val < 0.34) & (lstd < 0.035) & (exg < 0.03) & vm
    water_hsv = brown_w | dark_w

    vm_f = vm.astype(np.float32)
    denom = np.maximum(1.0, vm_f.sum(axis=0))
    w_mean = (w_c * vm_f).sum(axis=0) / denom
    # FIXED Section 8: P90 strictly over valid pixels!
    w_p90, _ = extract_valid_only_column_p90(w_c, vm, empty_fill=0.0)
    dry_p = dry_asph.astype(np.float32).sum(axis=0) / denom
    mk_p = bright_mk.astype(np.float32).sum(axis=0) / denom
    whsv_p = water_hsv.astype(np.float32).sum(axis=0) / denom
    vf_p = vm_f.mean(axis=0)
    prof = np.stack([w_mean, w_p90, dry_p, mk_p, whsv_p, vf_p], axis=0).astype(np.float16)

    # Compute center-band baselines on central +-16m window (cols 20:180 -> center 67:93 => orig cols 87:113)
    p160 = prof[:, 20:180].astype(np.float32)
    vf = np.maximum(1e-4, p160[5])

    def zmean(ch, s0, s1):
        w = vf[s0:s1]
        return float((p160[ch, s0:s1] * w).sum() / w.sum())

    wc = zmean(0, 67, 93)       # +-2.6m road deck mean water prob (= B1 / WaterBuf_2p6m)
    wp90_c = zmean(1, 67, 93)   # +-2.6m road deck p90 water prob
    wbuf_4m = zmean(0, 60, 100) # +-4.0m road buffer mean water prob (Polushko-style buffer control!)
    dry_c = zmean(2, 67, 93)
    mk_c = zmean(3, 67, 93)
    whsv_c = zmean(4, 67, 93)
    dry_ev = min(1.0, max(0.0, 0.65 * dry_c + 0.35 * min(1.0, mk_c / 0.025)))
    b1 = float(np.clip(wc, 0.0, 1.0))
    b2 = float(np.clip(wc * (0.45 if is_bridge else 1.0), 0.0, 1.0))
    b3 = float(np.clip(wc * (1.0 - 0.85 * dry_ev * (1.0 - whsv_c)), 0.0, 1.0))
    waterbuf = float(np.clip(0.5 * wbuf_4m + 0.5 * wp90_c, 0.0, 1.0))

    feats = {
        "nd_frac": round(nd_frac, 6),
        "B1": round(b1, 6),
        "B2": round(b2, 6),
        "B3": round(b3, 6),
        "WaterBuf_mean4m": round(float(np.clip(wbuf_4m, 0.0, 1.0)), 6),
        "WaterBuf_blend": round(waterbuf, 6),
    }
    return prof, feats


def extract_5x5_cells(rib20: np.ndarray, vm20: np.ndarray, wmap20: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """将中央 50x25 像素 (rows[55:105], cols[88:113]) 切成 5x5 格（每格 10x5 = 50 px）。
    返回:
      cell_vfrac: (25,) float32
      cell_lab:   (25, 3) float32 (OpenCV 8-bit Lab 均值，仅有效非黑像素)
      cell_w:     (25,) float32 (冻结像素水概率均值，仅有效非黑像素)
      whole_lab:  (L, a, b) 整窗有效像素均值（用于与第六轮 lab20 核验）
    """
    import cv2

    rgb_c = rib20[55:105, 88:113]        # (50, 25, 3)
    vm_c = vm20[55:105, 88:113] & (rgb_c.sum(axis=2) > 0)  # (50, 25)
    w_c = wmap20[55:105, 88:113]         # (50, 25)

    lab_c = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2LAB).astype(np.float32)
    if np.any(vm_c):
        wl = lab_c[vm_c]
        whole_lab = (float(wl[:, 0].mean()), float(wl[:, 1].mean()), float(wl[:, 2].mean()))
    else:
        whole_lab = (0.0, 0.0, 0.0)

    cell_vfrac = np.zeros(25, dtype=np.float32)
    cell_lab = np.zeros((25, 3), dtype=np.float32)
    cell_w = np.zeros(25, dtype=np.float32)

    idx = 0
    for gr in range(5):
        r0, r1 = gr * 10, (gr + 1) * 10
        for gc in range(5):
            c0, c1 = gc * 5, (gc + 1) * 5
            m = vm_c[r0:r1, c0:c1]
            vf = float(m.mean())
            cell_vfrac[idx] = vf
            if np.any(m):
                cell_lab[idx] = lab_c[r0:r1, c0:c1][m].mean(axis=0)
                cell_w[idx] = float(w_c[r0:r1, c0:c1][m].mean())
            idx += 1
    return cell_vfrac, cell_lab, cell_w, whole_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ribbon", type=Path, help="NPZ containing uint8 RGB, boolean valid, and water probabilities")
    args = parser.parse_args()
    if not args.ribbon.is_file():
        parser.error(f"Cannot find {args.ribbon}")
    with np.load(args.ribbon, allow_pickle=False) as src:
        if not {"rgb", "valid", "water"}.issubset(src.files):
            parser.error("The NPZ requires arrays named rgb, valid, and water.")
        rgb, valid, water = src["rgb"], src["valid"], src["water"]
    if rgb.shape != (160, 200, 3) or valid.shape != (160, 200) or water.shape != (160, 200):
        parser.error("Expected rgb[160,200,3], valid[160,200] and water[160,200].")
    if rgb.dtype != np.uint8 or valid.dtype != np.bool_:
        parser.error("Use uint8 RGB pixels and a boolean validity mask.")
    if not np.isfinite(water).all() or water.min() < 0 or water.max() > 1:
        parser.error("Supply finite water probabilities in [0,1].")
    _, values = extract_profile_v2_and_baselines(rgb, water, 0)
    _, _, _, lab = extract_5x5_cells(rgb, valid, water)
    mask = valid[55:105, 88:113] & (rgb[55:105, 88:113].sum(axis=2) > 0)
    values.update(zip(("lab20_L", "lab20_a", "lab20_b"), lab))
    values["lab20_vfrac"] = float(mask.mean())
    print(json.dumps(values, sort_keys=True))


if __name__ == "__main__":
    main()
