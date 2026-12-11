"""Extract official-replay features from a local orthomosaic and segment geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    import torch.nn as nn
    import pandas as pd

EXPECTED_CKPT_SHA256 = "9253fbb2d6a78e6599c0ca25017e219c6b927052843298518d10c7690ebdce40"
MEM_READ_LIMIT_BYTES = 4_500_000_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_water_model(checkpoint: Path) -> nn.Module:
    if sha256_file(checkpoint) != EXPECTED_CKPT_SHA256:
        raise SystemExit("The checkpoint SHA-256 differs from the frozen FWISD model.")
    import torch
    import torch.nn as nn
    from torchvision.models.segmentation import deeplabv3_resnet101

    if not torch.cuda.is_available():
        raise SystemExit("Frozen image inference requires a CUDA device.")
    model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True)
    model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.cuda().eval()


def gdal_env():
    return dict(
        GDAL_HTTP_TIMEOUT=30,
        GDAL_HTTP_LOW_SPEED_LIMIT=1024,
        GDAL_HTTP_LOW_SPEED_TIME=20,
        GDAL_HTTP_MAX_RETRY=8,
        GDAL_HTTP_RETRY_DELAY=2,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_CHUNK_SIZE=262144,
        GDAL_HTTP_MULTIPLEX="YES",
        VSI_CACHE=True,
        VSI_CACHE_SIZE=67108864,
        GDAL_CACHEMAX=256 * 1024 * 1024,
    )


def metric_epsg(src) -> str:
    from rasterio.warp import transform

    x, y = src.transform * (src.width / 2.0, src.height / 2.0)
    lon, lat = transform(src.crs, "EPSG:4326", [x], [y])
    zone = max(1, min(60, int((lon[0] + 180.0) // 6.0) + 1))
    return f"EPSG:{(32600 if lat[0] >= 0 else 32700) + zone}"


def extract_0p20m_features_for_ortho(
    ortho: str,
    tif_p: Path,
    segs: List[dict],
    model: nn.Module,
) -> Tuple[pd.DataFrame, dict]:
    """Core explicit 0.20 m/px extraction pipeline shared by dev verification and official 12 orthos."""
    import cv2
    import numpy as np
    import pandas as pd
    import rasterio
    import torch
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import Window
    from ribbon_readout import extract_5x5_cells, extract_profile_v2_and_baselines

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    t0 = time.time()
    env_cfg = dict(gdal_env(), GDAL_NUM_THREADS="ALL_CPUS")

    with rasterio.Env(**env_cfg), rasterio.open(tif_p) as src:
        utm = metric_epsg(src)
        left, bottom, right, top = transform_bounds(src.crs, utm, *src.bounds)
        g20 = from_origin(left, top, 0.20, 0.20)
        w20, h20 = math.ceil((right - left) / 0.20), math.ceil((top - bottom) / 0.20)

        # Audit out-of-bounds raw and ali centers against real TIFF bounds
        raw_oob_flags = []
        ali_oob_flags = []
        for s in segs:
            rx, ry = float(s["mid_raw"][0]), float(s["mid_raw"][1])
            ax, ay = float(s["mid_ali"][0]), float(s["mid_ali"][1])
            raw_oob_flags.append(int(not (0.0 <= rx < src.width and 0.0 <= ry < src.height)))
            ali_oob_flags.append(int(not (0.0 <= ax < src.width and 0.0 <= ay < src.height)))

        src_tf = src.transform
        raw_src_xy = [src_tf * tuple(s["mid_raw"]) for s in segs]
        pa_src_xy = [src_tf * tuple(s["p_a_raw"]) for s in segs]
        pb_src_xy = [src_tf * tuple(s["p_b_raw"]) for s in segs]
        if src.crs.to_string() == utm:
            em_l, nm_l = [p[0] for p in raw_src_xy], [p[1] for p in raw_src_xy]
            ea_l, na_l = [p[0] for p in pa_src_xy], [p[1] for p in pa_src_xy]
            eb_l, nb_l = [p[0] for p in pb_src_xy], [p[1] for p in pb_src_xy]
        else:
            em_l, nm_l = transform(src.crs, utm, [p[0] for p in raw_src_xy], [p[1] for p in raw_src_xy])
            ea_l, na_l = transform(src.crs, utm, [p[0] for p in pa_src_xy], [p[1] for p in pa_src_xy])
            eb_l, nb_l = transform(src.crs, utm, [p[0] for p in pb_src_xy], [p[1] for p in pb_src_xy])
        lon_l, lat_l = transform(utm, "EPSG:4326", em_l, nm_l)

        rib20_list: List[np.ndarray] = []
        vm20_list: List[np.ndarray] = []
        alp20_list: List[float] = []
        t_vrt = time.time()

        with WarpedVRT(
            src, crs=utm, transform=g20, width=w20, height=h20,
            resampling=Resampling.bilinear, warp_extras={"NUM_THREADS": "ALL_CPUS"},
        ) as vrt20:
            assert vrt20.transform == g20 and np.allclose(vrt20.res, [0.20, 0.20], atol=1e-12)
            b20 = [vrt20.colorinterp.index(c) + 1 for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)]
            a20 = ColorInterp.alpha in vrt20.colorinterp
            rids = b20 + ([vrt20.colorinterp.index(ColorInterp.alpha) + 1] if a20 else [])
            est_bytes = w20 * h20 * len(rids)
            has_fast_tiled_ov = bool(src.is_tiled and src.overviews(1))
            use_full_mem = (not has_fast_tiled_ov) and (est_bytes <= MEM_READ_LIMIT_BYTES)

            inv = ~g20
            half = 140
            if use_full_mem:
                stack = vrt20.read(rids)
                rgb_full = np.ascontiguousarray(np.moveaxis(stack[:3], 0, -1), dtype=np.uint8)
                valid_full = (stack[3] > 0) if a20 else np.any(rgb_full != 0, axis=-1)
                del stack
                print(f"  [VRT FULL-READ] {ortho}: {w20}x{h20} ({est_bytes/1e9:.2f} GB) in {time.time()-t_vrt:.2f}s", flush=True)
            else:
                reason = "tiled+overviews" if has_fast_tiled_ov else f"{est_bytes/1e9:.2f}GB>limit"
                print(f"  [VRT WINDOW-READ] {ortho}: {w20}x{h20} ({reason})", flush=True)

            for j in range(len(segs)):
                cx, cy = inv * (float(em_l[j]), float(nm_l[j]))
                ta = np.array(inv * (float(ea_l[j]), float(na_l[j])), dtype=float)
                tb = np.array(inv * (float(eb_l[j]), float(nb_l[j])), dtype=float)
                d = tb - ta
                nd = float(np.linalg.norm(d))
                assert nd > 1e-3, f"Degenerate tangent for {segs[j]['seg_id']} (nd={nd})"
                ux, uy = d / nd
                rx, ry = -uy, ux
                x0, y0 = round(cx) - half, round(cy) - half
                x1, y1 = x0 + 2 * half, y0 + 2 * half

                xs, ys = max(0, x0), max(0, y0)
                xe, ye = min(w20, x1), min(h20, y1)
                sq = np.zeros((2 * half, 2 * half, 3), dtype=np.uint8)
                val_m = np.zeros((2 * half, 2 * half), dtype=np.uint8)
                loc_v = 0
                if xs < xe and ys < ye:
                    if use_full_mem:
                        sq[ys - y0 : ye - y0, xs - x0 : xe - x0] = rgb_full[ys:ye, xs:xe]
                        vv = valid_full[ys:ye, xs:xe]
                    else:
                        win = Window(xs, ys, xe - xs, ye - ys)
                        arr = vrt20.read(rids, window=win)
                        rgb_sub = np.ascontiguousarray(np.moveaxis(arr[:3], 0, -1), dtype=np.uint8)
                        sq[ys - y0 : ye - y0, xs - x0 : xe - x0] = rgb_sub
                        vv = (arr[3] > 0) if a20 else np.any(rgb_sub != 0, axis=-1)
                    val_m[ys - y0 : ye - y0, xs - x0 : xe - x0] = vv.astype(np.uint8) * 255
                    loc_v = int(np.count_nonzero(vv))

                lcx, lcy = cx - x0, cy - y0
                M = np.array([
                    [rx, -ux, lcx - rx * 100.0 + ux * 80.0],
                    [ry, -uy, lcy - ry * 100.0 + uy * 80.0],
                ], dtype=np.float32)
                rib20 = cv2.warpAffine(
                    sq, M, (200, 160),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
                )
                vm20 = cv2.warpAffine(
                    val_m, M, (200, 160),
                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                ) > 127
                rib20_list.append(rib20)
                vm20_list.append(vm20)
                alp20_list.append(loc_v / float(4 * half * half))

            if use_full_mem:
                del rgb_full, valid_full

        src_info = {
            "src_crs": src.crs.to_string(),
            "utm_crs": utm,
            "src_width": int(src.width),
            "src_height": int(src.height),
            "src_res_native_crs_units": [float(src.res[0]), float(src.res[1])],
            "vrt20_size": [int(w20), int(h20)],
            "read_mode": "full_mem" if use_full_mem else "window",
        }

    # Batched frozen FWISD water inference + B3 + central 10x5 m Lab extraction
    n = len(segs)
    feat_rows = []
    bs = 96
    for i0 in range(0, n, bs):
        batch_arr = rib20_list[i0 : i0 + bs]
        xs = np.stack([
            (arr.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std
            for arr in batch_arr
        ], axis=0)
        xb = torch.from_numpy(xs).cuda(non_blocking=True)
        with torch.inference_mode(), torch.cuda.amp.autocast():
            p1 = torch.sigmoid(model(xb)["out"][:, 0])
            p2 = torch.flip(torch.sigmoid(model(torch.flip(xb, [3]))["out"][:, 0]), [2])
            pm = ((p1 + p2) * 0.5).clamp(0.0, 1.0).float().cpu().numpy()

        for k, arr in enumerate(batch_arr):
            j = i0 + k
            s = segs[j]
            _, ft = extract_profile_v2_and_baselines(arr, pm[k], 0)
            _, _, _, wlab = extract_5x5_cells(arr, vm20_list[j], pm[k])
            center_vm = vm20_list[j][55:105, 88:113] & (arr[55:105, 88:113].sum(axis=2) > 0)
            lab20_vfrac = float(center_vm.mean())
            feat_rows.append({
                "seg_id": s["seg_id"],
                "event": s["event"],
                "ortho": ortho,
                "road_line": s["road_line"],
                "seg_idx": int(s["seg_idx"]),
                "len_m": float(s["len_m"]),
                "raw_lon": round(float(lon_l[j]), 6),
                "raw_lat": round(float(lat_l[j]), 6),
                "raw_utm_e": round(float(em_l[j]), 3),
                "raw_utm_n": round(float(nm_l[j]), 3),
                "raw_oob": int(raw_oob_flags[j]),
                "ali_oob": int(ali_oob_flags[j]),
                "tangent_fallback": int(s["tangent_fallback"]),
                "alp_mean": round(float(alp20_list[j]), 6),
                "nd_frac": float(ft["nd_frac"]),
                "WaterBuf_mean4m": float(ft["WaterBuf_mean4m"]),
                "WaterBuf_blend": float(ft["WaterBuf_blend"]),
                "B1": float(ft["B1"]),
                "B3": float(ft["B3"]),
                "lab20_vfrac": round(lab20_vfrac, 6),
                "lab20_L": float(wlab[0]),
                "lab20_a": float(wlab[1]),
                "lab20_b": float(wlab[2]),
            })

    df_out = pd.DataFrame(feat_rows)
    audit = {
        **src_info,
        "n_segments": int(n),
        "raw_oob_count": int(sum(raw_oob_flags)),
        "ali_oob_count": int(sum(ali_oob_flags)),
        "alp_below_0p65_count": int((df_out["alp_mean"] < 0.65).sum()),
        "nd_frac_gt_0p35_count": int((df_out["nd_frac"] > 0.35).sum()),
        "lab20_vfrac_eq0_count": int((df_out["lab20_vfrac"] == 0.0).sum()),
        "lab20_vfrac_lt0p90_count": int((df_out["lab20_vfrac"] < 0.90).sum()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return df_out, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="RGB or RGBA georeferenced source TIFF")
    parser.add_argument("--segments", type=Path, required=True, help="JSON array of prepared segment geometry")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original frozen FWISD water-model checkpoint")
    parser.add_argument("--ortho", required=True, help="Orthomosaic identifier for the output rows")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this orthomosaic")
    args = parser.parse_args()
    for path in (args.image, args.segments, args.checkpoint):
        if not path.is_file():
            parser.error(f"Missing input file: {path}")
    if args.output_dir.exists():
        parser.error("Choose a new output directory for this orthomosaic.")
    segments = json.loads(args.segments.read_text(encoding="utf-8"))
    fields = {"seg_id", "event", "road_line", "seg_idx", "len_m", "mid_raw", "mid_ali",
              "p_a_raw", "p_b_raw", "tangent_fallback"}
    if not isinstance(segments, list) or not segments or any(
        not isinstance(row, dict) or not fields.issubset(row) for row in segments
    ):
        parser.error("Invalid segment records. See optional_pipeline/README.md for the schema.")
    if len({row["seg_id"] for row in segments}) != len(segments):
        parser.error("Segment identifiers must be unique within the orthomosaic.")
    model = load_frozen_water_model(args.checkpoint)
    table, audit = extract_0p20m_features_for_ortho(args.ortho, args.image, segments, model)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.output_dir / "official_features_nolabel.csv", index=False)
    (args.output_dir / "extraction_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
