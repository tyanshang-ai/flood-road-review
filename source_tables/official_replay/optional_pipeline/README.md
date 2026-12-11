# Image feature extraction

The CPU replay in the parent directory starts from measured features. This optional code documents how the official image pipeline produced those features. All file paths are supplied locally.

## Measure an existing ribbon

```sh
python ribbon_readout.py ribbon.npz
```

The input contains three arrays, all aligned at 0.20 m/pixel. Use `rgb` for the 160 × 200 × 3 uint8 RGB ribbon, `valid` for the corresponding 160 × 200 boolean mask and `water` for the 160 × 200 frozen pixel water probabilities. NumPy and OpenCV suffice. The command prints B3, blended Water, central Lab, the valid central fraction and related diagnostics as JSON. The code follows the study's per-column valid-pixel percentile and 50 × 25 central-window masks.

## Extract features from a GeoTIFF

```sh
python extract_ortho.py --image official.geo.tif --segments segments.json \
  --checkpoint water.pt --ortho ORTHO_ID --output-dir extracted-ortho
```

Supply a georeferenced RGB or RGBA TIFF, segment geometry in its source pixel coordinates, and the frozen DeepLabV3-ResNet101 water checkpoint. Its SHA-256 is `9253fbb2d6a78e6599c0ca25017e219c6b927052843298518d10c7690ebdce40`. This option uses CUDA PyTorch, torchvision, rasterio, OpenCV, NumPy and pandas. The public release supplies the measured features for every official candidate. The original checkpoint and source rasters are external inputs.

The geometry JSON is a nonempty array. Each entry contains a unique `seg_id`, an `event` string, the `road_line` identifier, integer `seg_idx`, segment length `len_m`, and the recorded `tangent_fallback` flag. Supply four two-element source-pixel coordinate pairs, `mid_raw` for the raw midpoint, `mid_ali` for the aligned midpoint, and `p_a_raw` and `p_b_raw` for the two points defining the raw tangent. Both axes refer to columns and rows in the input TIFF. Preparing these records requires the original candidates and alignment geometry.

The command writes a CSV with the official feature columns and a JSON file with target-grid dimensions, validity and coverage. The native input pixel spacing in the audit uses units of the source CRS. The target is a 0.20 m projected grid. Use a new output directory for each run.

The CPU replay and scoring in the parent directory were validated against the recorded 12-image results. The pixel readout in this directory was checked on synthetic ribbons against the research implementation. Full GeoTIFF inference requires the external checkpoint and CUDA.
