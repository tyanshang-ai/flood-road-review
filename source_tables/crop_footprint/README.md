# Audit the ground footprint of a road crop

A saved 200-column by 160-row image in this study should span 40 m across the road and 32 m along it. This check measures the two outer pixel edges of the final array in a local projected coordinate system. It reports both pixel spacings, both edge lengths, the angle between them, and pass/fail against that target.

## Run the check

The tool uses only Python's standard library. Supply the affine from the **final crop** to projected coordinates in metres, including any resizing or rotation. The six coefficients follow Rasterio ordering: for a pixel corner at column u and row v, X = au + bv + c and Y = du + ev + f. For a GDAL geotransform (GT0,...,GT5), pass (GT1, GT2, GT0, GT4, GT5, GT3). Read the projected CRS and its linear unit from the image metadata; `--projected-unit m` records the caller's confirmation. Convert a geographic grid to local metric geometry before running the check.

For a 0.20 m crop rotated in a metric grid, where rows follow the road tangent, run:

```sh
python3 audit_footprint.py --width 200 --height 160 --along-axis rows \
  --projected-unit m --affine 0.16 0.12 500000 0.12 -0.16 3200000
```

The result is 32 m along-road, 40 m across-road, and 90° between the axes. Multiplying width by hypot(a,d) and height by hypot(b,e) measures corner-to-corner edge lengths. Pixel centers span one fewer pixel interval. For a transposed crop use `--along-axis columns` and its actual width and height. The stated axis convention must come from the extraction procedure. It does not establish centerline alignment or confirm valid-pixel coverage.

The default numerical tolerances are 0.01 m on each full edge and 0.1° on the angle. Use `--target ALONG_M ACROSS_M`, `--tolerance-m` and `--tolerance-deg` to record another specification. The tool writes JSON. Exit status 0 indicates a passing rectangle, 1 a measured mismatch, and 2 an invalid input. Run `python3 -B -m unittest -v test_footprint` here to check rotated, anisotropic, transposed, sheared, native-spacing and invalid transforms.

## Archived PNGs without a transform

1. Recover the original raster and checksum, CRS, projected grid, road midpoint, tangent and the offsets used for the extraction window. Restore interpolation, padding, RGB order, alpha handling and output quantization.
2. Compose the final output-pixel-to-source-window mapping with the source-window translation and raster-to-ground transform. For inverse-map image warps, follow the direction from destination to source. Apply a half-pixel translation if changing center/corner conventions. This translation changes the origin, while both edge vectors remain the same.
3. Re-create representative archived patches from the candidate grids. For the same segment, report shape, mean absolute RGB difference (8-bit) and fraction of exactly equal channel values for each replay. Include textured examples that can discriminate the candidate grids. Keep a vertex-based estimate identified as such if the original pixels cannot be reproduced.

The [three-event matched comparison](../paired_bootstrap/three_event_scale_comparison.tsv) records both the footprint evidence and the matched budget results. The native along-road extents were 6.2–6.5 m in Laura, 3.997 m in Ida, and an estimated 3.960–6.550 m in Ian. In Ida, 160 × 0.02498187547 m gives 3.9971 m. On three archived Ida crops the native replay reproduced 99.71–99.86% of RGB channel values exactly. Only Sanibel in Ian had a native archive replay; estimates for the other five Ian images used georeferenced road vertices. With the same eligible IDs and 5% quota, Water hits changed from 15 to 64 in Laura, 95 to 85 in Ida, and 119 to 118 in Ian. This comparison changes footprint and sampling density together.
