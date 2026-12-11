"""Check the final outer-edge footprint of an affine road crop in projected metres."""
import argparse
import json
import math
import sys


def audit(width, height, affine, along_axis, target, tolerance_m, tolerance_deg):
    """Affine order is (a,b,c,d,e,f): x=a*column+b*row+c, y=d*column+e*row+f."""
    if width <= 0 or height <= 0 or any(value <= 0 for value in target):
        raise ValueError("Crop dimensions and target lengths must be positive.")
    if not all(math.isfinite(v) for v in (*affine, *target, tolerance_m, tolerance_deg)):
        raise ValueError("All coefficients, tolerances and target lengths must be finite.")
    if tolerance_m < 0 or not 0 <= tolerance_deg < 90:
        raise ValueError("Length tolerance must be nonnegative; angle tolerance must be in [0,90).")
    if along_axis not in ("rows", "columns"):
        raise ValueError("Specify rows or columns for the along-road axis.")
    a, b, _, d, e, _ = affine
    col_step, row_step = math.hypot(a, d), math.hypot(b, e)
    col_len, row_len = width * col_step, height * row_step
    if not all(math.isfinite(v) and v > 0 for v in (col_len, row_len)):
        raise ValueError("Axis lengths must be finite and nonzero.")
    ux, uy = a / col_step, d / col_step
    vx, vy = b / row_step, e / row_step
    cross = ux * vy - uy * vx
    if abs(cross) < 1e-12:
        raise ValueError("The transform has collinear or numerically degenerate axes.")
    angle = math.degrees(math.atan2(abs(cross), ux * vx + uy * vy))
    along, across = (row_len, col_len) if along_axis == "rows" else (col_len, row_len)
    length_ok = abs(along - target[0]) <= tolerance_m and abs(across - target[1]) <= tolerance_m
    angle_ok = abs(angle - 90) <= tolerance_deg
    return {
        "projected_unit": "m", "width_px": width, "height_px": height,
        "affine_abcdef": list(affine), "along_axis": along_axis,
        "column_m_per_px": col_step, "row_m_per_px": row_step,
        "column_extent_m": col_len, "row_extent_m": row_len, "axis_angle_deg": angle,
        "along_m": along, "across_m": across, "target_along_across_m": list(target),
        "along_error_m": along - target[0], "across_error_m": across - target[1],
        "length_tolerance_m": tolerance_m, "angle_tolerance_deg": tolerance_deg,
        "lengths_pass": length_ok, "right_angle_pass": angle_ok, "pass": length_ok and angle_ok,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--affine", type=float, nargs=6, required=True, metavar=("A", "B", "C", "D", "E", "F"))
    parser.add_argument("--projected-unit", choices=["m"], required=True, help="Confirm that both projected axes are in metres.")
    parser.add_argument("--along-axis", choices=["rows", "columns"], required=True, help="Pixel index that increases along-road.")
    parser.add_argument("--target", type=float, nargs=2, default=(32., 40.), metavar=("ALONG_M", "ACROSS_M"))
    parser.add_argument("--tolerance-m", type=float, default=0.01, help="Maximum absolute error on either full edge (default 0.01 m).")
    parser.add_argument("--tolerance-deg", type=float, default=0.1, help="Maximum deviation from a right angle (default 0.1 degrees).")
    args = parser.parse_args()
    try:
        result = audit(args.width, args.height, args.affine, args.along_axis,
                       args.target, args.tolerance_m, args.tolerance_deg)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
