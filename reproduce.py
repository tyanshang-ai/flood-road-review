"""Check the fixed-budget evaluation using only the distributed score tables."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TABLES = Path(__file__).resolve().parent / "source_tables"


def run(directory, *arguments):
    print(f"\n[{directory}] {' '.join(str(x) for x in arguments)}", flush=True)
    subprocess.run([sys.executable, "-B", *arguments], cwd=TABLES / directory, check=True)


def check_tables(directory, script, scratch, expected):
    output = scratch / directory
    run(directory, script, "--out", str(output))
    for name in expected:
        if (output / name).read_bytes() != (TABLES / directory / name).read_bytes():
            raise ValueError(f"Recomputed table differs: {directory}/{name}")
    print(f"Verified {len(expected)} reference tables.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also recompute the paired bootstrap intervals.")
    args = parser.parse_args()
    with TemporaryDirectory() as scratch_path:
        scratch = Path(scratch_path)
        run("crop_footprint", "-m", "unittest", "-v", "test_footprint")
        run("fwisd_training", "verify_evidence.py")
        run("dorian_replay", "reproduce_dorian.py")
        run("official_replay", "check_frozen_scores.py")
        flags = [] if args.full else ["--points-only"]
        run("official_replay", "reproduce_official.py", *flags)
        run("learned_rgb", "reproduce_scores.py")
        check_tables("decision_profiles", "reproduce_decision_profiles.py", scratch,
                     ["profile_values.tsv", "method_rankings.tsv", "rank_agreement.tsv",
                      "pairwise_exchanges.tsv", "pair_order_details.tsv"])
        check_tables("missing_windows", "reproduce_missing_windows.py", scratch,
                     ["archived_empty_by_method.tsv", "empty_segments.tsv",
                      "missing_window_sensitivity.tsv", "training_valid_color_means.tsv"])
        if args.full:
            run("dorian_replay", "reproduce_dorian_uncertainty.py")
            run("learned_rgb", "reproduce_intervals.py")
            check_tables("paired_bootstrap", "reproduce_bootstrap.py", scratch,
                         ["point_estimates_5pct_10pct.tsv", "paired_diffs_vs_water_5pct.tsv",
                          "paired_diffs_vs_water_10pct.tsv", "single_method_bootstrap_ci.tsv"])
    print("\nAll requested replay checks passed.", flush=True)


if __name__ == "__main__":
    main()
