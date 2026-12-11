"""Archived rule for selecting FWISD candidates from the original screening CSV."""
import csv
from pathlib import Path


def select_tiles(FWISD_ROOT: Path, FWISD_CSV: Path):
    fw_rows = list(csv.DictReader(FWISD_CSV.open(encoding="utf-8-sig")))
    import random
    rng = random.Random(42)
    pos = [r for r in fw_rows if int(r["flooded_pixels"]) > 500 and (FWISD_ROOT / r["image_path"]).is_file()]
    neg_dry = [r for r in fw_rows if int(r["flooded_pixels"]) == 0 and r["dry_road_present"] == "True" and (FWISD_ROOT / r["image_path"]).is_file()]
    neg_oth = [r for r in fw_rows if int(r["flooded_pixels"]) == 0 and r["dry_road_present"] != "True" and (FWISD_ROOT / r["image_path"]).is_file()]
    rng.shuffle(neg_dry)
    rng.shuffle(neg_oth)
    chosen_fw = pos + neg_dry[:160] + neg_oth[:80]
    return chosen_fw
