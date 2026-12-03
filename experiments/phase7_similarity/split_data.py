"""Group-aware deterministic validation split into calibration and evaluation subsets.

Preserves leakage group isolation (dHash clusters) with seed 42.
Strictly does NOT touch or access data/manifests/test_manifest.csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VAL_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "val_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "phase7_similarity"
CALIB_MANIFEST_PATH = OUTPUT_DIR / "val_calibration_manifest.csv"
EVAL_MANIFEST_PATH = OUTPUT_DIR / "val_evaluation_manifest.csv"
SPLIT_SUMMARY_PATH = OUTPUT_DIR / "val_split_summary.json"


def split_validation_manifest(seed: int = 42) -> Tuple[Path, Path]:
    """Deterministically partition val_manifest.csv into 50/50 calibration and evaluation splits."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(VAL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    # Group records by leakage_group_id
    groups_by_class: Dict[str, List[Tuple[str, List[Dict[str, str]]]]] = {}
    group_map: Dict[str, List[Dict[str, str]]] = {}

    for row in reader:
        gid = row["leakage_group_id"]
        group_map.setdefault(gid, []).append(row)

    for gid, rows in group_map.items():
        cname = rows[0]["canonical_class"]
        groups_by_class.setdefault(cname, []).append((gid, rows))

    random.seed(seed)
    calib_rows: List[Dict[str, str]] = []
    eval_rows: List[Dict[str, str]] = []

    calib_groups: Set[str] = set()
    eval_groups: Set[str] = set()

    for cname in sorted(groups_by_class.keys()):
        g_list = groups_by_class[cname]
        random.shuffle(g_list)
        half = len(g_list) // 2

        # Assign odd group dynamically to balance overall row counts
        if len(calib_rows) <= len(eval_rows):
            c_groups = g_list[: half + (len(g_list) % 2)]
            e_groups = g_list[half + (len(g_list) % 2) :]
        else:
            e_groups = g_list[: half + (len(g_list) % 2)]
            c_groups = g_list[half + (len(g_list) % 2) :]

        for gid, rows in c_groups:
            calib_groups.add(gid)
            calib_rows.extend(rows)
        for gid, rows in e_groups:
            eval_groups.add(gid)
            eval_rows.extend(rows)

    # Verification: Zero leakage group overlap
    overlap = calib_groups.intersection(eval_groups)
    if overlap:
        raise ValueError(f"Leakage group overlap detected: {overlap}")

    assert len(calib_rows) + len(eval_rows) == len(reader), "Row count mismatch!"

    fieldnames = list(reader[0].keys())

    with open(CALIB_MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(calib_rows)

    with open(EVAL_MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(eval_rows)

    summary = {
        "seed": seed,
        "total_val_images": len(reader),
        "calibration_images": len(calib_rows),
        "evaluation_images": len(eval_rows),
        "calibration_groups": len(calib_groups),
        "evaluation_groups": len(eval_groups),
        "shared_leakage_groups": len(overlap),
        "classes_in_calibration": len(set(r["canonical_class"] for r in calib_rows)),
        "classes_in_evaluation": len(set(r["canonical_class"] for r in eval_rows)),
    }

    with open(SPLIT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Split completed: {len(calib_rows)} calibration, {len(eval_rows)} evaluation images.")
    print(f"Zero shared leakage groups: {len(overlap) == 0}")
    return CALIB_MANIFEST_PATH, EVAL_MANIFEST_PATH


if __name__ == "__main__":
    split_validation_manifest(seed=42)

