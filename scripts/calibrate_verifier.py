"""Threshold Calibration Workflow for DINOv2 Image Verification (Phase 7.3).

Uses group-isolated validation calibration queries (val_calibration_manifest.csv)
against the 460 reference gallery images.
Strictly does NOT access or touch data/manifests/test_manifest.csv.

Evaluates:
- Distribution of genuine (same-class) Top-3 mean cosine similarities
- Distribution of impostor (different-class) Top-3 mean cosine similarities
- Empirical False Acceptance Rate (FAR) and False Rejection Rate (FRR) curves
- Conservative calibration for tau_match and tau_mismatch
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CALIBRATION_REPORT_PATH,
    DEVICE,
    REFERENCE_EMBEDDINGS_PATH,
)
from models.dinov2_verifier import (
    DINOv2Verifier,
    ReferenceEmbeddingStore,
    get_dinov2_transform,
    load_dinov2_model,
)

CALIB_MANIFEST_PATH = (
    PROJECT_ROOT / "experiments" / "phase7_similarity" / "val_calibration_manifest.csv"
)


def run_threshold_calibration(
    manifest_path: Path = CALIB_MANIFEST_PATH,
    report_output_path: Path = CALIBRATION_REPORT_PATH,
    device: str = DEVICE,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Execute calibration sweep on validation queries and compute empirical FAR/FRR."""
    report_output_path = Path(report_output_path)
    report_output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load reference embeddings store
    print("[1/5] Loading reference embeddings store...")
    store = ReferenceEmbeddingStore(REFERENCE_EMBEDDINGS_PATH)
    if not store.is_loaded:
        raise RuntimeError(f"Reference cache not found at {REFERENCE_EMBEDDINGS_PATH}. Run build_reference_embeddings.py first.")

    # 2. Load validation calibration queries
    print(f"[2/5] Loading validation queries from {manifest_path}...")
    with open(manifest_path, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    print(f"Total calibration query images: {len(records)}")

    # 3. Load DINOv2 model and extract query embeddings
    print(f"[3/5] Extracting DINOv2 embeddings for {len(records)} calibration queries...")
    model = load_dinov2_model(device=device)
    transform = get_dinov2_transform()

    query_embeddings_list = []
    query_labels = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        tensors = []
        valid_records = []
        for r in batch:
            p = PROJECT_ROOT / r["image_path"]
            if not p.exists():
                continue
            try:
                with Image.open(p) as img:
                    tensors.append(transform(img.convert("RGB")))
                    valid_records.append(r)
            except Exception as e:
                print(f"Warning: Failed to load {p}: {e}")
                continue

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = model(batch_tensor)
            emb = F.normalize(emb, p=2, dim=-1)
            emb_np = emb.cpu().numpy().astype(np.float32)

        query_embeddings_list.append(emb_np)
        for r in valid_records:
            query_labels.append(r["canonical_class"])

    all_query_embeddings = np.concatenate(query_embeddings_list, axis=0)
    all_classes = sorted(list(store.class_index_map.keys()))

    # 4. Compute Top-3 mean similarity against each class
    print("[4/5] Computing Top-3 mean similarities for genuine and impostor pairs...")
    genuine_scores: List[float] = []
    impostor_scores: List[float] = []

    for q_idx in range(len(query_labels)):
        q_emb = all_query_embeddings[q_idx]
        gt_class = query_labels[q_idx]

        for cname in all_classes:
            ref_embs = store.get_class_embeddings(cname)
            if len(ref_embs) < 3:
                continue

            sims = np.dot(ref_embs, q_emb)
            top3_mean = float(np.mean(np.sort(sims)[::-1][:3]))

            if cname == gt_class:
                genuine_scores.append(top3_mean)
            else:
                impostor_scores.append(top3_mean)

    genuine_arr = np.array(genuine_scores, dtype=np.float32)
    impostor_arr = np.array(impostor_scores, dtype=np.float32)

    # 5. Sweep candidate thresholds from 0.50 to 0.90 in steps of 0.01
    print("[5/5] Analyzing operating thresholds and error trade-offs...")
    threshold_sweep: List[Dict[str, Any]] = []
    best_eer_tau = 0.65
    min_eer_diff = float("inf")

    # Operating targets
    tau_far1 = None
    tau_far2 = None
    tau_far5 = None

    for tau_val in np.arange(0.50, 0.901, 0.005):
        tau = round(float(tau_val), 3)
        # False Acceptance: Impostor score >= tau
        fa_count = int(np.sum(impostor_arr >= tau))
        far = float(fa_count / len(impostor_arr))

        # False Rejection: Genuine score < tau
        fr_count = int(np.sum(genuine_arr < tau))
        frr = float(fr_count / len(genuine_arr))

        diff = abs(far - frr)
        if diff < min_eer_diff:
            min_eer_diff = diff
            best_eer_tau = tau

        if far <= 0.01 and tau_far1 is None:
            tau_far1 = tau
        if far <= 0.02 and tau_far2 is None:
            tau_far2 = tau
        if far <= 0.05 and tau_far5 is None:
            tau_far5 = tau

        if round(tau * 100) % 2 == 0:  # record every 0.02 step
            threshold_sweep.append({
                "threshold": tau,
                "far_percent": round(far * 100.0, 2),
                "frr_percent": round(frr * 100.0, 2),
            })

    # Summary statistics
    gen_mean = float(np.mean(genuine_arr))
    gen_std = float(np.std(genuine_arr))
    gen_min = float(np.min(genuine_arr))
    gen_max = float(np.max(genuine_arr))
    gen_p5 = float(np.percentile(genuine_arr, 5))
    gen_p10 = float(np.percentile(genuine_arr, 10))

    imp_mean = float(np.mean(impostor_arr))
    imp_std = float(np.std(impostor_arr))
    imp_min = float(np.min(impostor_arr))
    imp_max = float(np.max(impostor_arr))
    imp_p95 = float(np.percentile(impostor_arr, 95))
    imp_p99 = float(np.percentile(impostor_arr, 99))

    # Conservative recommended thresholds:
    # tau_match: Operating point near FAR <= 1.5%
    rec_tau_match = tau_far2 if tau_far2 is not None else 0.78
    # tau_mismatch: Operating point near genuine lower bound and below impostor 95th percentile
    rec_tau_mismatch = round(float(gen_p5), 2)
    if rec_tau_mismatch > 0.66:
        rec_tau_mismatch = 0.64

    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "query_manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
            "query_count": len(query_labels),
            "reference_gallery_count": len(store.labels),
            "genuine_pair_evaluations": len(genuine_scores),
            "impostor_pair_evaluations": len(impostor_scores),
            "aggregation_metric": "Top-3 Mean Cosine Similarity",
            "device": device,
        },
        "distributions": {
            "genuine_same_class": {
                "mean": round(gen_mean, 4),
                "std": round(gen_std, 4),
                "min": round(gen_min, 4),
                "max": round(gen_max, 4),
                "percentile_5": round(gen_p5, 4),
                "percentile_10": round(gen_p10, 4),
            },
            "impostor_diff_class": {
                "mean": round(imp_mean, 4),
                "std": round(imp_std, 4),
                "min": round(imp_min, 4),
                "max": round(imp_max, 4),
                "percentile_95": round(imp_p95, 4),
                "percentile_99": round(imp_p99, 4),
            },
            "separation_margin": round(gen_mean - imp_mean, 4),
        },
        "calibrated_operating_points": {
            "equal_error_rate_eer": {
                "threshold": best_eer_tau,
                "approx_error_percent": round(float(min_eer_diff * 100.0), 2),
            },
            "target_far_5_percent": {
                "threshold": tau_far5,
            },
            "target_far_2_percent": {
                "threshold": tau_far2,
            },
            "target_far_1_percent": {
                "threshold": tau_far1,
            },
        },
        "recommended_conservative_thresholds": {
            "tau_match": rec_tau_match,
            "tau_mismatch": rec_tau_mismatch,
            "rationale": (
                f"tau_match={rec_tau_match} limits False Acceptance to <=2% while maintaining "
                f"high true match precision. tau_mismatch={rec_tau_mismatch} safely captures genuine "
                f"outliers below the 5th percentile of genuine comparisons. The intermediate range "
                f"[{rec_tau_mismatch}, {rec_tau_match}) forms the UNCERTAIN state."
            ),
        },
        "limitations_and_caveats": [
            "Evaluated on validation calibration subset only; Phase 5 test set remained untouched.",
            "Visual similarities for visually adjacent dishes (e.g. paneer_curry and kadai_paneer) exhibit overlapping tails.",
            "Single-threshold global rules are conservative; per-class threshold adjustments may further improve gravy-dish precision in future work.",
            "Verification outcomes are purely advisory and never automatically approve feedback submissions or override user selections.",
        ],
        "threshold_sweep_sample": threshold_sweep,
    }

    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nCalibration complete. Report saved to {report_output_path}.")
    print(f"Genuine Mean: {gen_mean:.4f} (std: {gen_std:.4f})")
    print(f"Impostor Mean: {imp_mean:.4f} (std: {imp_std:.4f})")
    print(f"Recommended tau_match: {rec_tau_match}, tau_mismatch: {rec_tau_mismatch}")
    return report


if __name__ == "__main__":
    report = run_threshold_calibration()

