"""Independent DINOv2 Threshold Validation Workflow (Phase 7.3 Step 3).

Executes independent validation of the DINOv2 similarity verifier on the isolated
evaluation subset (val_evaluation_manifest.csv) against the 460 reference gallery images.
Strictly does NOT touch or access data/manifests/test_manifest.csv or train queries.

Calculates:
- Statistical distributions of genuine and impostor Top-3 mean similarities
- Frozen threshold evaluation at tau_match=0.62 and tau_mismatch=0.47
- Three-outcome system: MATCH, UNCERTAIN, MISMATCH
- Effective FAR, FRR, and inconclusive rates
- Per-class performance breakdown across all 23 canonical classes
- Ambiguity and confusion pattern analysis (especially gravies/curries)
- Wilson score 95% confidence intervals and sample size analysis
- Calibration vs Evaluation comparison
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CALIBRATION_REPORT_PATH,
    DEVICE,
    DINOV2_TAU_MATCH,
    DINOV2_TAU_MISMATCH,
    REFERENCE_EMBEDDINGS_PATH,
)
from models.dinov2_verifier import (
    ReferenceEmbeddingStore,
    get_dinov2_transform,
    load_dinov2_model,
)

CALIB_MANIFEST_PATH = (
    PROJECT_ROOT / "experiments" / "phase7_similarity" / "val_calibration_manifest.csv"
)
EVAL_MANIFEST_PATH = (
    PROJECT_ROOT / "experiments" / "phase7_similarity" / "val_evaluation_manifest.csv"
)
INDEPENDENT_REPORT_PATH = (
    PROJECT_ROOT / "experiments" / "phase7_similarity" / "independent_validation_report.json"
)


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    # z for 95% is ~1.95996
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + (z ** 2) / total
    centre_adjusted_probability = p + (z ** 2) / (2 * total)
    adjusted_standard_deviation = math.sqrt((p * (1 - p) + (z ** 2) / (4 * total)) / total)
    
    lower = (centre_adjusted_probability - z * adjusted_standard_deviation) / denominator
    upper = (centre_adjusted_probability + z * adjusted_standard_deviation) / denominator
    return (max(0.0, float(lower)), min(1.0, float(upper)))


def extract_manifest_embeddings(
    manifest_path: Path,
    model: torch.nn.Module,
    transform: Any,
    device: str,
    batch_size: int = 16,
) -> Tuple[np.ndarray, List[Dict[str, str]]]:
    """Extract DINOv2 embeddings for all images in the manifest."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    embeddings_list = []
    valid_records = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        tensors = []
        batch_valid = []
        for r in batch:
            p = PROJECT_ROOT / r["image_path"]
            if not p.exists():
                print(f"Warning: Image file not found: {p}")
                continue
            try:
                with Image.open(p) as img:
                    tensors.append(transform(img.convert("RGB")))
                    batch_valid.append(r)
            except Exception as e:
                print(f"Warning: Error loading {p}: {e}")
                continue

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = model(batch_tensor)
            emb = F.normalize(emb, p=2, dim=-1)
            emb_np = emb.cpu().numpy().astype(np.float32)

        embeddings_list.append(emb_np)
        valid_records.extend(batch_valid)

    all_embs = np.concatenate(embeddings_list, axis=0)
    return all_embs, valid_records


def run_independent_validation(
    eval_manifest_path: Path = EVAL_MANIFEST_PATH,
    calib_report_path: Path = CALIBRATION_REPORT_PATH,
    output_report_path: Path = INDEPENDENT_REPORT_PATH,
    frozen_tau_match: float = DINOV2_TAU_MATCH,
    frozen_tau_mismatch: float = DINOV2_TAU_MISMATCH,
    device: str = DEVICE,
) -> Dict[str, Any]:
    """Perform independent validation on unseen validation evaluation queries."""
    print("=" * 80)
    print("PHASE 7.3 STEP 3: INDEPENDENT DINOv2 THRESHOLD VALIDATION")
    print("=" * 80)

    # 1. Load reference embeddings
    print("\n[1/6] Loading reference store...")
    store = ReferenceEmbeddingStore(REFERENCE_EMBEDDINGS_PATH)
    if not store.is_loaded:
        raise RuntimeError("Reference store not loaded.")
    print(f"Loaded {len(store.labels)} references across {len(store.class_index_map)} classes.")

    # 2. Extract embeddings for evaluation subset
    print(f"\n[2/6] Extracting embeddings for evaluation queries from {eval_manifest_path.name}...")
    model = load_dinov2_model(device=device)
    transform = get_dinov2_transform()

    eval_embs, eval_records = extract_manifest_embeddings(
        eval_manifest_path, model, transform, device=device
    )
    print(f"Successfully extracted {len(eval_embs)} evaluation query embeddings.")

    # 3. Compute pairwise Top-3 mean cosine similarities
    print("\n[3/6] Computing Top-3 mean cosine similarities (Genuine & Impostor pairs)...")
    all_classes = sorted(list(store.class_index_map.keys()))

    genuine_evals: List[Dict[str, Any]] = []
    impostor_evals: List[Dict[str, Any]] = []

    # Store per-class evaluations
    per_class_genuine: Dict[str, List[float]] = {c: [] for c in all_classes}
    per_class_impostor: Dict[str, List[float]] = {c: [] for c in all_classes}

    for idx, r in enumerate(eval_records):
        q_emb = eval_embs[idx]
        true_class = r["canonical_class"]
        image_path = r["image_path"]
        leakage_group_id = r["leakage_group_id"]

        for claimed_class in all_classes:
            ref_embs = store.get_class_embeddings(claimed_class)
            sims = np.dot(ref_embs, q_emb)
            top3 = np.sort(sims)[::-1][:3]
            top3_mean = round(float(np.mean(top3)), 4)

            record_detail = {
                "image_path": image_path,
                "leakage_group_id": leakage_group_id,
                "true_class": true_class,
                "claimed_class": claimed_class,
                "similarity": top3_mean,
            }

            if claimed_class == true_class:
                genuine_evals.append(record_detail)
                per_class_genuine[true_class].append(top3_mean)
            else:
                impostor_evals.append(record_detail)
                per_class_impostor[true_class].append(top3_mean)

    gen_scores = np.array([x["similarity"] for x in genuine_evals], dtype=np.float32)
    imp_scores = np.array([x["similarity"] for x in impostor_evals], dtype=np.float32)

    print(f"Total genuine pair evaluations: {len(gen_scores)}")
    print(f"Total impostor pair evaluations: {len(imp_scores)}")

    # 4. Statistical Distributions on Evaluation Subset
    print("\n[4/6] Analyzing evaluation subset score distributions...")
    gen_stats = {
        "count": len(gen_scores),
        "mean": round(float(np.mean(gen_scores)), 4),
        "std": round(float(np.std(gen_scores)), 4),
        "min": round(float(np.min(gen_scores)), 4),
        "max": round(float(np.max(gen_scores)), 4),
        "percentile_5": round(float(np.percentile(gen_scores, 5)), 4),
        "percentile_10": round(float(np.percentile(gen_scores, 10)), 4),
        "percentile_25": round(float(np.percentile(gen_scores, 25)), 4),
        "percentile_50": round(float(np.percentile(gen_scores, 50)), 4),
        "percentile_75": round(float(np.percentile(gen_scores, 75)), 4),
        "percentile_90": round(float(np.percentile(gen_scores, 90)), 4),
        "percentile_95": round(float(np.percentile(gen_scores, 95)), 4),
    }

    imp_stats = {
        "count": len(imp_scores),
        "mean": round(float(np.mean(imp_scores)), 4),
        "std": round(float(np.std(imp_scores)), 4),
        "min": round(float(np.min(imp_scores)), 4),
        "max": round(float(np.max(imp_scores)), 4),
        "percentile_50": round(float(np.percentile(imp_scores, 50)), 4),
        "percentile_90": round(float(np.percentile(imp_scores, 90)), 4),
        "percentile_95": round(float(np.percentile(imp_scores, 95)), 4),
        "percentile_99": round(float(np.percentile(imp_scores, 99)), 4),
    }

    separation_margin = round(gen_stats["mean"] - imp_stats["mean"], 4)

    # 5. Evaluate Frozen Thresholds (tau_match=0.62, tau_mismatch=0.47)
    print(f"\n[5/6] Evaluating frozen thresholds: tau_match={frozen_tau_match}, tau_mismatch={frozen_tau_mismatch}...")
    
    # Classify genuine pairs
    gen_match_count = int(np.sum(gen_scores >= frozen_tau_match))
    gen_mismatch_count = int(np.sum(gen_scores < frozen_tau_mismatch))  # False Rejection!
    gen_uncertain_count = len(gen_scores) - gen_match_count - gen_mismatch_count

    gen_match_pct = round(gen_match_count / len(gen_scores) * 100.0, 2)
    gen_uncertain_pct = round(gen_uncertain_count / len(gen_scores) * 100.0, 2)
    gen_mismatch_pct = round(gen_mismatch_count / len(gen_scores) * 100.0, 2)  # Effective FRR

    # Classify impostor pairs
    imp_match_count = int(np.sum(imp_scores >= frozen_tau_match))  # False Acceptance!
    imp_mismatch_count = int(np.sum(imp_scores < frozen_tau_mismatch))  # True Rejection
    imp_uncertain_count = len(imp_scores) - imp_match_count - imp_mismatch_count

    imp_match_pct = round(imp_match_count / len(imp_scores) * 100.0, 2)  # Effective FAR
    imp_uncertain_pct = round(imp_uncertain_count / len(imp_scores) * 100.0, 2)
    imp_mismatch_pct = round(imp_mismatch_count / len(imp_scores) * 100.0, 2)

    # Confidence intervals (Wilson score 95% CI)
    far_ci_low, far_ci_high = wilson_score_interval(imp_match_count, len(imp_scores))
    frr_ci_low, frr_ci_high = wilson_score_interval(gen_mismatch_count, len(gen_scores))
    gen_uncertain_ci_low, gen_uncertain_ci_high = wilson_score_interval(gen_uncertain_count, len(gen_scores))

    # 6. Per-Class Analysis
    print("\n[6/6] Computing per-class breakdown and ambiguity analysis...")
    per_class_summary: Dict[str, Any] = {}

    for cname in all_classes:
        c_gen = np.array(per_class_genuine[cname], dtype=np.float32)
        c_imp = np.array(per_class_impostor[cname], dtype=np.float32)

        c_gen_match = int(np.sum(c_gen >= frozen_tau_match))
        c_gen_mismatch = int(np.sum(c_gen < frozen_tau_mismatch))
        c_gen_uncertain = len(c_gen) - c_gen_match - c_gen_mismatch

        c_imp_match = int(np.sum(c_imp >= frozen_tau_match))
        c_imp_mismatch = int(np.sum(c_imp < frozen_tau_mismatch))
        c_imp_uncertain = len(c_imp) - c_imp_match - c_imp_mismatch

        per_class_summary[cname] = {
            "query_count": len(c_gen),
            "genuine_mean": round(float(np.mean(c_gen)), 4),
            "genuine_min": round(float(np.min(c_gen)), 4),
            "genuine_max": round(float(np.max(c_gen)), 4),
            "genuine_match_count": c_gen_match,
            "genuine_match_pct": round(c_gen_match / len(c_gen) * 100.0, 2),
            "genuine_uncertain_count": c_gen_uncertain,
            "genuine_uncertain_pct": round(c_gen_uncertain / len(c_gen) * 100.0, 2),
            "genuine_mismatch_count": c_gen_mismatch,
            "genuine_mismatch_pct": round(c_gen_mismatch / len(c_gen) * 100.0, 2),  # class FRR
            "impostor_mean": round(float(np.mean(c_imp)), 4),
            "impostor_max": round(float(np.max(c_imp)), 4),
            "impostor_match_count": c_imp_match,
            "impostor_match_pct": round(c_imp_match / len(c_imp) * 100.0, 2),  # class FAR
            "impostor_uncertain_count": c_imp_uncertain,
            "impostor_uncertain_pct": round(c_imp_uncertain / len(c_imp) * 100.0, 2),
            "impostor_mismatch_count": c_imp_mismatch,
            "impostor_mismatch_pct": round(c_imp_mismatch / len(c_imp) * 100.0, 2),
        }

    # Identify specific False Acceptances (Impostors >= tau_match)
    false_accepts = [x for x in impostor_evals if x["similarity"] >= frozen_tau_match]
    # Sort by similarity descending
    false_accepts.sort(key=lambda x: x["similarity"], reverse=True)

    # Identify specific False Rejections (Genuine < tau_mismatch)
    false_rejections = [x for x in genuine_evals if x["similarity"] < frozen_tau_mismatch]
    false_rejections.sort(key=lambda x: x["similarity"])

    # High confusion pairs: Impostors in UNCERTAIN or MATCH
    confused_pairs_count: Dict[Tuple[str, str], int] = {}
    for x in impostor_evals:
        if x["similarity"] >= frozen_tau_mismatch:
            pair = (x["true_class"], x["claimed_class"])
            confused_pairs_count[pair] = confused_pairs_count.get(pair, 0) + 1

    top_confused_pairs = [
        {"true_class": p[0], "claimed_class": p[1], "count": cnt}
        for p, cnt in sorted(confused_pairs_count.items(), key=lambda item: item[1], reverse=True)[:15]
    ]

    # Threshold sensitivity sweep on Evaluation subset
    sweep_eval: List[Dict[str, Any]] = []
    for tau_val in np.arange(0.50, 0.851, 0.01):
        tau = round(float(tau_val), 3)
        fa_cnt = int(np.sum(imp_scores >= tau))
        fr_cnt = int(np.sum(gen_scores < tau))
        far = round(fa_cnt / len(imp_scores) * 100.0, 2)
        frr = round(fr_cnt / len(gen_scores) * 100.0, 2)
        sweep_eval.append({
            "threshold": tau,
            "far_percent": far,
            "frr_percent": frr,
        })

    # Load calibration report to do direct side-by-side comparison
    calib_comparison = {}
    if calib_report_path.exists():
        with open(calib_report_path, "r", encoding="utf-8") as f:
            calib_rep = json.load(f)
        calib_comparison = {
            "calibration_subset": {
                "query_count": calib_rep["metadata"]["query_count"],
                "genuine_mean": calib_rep["distributions"]["genuine_same_class"]["mean"],
                "genuine_std": calib_rep["distributions"]["genuine_same_class"]["std"],
                "genuine_p5": calib_rep["distributions"]["genuine_same_class"]["percentile_5"],
                "impostor_mean": calib_rep["distributions"]["impostor_diff_class"]["mean"],
                "impostor_std": calib_rep["distributions"]["impostor_diff_class"]["std"],
                "impostor_p95": calib_rep["distributions"]["impostor_diff_class"]["percentile_95"],
                "separation_margin": calib_rep["distributions"]["separation_margin"],
                "tau_match": calib_rep["recommended_conservative_thresholds"]["tau_match"],
                "tau_mismatch": calib_rep["recommended_conservative_thresholds"]["tau_mismatch"],
            },
            "evaluation_subset": {
                "query_count": len(gen_scores),
                "genuine_mean": gen_stats["mean"],
                "genuine_std": gen_stats["std"],
                "genuine_p5": gen_stats["percentile_5"],
                "impostor_mean": imp_stats["mean"],
                "impostor_std": imp_stats["std"],
                "impostor_p95": imp_stats["percentile_95"],
                "separation_margin": separation_margin,
                "tau_match": frozen_tau_match,
                "tau_mismatch": frozen_tau_mismatch,
            },
            "deltas": {
                "delta_genuine_mean": round(gen_stats["mean"] - calib_rep["distributions"]["genuine_same_class"]["mean"], 4),
                "delta_impostor_mean": round(imp_stats["mean"] - calib_rep["distributions"]["impostor_diff_class"]["mean"], 4),
                "delta_separation_margin": round(separation_margin - calib_rep["distributions"]["separation_margin"], 4),
            }
        }

    report: Dict[str, Any] = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "evaluation_manifest": str(eval_manifest_path.relative_to(PROJECT_ROOT)),
            "query_count": len(eval_records),
            "reference_gallery_count": len(store.labels),
            "genuine_pair_evaluations": len(gen_scores),
            "impostor_pair_evaluations": len(imp_scores),
            "aggregation_metric": "Top-3 Mean Cosine Similarity",
            "frozen_tau_match": frozen_tau_match,
            "frozen_tau_mismatch": frozen_tau_mismatch,
            "device": device,
        },
        "score_distributions": {
            "genuine_same_class": gen_stats,
            "impostor_diff_class": imp_stats,
            "separation_margin": separation_margin,
        },
        "frozen_threshold_evaluation": {
            "system": "Three-Outcome Verification System",
            "thresholds": {
                "tau_match": frozen_tau_match,
                "tau_mismatch": frozen_tau_mismatch,
                "uncertain_zone": f"[{frozen_tau_mismatch:.2f}, {frozen_tau_match:.2f})",
            },
            "genuine_pairs": {
                "total_queries": len(gen_scores),
                "match": {
                    "count": gen_match_count,
                    "percent": gen_match_pct,
                },
                "uncertain": {
                    "count": gen_uncertain_count,
                    "percent": gen_uncertain_pct,
                    "confidence_interval_95": [round(gen_uncertain_ci_low * 100.0, 2), round(gen_uncertain_ci_high * 100.0, 2)],
                },
                "mismatch_false_rejection": {
                    "count": gen_mismatch_count,
                    "percent": gen_mismatch_pct,
                    "confidence_interval_95": [round(frr_ci_low * 100.0, 2), round(frr_ci_high * 100.0, 2)],
                },
            },
            "impostor_pairs": {
                "total_comparisons": len(imp_scores),
                "match_false_acceptance": {
                    "count": imp_match_count,
                    "percent": imp_match_pct,
                    "confidence_interval_95": [round(far_ci_low * 100.0, 2), round(far_ci_high * 100.0, 2)],
                },
                "uncertain": {
                    "count": imp_uncertain_count,
                    "percent": imp_uncertain_pct,
                },
                "mismatch_true_rejection": {
                    "count": imp_mismatch_count,
                    "percent": imp_mismatch_pct,
                },
            },
            "summary_metrics": {
                "effective_far_percent": imp_match_pct,
                "effective_frr_percent": gen_mismatch_pct,
                "genuine_coverage_match_percent": gen_match_pct,
                "inconclusive_rate_genuine_percent": gen_uncertain_pct,
                "inconclusive_rate_impostor_percent": imp_uncertain_pct,
            },
        },
        "comparison_calibration_vs_evaluation": calib_comparison,
        "per_class_breakdown": per_class_summary,
        "ambiguity_analysis": {
            "total_false_accepts": len(false_accepts),
            "total_false_rejections": len(false_rejections),
            "top_false_accept_examples": false_accepts[:10],
            "all_false_rejections": false_rejections,
            "top_confused_pairs_above_mismatch": top_confused_pairs,
        },
        "sample_size_and_confidence": {
            "total_evaluation_images": len(eval_records),
            "images_per_class_range": [min(len(v) for v in per_class_genuine.values()), max(len(v) for v in per_class_genuine.values())],
            "average_images_per_class": round(float(np.mean([len(v) for v in per_class_genuine.values()])), 1),
            "statistical_power_notes": (
                "With N=703 genuine queries, overall FRR has a 95% Wilson CI margin of approximately +-1.5%. "
                "With N=15,466 impostor comparisons, overall FAR has a 95% Wilson CI margin of approximately +-0.2%. "
                "However, per-class sample sizes range from 16 to 75 images, meaning single image outcomes represent "
                "1.3% to 6.3% of per-class error metrics. Per-class metrics indicate trends rather than high-precision estimates."
            ),
        },
        "sensitivity_sweep": sweep_eval,
    }

    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[Done] Independent validation report written to {output_report_path}")
    print(f"Genuine Mean: {gen_stats['mean']:.4f} +/- {gen_stats['std']:.4f}")
    print(f"Impostor Mean: {imp_stats['mean']:.4f} +/- {imp_stats['std']:.4f}")
    print(f"Separation Margin: {separation_margin:.4f}")
    print(f"Effective FAR: {imp_match_pct:.2f}% (95% CI: [{far_ci_low*100:.2f}%, {far_ci_high*100:.2f}%])")
    print(f"Effective FRR: {gen_mismatch_pct:.2f}% (95% CI: [{frr_ci_low*100:.2f}%, {frr_ci_high*100:.2f}%])")
    print(f"Genuine MATCH: {gen_match_pct:.2f}%, UNCERTAIN: {gen_uncertain_pct:.2f}%, MISMATCH: {gen_mismatch_pct:.2f}%")
    print(f"Impostor MISMATCH: {imp_mismatch_pct:.2f}%, UNCERTAIN: {imp_uncertain_pct:.2f}%, MATCH: {imp_match_pct:.2f}%")
    print("=" * 80)

    return report


if __name__ == "__main__":
    run_independent_validation()

