"""Controlled Food Image Similarity Benchmark: MobileNetV2 vs DINOv2 ViT-S/14.

Evaluates:
- Top-1 Retrieval Accuracy & Recall@5
- Same-class vs Different-class Cosine Similarity Distributions
- Verification ROC-AUC, FAR, and FRR
- Group-isolated Calibration (threshold selection) vs Evaluation
- Deterministic Robustness to visual perturbations
- Resource utilization (Latency, VRAM, Storage)
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CLASS_INDICES_PATH,
    MODEL_OUTPUT_PATH,
    NUM_CLASSES,
)
from models.mobilenet import build_mobilenetv2_model, load_checkpoint

EXP_DIR = PROJECT_ROOT / "experiments" / "phase7_similarity"
GALLERY_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "train_manifest.csv"
CALIB_MANIFEST_PATH = EXP_DIR / "val_calibration_manifest.csv"
EVAL_MANIFEST_PATH = EXP_DIR / "val_evaluation_manifest.csv"
RESULTS_JSON_PATH = EXP_DIR / "benchmark_results.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transform() -> transforms.Compose:
    """Deterministic evaluation preprocessing: 224x224, ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_manifest_records(manifest_path: Path) -> List[Dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_roc_auc_mann_whitney(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC computation using Mann-Whitney U rank-sum (handles ties)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.0

    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(all_scores) + 1)

    unique_vals, inverse, counts = np.unique(all_scores, return_inverse=True, return_counts=True)
    tie_mask = counts > 1
    if np.any(tie_mask):
        for i, count in enumerate(counts):
            if count > 1:
                ranks[inverse == i] = ranks[inverse == i].mean()

    auc = (ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


class MobileNetV2FeatureExtractor:
    """Extracts 1280-d penultimate pooled embeddings from fine-tuned MobileNetV2."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.dim = 1280
        t0 = time.perf_counter()
        self.model = build_mobilenetv2_model(num_classes=NUM_CLASSES)
        load_checkpoint(MODEL_OUTPUT_PATH, model=self.model, device=self.device)
        self.model.to(self.device)
        self.model.eval()
        self.load_time_sec = time.perf_counter() - t0

    def extract_batch(self, tensors: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.model.features(tensors)
            pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
            emb = F.normalize(pooled, p=2, dim=-1)
        return emb

    def verify_classification_integrity(self) -> bool:
        """Verify feature extraction pooling exactly matches model forward pass."""
        x = torch.randn(2, 3, 224, 224, device=self.device)
        with torch.no_grad():
            feat = self.model.features(x)
            pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
            logits_pooled = self.model.classifier(pooled)
            logits_full = self.model(x)
        diff = (logits_full - logits_pooled).abs().max().item()
        return diff < 1e-5


class DINOv2FeatureExtractor:
    """Extracts 384-d CLS token embeddings from DINOv2 ViT-S/14."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.dim = 384
        t0 = time.perf_counter()
        # Load from PyTorch Hub using cached repository & weights
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.model.to(self.device)
        self.model.eval()
        self.load_time_sec = time.perf_counter() - t0

    def extract_batch(self, tensors: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb = self.model(tensors)  # (B, 384)
            emb = F.normalize(emb, p=2, dim=-1)
        return emb


def load_pil_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            return img.convert("RGBA").convert("RGB")
        return img.convert("RGB")


def extract_manifest_embeddings(
    records: List[Dict[str, str]],
    extractor: Any,
    batch_size: int = 16,
    device: str = "cuda",
    transform_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
) -> Tuple[np.ndarray, List[str], float, float]:
    """Extract L2-normalized embeddings for manifest records.

    Returns:
        embeddings: (N, D) float32 numpy array
        labels: list of canonical class names
        avg_latency_ms: extraction time per image in milliseconds
        peak_vram_mb: peak memory in MB
    """
    base_transform = get_image_transform()
    all_embeddings = []
    labels = []

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    num_records = len(records)

    for i in range(0, num_records, batch_size):
        batch_records = records[i : i + batch_size]
        tensors = []
        for r in batch_records:
            full_path = PROJECT_ROOT / r["image_path"]
            img = load_pil_image(full_path)
            if transform_fn is not None:
                img = transform_fn(img)
            tensors.append(base_transform(img))
            labels.append(r["canonical_class"])

        batch_tensor = torch.stack(tensors).to(device)
        emb = extractor.extract_batch(batch_tensor)
        all_embeddings.append(emb.cpu().numpy())

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_vram_mb = 0.0

    total_time = time.perf_counter() - t_start
    avg_latency_ms = (total_time / num_records) * 1000.0
    embeddings_matrix = np.concatenate(all_embeddings, axis=0)

    return embeddings_matrix, labels, avg_latency_ms, peak_vram_mb


def compute_similarity_metrics(
    query_embeddings: np.ndarray,
    query_labels: List[str],
    gallery_embeddings: np.ndarray,
    gallery_labels: List[str],
    class_list: List[str],
) -> Dict[str, Any]:
    """Compute cosine similarity, Top-1, Recall@5, distributions, and verification pairs."""
    # Dot product of L2-normalized embeddings gives exact cosine similarities: (N_query, N_gallery)
    sim_matrix = np.dot(query_embeddings, gallery_embeddings.T)

    gallery_labels_arr = np.array(gallery_labels)
    query_labels_arr = np.array(query_labels)
    n_queries = len(query_labels)

    top1_correct = 0
    recall5_correct = 0

    same_class_similarities = []
    diff_class_similarities = []

    # Verification scoring: for each query and each class c, score = max similarity to gallery items of class c
    # genuine scores: class == query_class; impostor scores: class != query_class
    genuine_scores = []
    impostor_scores = []

    # Per-class accumulators
    per_class_data: Dict[str, Dict[str, Any]] = {
        c: {"total": 0, "top1_correct": 0, "recall5_correct": 0, "same_sims": [], "diff_sims": []}
        for c in class_list
    }

    # Pre-index gallery indices by class for fast verification scoring
    class_to_gallery_indices = {c: np.where(gallery_labels_arr == c)[0] for c in class_list}

    for i in range(n_queries):
        q_label = query_labels_arr[i]
        sims = sim_matrix[i]

        # Top-1 and Top-5
        top_indices = np.argsort(sims)[::-1][:5]
        top_labels = gallery_labels_arr[top_indices]

        is_top1 = (top_labels[0] == q_label)
        is_recall5 = (q_label in top_labels)

        if is_top1:
            top1_correct += 1
        if is_recall5:
            recall5_correct += 1

        # Same vs diff gallery similarities
        same_mask = (gallery_labels_arr == q_label)
        diff_mask = ~same_mask

        max_same = float(np.max(sims[same_mask])) if np.any(same_mask) else 0.0
        max_diff = float(np.max(sims[diff_mask])) if np.any(diff_mask) else 0.0

        same_class_similarities.append(max_same)
        diff_class_similarities.append(max_diff)

        # Verification score across all 23 classes
        for c in class_list:
            c_indices = class_to_gallery_indices[c]
            c_score = float(np.max(sims[c_indices]))
            if c == q_label:
                genuine_scores.append(c_score)
            else:
                impostor_scores.append(c_score)

        # Per-class accumulation
        pc = per_class_data[q_label]
        pc["total"] += 1
        if is_top1:
            pc["top1_correct"] += 1
        if is_recall5:
            pc["recall5_correct"] += 1
        pc["same_sims"].append(max_same)
        pc["diff_sims"].append(max_diff)

    top1_acc = (top1_correct / n_queries) * 100.0
    recall5_acc = (recall5_correct / n_queries) * 100.0

    genuine_arr = np.array(genuine_scores)
    impostor_arr = np.array(impostor_scores)

    y_true = np.concatenate([np.ones_like(genuine_arr), np.zeros_like(impostor_arr)])
    y_score = np.concatenate([genuine_arr, impostor_arr])
    roc_auc = compute_roc_auc_mann_whitney(y_true, y_score)

    same_arr = np.array(same_class_similarities)
    diff_arr = np.array(diff_class_similarities)

    per_class_summary = {}
    for c in class_list:
        p = per_class_data[c]
        tot = p["total"]
        if tot > 0:
            per_class_summary[c] = {
                "count": tot,
                "top1_accuracy": round((p["top1_correct"] / tot) * 100.0, 2),
                "recall5_accuracy": round((p["recall5_correct"] / tot) * 100.0, 2),
                "mean_same_similarity": round(float(np.mean(p["same_sims"])), 4),
                "mean_diff_similarity": round(float(np.mean(p["diff_sims"])), 4),
                "margin": round(float(np.mean(p["same_sims"]) - np.mean(p["diff_sims"])), 4),
            }

    return {
        "num_queries": n_queries,
        "top1_accuracy": round(top1_acc, 2),
        "recall_at_1": round(top1_acc, 2),
        "recall_at_5": round(recall5_acc, 2),
        "roc_auc": round(roc_auc, 4),
        "same_class_stats": {
            "mean": round(float(np.mean(same_arr)), 4),
            "std": round(float(np.std(same_arr)), 4),
            "median": round(float(np.median(same_arr)), 4),
            "min": round(float(np.min(same_arr)), 4),
            "max": round(float(np.max(same_arr)), 4),
        },
        "diff_class_stats": {
            "mean": round(float(np.mean(diff_arr)), 4),
            "std": round(float(np.std(diff_arr)), 4),
            "median": round(float(np.median(diff_arr)), 4),
            "min": round(float(np.min(diff_arr)), 4),
            "max": round(float(np.max(diff_arr)), 4),
        },
        "mean_margin": round(float(np.mean(same_arr) - np.mean(diff_arr)), 4),
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "per_class": per_class_summary,
    }


def calibrate_thresholds(genuine_scores: List[float], impostor_scores: List[float]) -> Dict[str, float]:
    """Find operating thresholds on the calibration subset: EER, FAR=1%, and FAR=5%."""
    gen = np.array(genuine_scores)
    imp = np.array(impostor_scores)

    # Search across potential thresholds
    thresholds = np.linspace(min(imp.min(), gen.min()), max(imp.max(), gen.max()), 1000)

    best_eer_tau = thresholds[0]
    min_diff = 1.0

    tau_far1 = None
    tau_far5 = None

    for tau in thresholds:
        far = np.mean(imp >= tau)
        frr = np.mean(gen < tau)

        if abs(far - frr) < min_diff:
            min_diff = abs(far - frr)
            best_eer_tau = tau

        if far <= 0.05 and tau_far5 is None:
            tau_far5 = tau

        if far <= 0.01 and tau_far1 is None:
            tau_far1 = tau

    if tau_far5 is None:
        tau_far5 = thresholds[-1]
    if tau_far1 is None:
        tau_far1 = thresholds[-1]

    return {
        "eer_threshold": round(float(best_eer_tau), 4),
        "far1_threshold": round(float(tau_far1), 4),
        "far5_threshold": round(float(tau_far5), 4),
    }


def evaluate_threshold(genuine_scores: List[float], impostor_scores: List[float], tau: float) -> Dict[str, float]:
    gen = np.array(genuine_scores)
    imp = np.array(impostor_scores)

    tp = np.sum(gen >= tau)
    fn = np.sum(gen < tau)
    fp = np.sum(imp >= tau)
    tn = np.sum(imp < tau)

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "threshold": round(float(tau), 4),
        "far_percent": round(float(far * 100.0), 2),
        "frr_percent": round(float(frr * 100.0), 2),
        "precision_percent": round(float(precision * 100.0), 2),
        "recall_percent": round(float(recall * 100.0), 2),
    }


def get_robustness_transforms() -> Dict[str, Callable[[Image.Image], Image.Image]]:
    """Deterministic Pillow-based image perturbation functions."""
    def apply_shadow(img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=float)
        h, w, _ = arr.shape
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        xx, yy = np.meshgrid(x, y)
        mask = 1.0 - 0.5 * ((xx + yy) / 2.0)
        arr_shadow = np.clip(arr * mask[:, :, np.newaxis], 0, 255).astype(np.uint8)
        return Image.fromarray(arr_shadow)

    def apply_combined(img: Image.Image) -> Image.Image:
        im = ImageEnhance.Brightness(img).enhance(0.85)
        im = ImageEnhance.Contrast(im).enhance(1.15)
        return im.filter(ImageFilter.GaussianBlur(radius=1.0))

    return {
        "brightness_inc_30": lambda img: ImageEnhance.Brightness(img).enhance(1.30),
        "brightness_dec_30": lambda img: ImageEnhance.Brightness(img).enhance(0.70),
        "contrast_inc_30": lambda img: ImageEnhance.Contrast(img).enhance(1.30),
        "contrast_dec_30": lambda img: ImageEnhance.Contrast(img).enhance(0.70),
        "shadow_gradient_50": apply_shadow,
        "mild_blur_radius_2": lambda img: img.filter(ImageFilter.GaussianBlur(radius=2.0)),
        "rotation_plus_15": lambda img: img.rotate(15, resample=Image.Resampling.BICUBIC),
        "rotation_minus_15": lambda img: img.rotate(-15, resample=Image.Resampling.BICUBIC),
        "combined_lighting_blur": apply_combined,
    }


def run_benchmark(device: str = "cuda") -> Dict[str, Any]:
    print(f"Starting Phase 7.2 Food Image Similarity Benchmark on {device}...")
    t_bench_start = time.perf_counter()

    # Load manifests
    gallery_records = load_manifest_records(GALLERY_MANIFEST_PATH)
    calib_records = load_manifest_records(CALIB_MANIFEST_PATH)
    eval_records = load_manifest_records(EVAL_MANIFEST_PATH)

    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices_data = json.load(f)
    class_list = sorted(list(class_indices_data["class_to_idx"].keys()))

    print(f"Gallery images: {len(gallery_records)}")
    print(f"Calibration queries: {len(calib_records)}")
    print(f"Evaluation queries: {len(eval_records)}")

    # Initialize Extractors
    print("\n--- Initializing Model A: MobileNetV2 (Stage B fine-tuned) ---")
    mobilenet_extractor = MobileNetV2FeatureExtractor(device=device)
    assert mobilenet_extractor.verify_classification_integrity(), "Classification integrity check failed!"
    print(f"Loaded MobileNetV2 in {mobilenet_extractor.load_time_sec:.2f}s (Integrity: VERIFIED)")

    print("\n--- Initializing Model B: DINOv2 ViT-S/14 (Pretrained) ---")
    dinov2_extractor = DINOv2FeatureExtractor(device=device)
    print(f"Loaded DINOv2 in {dinov2_extractor.load_time_sec:.2f}s")

    models_config = {
        "MobileNetV2": {
            "extractor": mobilenet_extractor,
            "dim": 1280,
            "load_time": mobilenet_extractor.load_time_sec,
        },
        "DINOv2_ViTS14": {
            "extractor": dinov2_extractor,
            "dim": 384,
            "load_time": dinov2_extractor.load_time_sec,
        },
    }

    results: Dict[str, Any] = {
        "benchmark_metadata": {
            "device": device,
            "random_seed": 42,
            "gallery_size": len(gallery_records),
            "calibration_queries": len(calib_records),
            "evaluation_queries": len(eval_records),
            "classes_evaluated": len(class_list),
            "input_resolution": [224, 224],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
    }

    # Run for each model
    for model_name, cfg in models_config.items():
        print(f"\n=======================================================")
        print(f"Benchmarking Model: {model_name} ({cfg['dim']} dims)")
        print(f"=======================================================")
        extractor = cfg["extractor"]

        # 1. Gallery Embeddings
        print(f"Extracting {len(gallery_records)} gallery embeddings...")
        g_emb, g_labels, g_lat, g_vram = extract_manifest_embeddings(
            gallery_records, extractor, batch_size=16, device=device
        )
        print(f"  Gallery latency: {g_lat:.2f} ms/img | Peak VRAM: {g_vram:.1f} MB")

        # 2. Calibration Queries
        print(f"Extracting {len(calib_records)} calibration query embeddings...")
        c_emb, c_labels, c_lat, c_vram = extract_manifest_embeddings(
            calib_records, extractor, batch_size=16, device=device
        )

        # 3. Evaluation Queries
        print(f"Extracting {len(eval_records)} evaluation query embeddings...")
        e_emb, e_labels, e_lat, e_vram = extract_manifest_embeddings(
            eval_records, extractor, batch_size=16, device=device
        )
        print(f"  Query latency: {e_lat:.2f} ms/img | Peak VRAM: {e_vram:.1f} MB")

        # Embedding storage size (float32 array)
        storage_mb_gallery = g_emb.nbytes / (1024**2)
        storage_mb_eval = e_emb.nbytes / (1024**2)

        # 4. Calibration Evaluation & Threshold Selection
        calib_metrics = compute_similarity_metrics(c_emb, c_labels, g_emb, g_labels, class_list)
        calibrated_taus = calibrate_thresholds(
            calib_metrics["genuine_scores"], calib_metrics["impostor_scores"]
        )
        print(f"  Calibrated Thresholds (on Calibration Subset): {calibrated_taus}")

        # 5. Evaluation Subset Evaluation (using calibrated thresholds)
        eval_metrics = compute_similarity_metrics(e_emb, e_labels, g_emb, g_labels, class_list)

        tau_eer_eval = evaluate_threshold(
            eval_metrics["genuine_scores"], eval_metrics["impostor_scores"], calibrated_taus["eer_threshold"]
        )
        tau_far1_eval = evaluate_threshold(
            eval_metrics["genuine_scores"], eval_metrics["impostor_scores"], calibrated_taus["far1_threshold"]
        )
        tau_far5_eval = evaluate_threshold(
            eval_metrics["genuine_scores"], eval_metrics["impostor_scores"], calibrated_taus["far5_threshold"]
        )

        print(f"  Evaluation Top-1 Accuracy: {eval_metrics['top1_accuracy']}%")
        print(f"  Evaluation Recall@5: {eval_metrics['recall_at_5']}%")
        print(f"  Evaluation ROC-AUC: {eval_metrics['roc_auc']}")
        print(f"  Evaluation at EER Threshold ({calibrated_taus['eer_threshold']}): FAR={tau_eer_eval['far_percent']}%, FRR={tau_eer_eval['frr_percent']}%")

        # 6. Robustness Evaluation on Evaluation Subset
        print(f"  Running Robustness Evaluation (9 perturbations on {len(eval_records)} eval queries)...")
        robustness_transforms = get_robustness_transforms()
        robustness_results = {}

        clean_top1 = eval_metrics["top1_accuracy"]

        for pert_name, t_func in robustness_transforms.items():
            pert_emb, pert_labels, _, _ = extract_manifest_embeddings(
                eval_records, extractor, batch_size=16, device=device, transform_fn=t_func
            )
            pert_metrics = compute_similarity_metrics(pert_emb, pert_labels, g_emb, g_labels, class_list)
            pert_top1 = pert_metrics["top1_accuracy"]
            retention_pct = round((pert_top1 / clean_top1) * 100.0, 2) if clean_top1 > 0 else 0.0

            robustness_results[pert_name] = {
                "top1_accuracy": pert_top1,
                "recall_at_5": pert_metrics["recall_at_5"],
                "mean_same_similarity": pert_metrics["same_class_stats"]["mean"],
                "accuracy_retention_percent": retention_pct,
            }
            print(f"    - {pert_name:24s}: Top-1={pert_top1:5.2f}% (Retention: {retention_pct:5.1f}%)")

        # Strip raw score lists from final saved json to keep file compact
        del calib_metrics["genuine_scores"]
        del calib_metrics["impostor_scores"]
        del eval_metrics["genuine_scores"]
        del eval_metrics["impostor_scores"]

        results["models"][model_name] = {
            "architecture": model_name,
            "embedding_dimension": cfg["dim"],
            "resource_measurements": {
                "model_load_time_sec": round(cfg["load_time"], 3),
                "extraction_latency_ms_per_image": round(e_lat, 2),
                "peak_gpu_vram_mb": round(max(g_vram, e_vram), 1),
                "gallery_storage_mb": round(storage_mb_gallery, 3),
                "evaluation_storage_mb": round(storage_mb_eval, 3),
            },
            "calibration_subset_performance": {
                "top1_accuracy": calib_metrics["top1_accuracy"],
                "recall_at_5": calib_metrics["recall_at_5"],
                "roc_auc": calib_metrics["roc_auc"],
                "same_class_stats": calib_metrics["same_class_stats"],
                "diff_class_stats": calib_metrics["diff_class_stats"],
                "mean_margin": calib_metrics["mean_margin"],
                "calibrated_thresholds": calibrated_taus,
            },
            "evaluation_subset_performance": {
                "top1_accuracy": eval_metrics["top1_accuracy"],
                "recall_at_5": eval_metrics["recall_at_5"],
                "roc_auc": eval_metrics["roc_auc"],
                "same_class_stats": eval_metrics["same_class_stats"],
                "diff_class_stats": eval_metrics["diff_class_stats"],
                "mean_margin": eval_metrics["mean_margin"],
                "threshold_evaluations": {
                    "at_eer_threshold": tau_eer_eval,
                    "at_far1_threshold": tau_far1_eval,
                    "at_far5_threshold": tau_far5_eval,
                },
                "per_class": eval_metrics["per_class"],
            },
            "robustness_evaluation": robustness_results,
        }

    total_bench_runtime = time.perf_counter() - t_bench_start
    results["benchmark_metadata"]["total_runtime_seconds"] = round(total_bench_runtime, 2)
    print(f"\nBenchmark completed successfully in {total_bench_runtime:.2f} seconds.")

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved complete benchmark results to: {RESULTS_JSON_PATH}")

    return results


if __name__ == "__main__":
    device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    run_benchmark(device=device_arg)

