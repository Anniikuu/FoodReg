"""Build precomputed DINOv2 reference embeddings cache for food image verification (Phase 7.3).

Selects 15-20 representative verified reference images per class from train_manifest.csv,
supplements with any developer-approved images explicitly marked reference-eligible,
extracts L2-normalized 384-dimensional DINOv2 ViT-S/14 embeddings, and persists to a binary
cache file with manifest integrity hashing for reproducibility.
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CLASS_INDICES_PATH,
    DEVICE,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MIN_REFERENCES,
    DINOV2_TARGET_REFS_PER_CLASS,
    FEEDBACK_APPROVED_MANIFEST,
    REFERENCE_CACHE_DIR,
    REFERENCE_EMBEDDINGS_PATH,
    TRAIN_MANIFEST_PATH,
)
from feedback.manager import load_reference_eligible_records

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_dinov2_transform() -> transforms.Compose:
    """Benchmark-verified DINOv2 evaluation transform."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_dinov2_model(device: str = DEVICE) -> torch.nn.Module:
    """Load DINOv2 ViT-S/14 from local torch hub cache without downloading."""
    hub_dir = Path(torch.hub.get_dir())
    local_repo = hub_dir / "facebookresearch_dinov2_main"
    if local_repo.exists():
        model = torch.hub.load(str(local_repo), "dinov2_vits14", source="local")
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.to(device)
    model.eval()
    return model


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file if it exists."""
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_manifest_composite_hash(
    train_manifest: Path = TRAIN_MANIFEST_PATH,
    approved_manifest: Path = FEEDBACK_APPROVED_MANIFEST,
) -> str:
    """Generate deterministic hash combining the source manifests."""
    train_hash = compute_file_sha256(train_manifest)
    app_hash = compute_file_sha256(approved_manifest)
    combined = f"train:{train_hash}|approved:{app_hash}".encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def select_reference_records(
    target_per_class: int = DINOV2_TARGET_REFS_PER_CLASS,
    seed: int = 42,
    train_manifest: Path = TRAIN_MANIFEST_PATH,
    approved_manifest: Path = FEEDBACK_APPROVED_MANIFEST,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Deterministically select verified reference image candidates across all 23 classes."""
    # 1. Load canonical class list
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices = json.load(f)
    all_classes = sorted(list(class_indices["class_to_idx"].keys()))

    # 2. Load train manifest records
    train_records_by_class: Dict[str, List[Dict[str, Any]]] = {c: [] for c in all_classes}
    with open(train_manifest, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cname = row.get("canonical_class")
            if cname in train_records_by_class:
                train_records_by_class[cname].append({
                    "image_id": row.get("image_id", Path(row["image_path"]).stem),
                    "image_path": row["image_path"],
                    "canonical_class": cname,
                    "source_type": "train_manifest",
                    "provenance": "Phase 4 Verified Training Baseline",
                })

    # 3. Load approved feedback records explicitly marked eligible
    approved_eligible = load_reference_eligible_records(approved_manifest)
    approved_by_class: Dict[str, List[Dict[str, Any]]] = {c: [] for c in all_classes}
    for row in approved_eligible:
        cname = row.get("user_canonical_class")
        if cname in approved_by_class:
            approved_by_class[cname].append({
                "image_id": row.get("submission_id"),
                "image_path": row.get("approved_image_path"),
                "canonical_class": cname,
                "source_type": "approved_feedback",
                "provenance": f"Curated Feedback Submission {row.get('submission_id')}",
            })

    # 4. Deterministically select references per class
    rng = random.Random(seed)
    selected_records: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}

    for cname in all_classes:
        train_pool = list(train_records_by_class[cname])
        rng.shuffle(train_pool)

        # Incorporate approved feedback if present
        curated_pool = list(approved_by_class[cname])

        # Curated images take priority, filled with train images up to target
        chosen_curated = curated_pool[:target_per_class]
        needed_train = target_per_class - len(chosen_curated)
        chosen_train = train_pool[:needed_train]

        class_refs = chosen_curated + chosen_train
        selected_records.extend(class_refs)
        class_counts[cname] = len(class_refs)

    return selected_records, class_counts


def build_and_save_reference_embeddings(
    output_path: Path = REFERENCE_EMBEDDINGS_PATH,
    target_per_class: int = DINOV2_TARGET_REFS_PER_CLASS,
    seed: int = 42,
    device: str = DEVICE,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Extract and save reference embeddings for food recognition verification."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Select reference images
    records, class_counts = select_reference_records(
        target_per_class=target_per_class,
        seed=seed,
    )

    if not records:
        raise ValueError("No eligible reference records found to extract embeddings.")

    # 2. Load DINOv2 model
    print(f"[1/4] Loading DINOv2 ViT-S/14 on device '{device}'...")
    model = load_dinov2_model(device=device)
    transform = get_dinov2_transform()

    # 3. Extract embeddings
    print(f"[2/4] Extracting embeddings for {len(records)} reference images across 23 classes...")
    all_embeddings: List[np.ndarray] = []
    labels: List[str] = []
    image_ids: List[str] = []
    image_paths: List[str] = []
    source_types: List[str] = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        tensors = []
        valid_batch_records = []

        for rec in batch:
            rel_path = rec["image_path"]
            full_path = PROJECT_ROOT / rel_path
            if not full_path.exists():
                print(f"Warning: Reference image not found: {full_path}")
                continue
            try:
                with Image.open(full_path) as img:
                    rgb_img = img.convert("RGB")
                    tensor = transform(rgb_img)
                    tensors.append(tensor)
                    valid_batch_records.append(rec)
            except Exception as e:
                print(f"Warning: Failed to load image {full_path}: {e}")
                continue

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = model(batch_tensor)
            emb = F.normalize(emb, p=2, dim=-1)
            emb_np = emb.cpu().numpy().astype(np.float32)

        all_embeddings.append(emb_np)
        for rec in valid_batch_records:
            labels.append(rec["canonical_class"])
            image_ids.append(rec["image_id"])
            image_paths.append(rec["image_path"])
            source_types.append(rec["source_type"])

    final_embeddings = np.concatenate(all_embeddings, axis=0)

    # 4. Verify embedding constraints
    assert final_embeddings.shape[1] == DINOV2_EMBEDDING_DIM, (
        f"Expected dimension {DINOV2_EMBEDDING_DIM}, got {final_embeddings.shape[1]}"
    )
    norms = np.linalg.norm(final_embeddings, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), "Embeddings are not unit normalized!"

    # 5. Composite manifest hash for reproducibility & staleness detection
    comp_hash = compute_manifest_composite_hash()

    print(f"[3/4] Saving reference cache to {output_path}...")
    np.savez_compressed(
        output_path,
        embeddings=final_embeddings,
        labels=np.array(labels, dtype=object),
        image_ids=np.array(image_ids, dtype=object),
        image_paths=np.array(image_paths, dtype=object),
        source_types=np.array(source_types, dtype=object),
        manifest_hash=np.array(comp_hash),
        created_at=np.array(datetime.now().isoformat()),
        class_counts=np.array(json.dumps(class_counts)),
        num_classes=np.array(len(class_counts)),
    )

    summary = {
        "status": "success",
        "output_path": str(output_path),
        "total_references": int(len(labels)),
        "embedding_dimension": int(final_embeddings.shape[1]),
        "classes_represented": int(len(set(labels))),
        "class_counts": class_counts,
        "manifest_hash": comp_hash,
        "device": device,
    }

    print(f"[4/4] Done! Built reference cache with {len(labels)} images across {len(class_counts)} classes.")
    return summary


if __name__ == "__main__":
    summary = build_and_save_reference_embeddings()
    print(json.dumps(summary, indent=2))

