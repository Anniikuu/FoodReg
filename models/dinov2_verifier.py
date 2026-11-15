"""DINOv2 Image Similarity Verifier for Food Recognition (Phase 7.3).

Provides second-stage image-to-image similarity verification against class-specific
reference exemplars using self-supervised DINOv2 ViT-S/14 features.

Key Invariants:
- Evaluates similarity strictly against reference images of the selected/claimed class.
- Uses Top-3 mean cosine similarity for robust reference comparison.
- Evaluates against conservative operating thresholds without overriding user choices.
- Four distinct outcome states: MATCH, UNCERTAIN, MISMATCH, INSUFFICIENT_REFERENCES.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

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
    DEVICE,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MIN_REFERENCES,
    DINOV2_TAU_MATCH,
    DINOV2_TAU_MISMATCH,
    REFERENCE_EMBEDDINGS_PATH,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_dinov2_transform() -> transforms.Compose:
    """Benchmark-verified DINOv2 evaluation preprocessing transform."""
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


class ReferenceEmbeddingStore:
    """Container for precomputed DINOv2 reference embeddings."""

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = Path(cache_path) if cache_path is not None else REFERENCE_EMBEDDINGS_PATH
        self.is_loaded = False
        self.embeddings: np.ndarray = np.empty((0, DINOV2_EMBEDDING_DIM), dtype=np.float32)
        self.labels: np.ndarray = np.empty((0,), dtype=object)
        self.image_ids: np.ndarray = np.empty((0,), dtype=object)
        self.image_paths: np.ndarray = np.empty((0,), dtype=object)
        self.source_types: np.ndarray = np.empty((0,), dtype=object)
        self.manifest_hash: str = ""
        self.created_at: str = ""
        self.class_counts: Dict[str, int] = {}
        self.class_index_map: Dict[str, np.ndarray] = {}

        if self.cache_path.exists():
            self.load()

    def load(self) -> bool:
        """Load reference embeddings from compressed .npz archive."""
        if not self.cache_path.exists():
            self.is_loaded = False
            return False
        try:
            data = np.load(self.cache_path, allow_pickle=True)
            self.embeddings = data["embeddings"].astype(np.float32)
            self.labels = data["labels"].astype(str)
            self.image_ids = data["image_ids"].astype(str)
            self.image_paths = data["image_paths"].astype(str)
            self.source_types = data["source_types"].astype(str)
            self.manifest_hash = str(data["manifest_hash"])
            self.created_at = str(data["created_at"])

            try:
                self.class_counts = json.loads(str(data["class_counts"]))
            except Exception:
                self.class_counts = {}

            # Build fast lookup indices per class
            self.class_index_map = {}
            unique_labels = np.unique(self.labels)
            for c in unique_labels:
                self.class_index_map[c] = np.where(self.labels == c)[0]

            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Warning: Failed to load reference embeddings from {self.cache_path}: {e}")
            self.is_loaded = False
            return False

    def get_class_embeddings(self, canonical_class: str) -> np.ndarray:
        """Retrieve L2-normalized reference embeddings for the given canonical class."""
        if not self.is_loaded or canonical_class not in self.class_index_map:
            return np.empty((0, DINOV2_EMBEDDING_DIM), dtype=np.float32)
        indices = self.class_index_map[canonical_class]
        return self.embeddings[indices]

    def get_class_reference_count(self, canonical_class: str) -> int:
        """Return the number of eligible reference images for a class."""
        if not self.is_loaded or canonical_class not in self.class_index_map:
            return 0
        return len(self.class_index_map[canonical_class])


class DINOv2Verifier:
    """Second-stage image-to-image similarity verifier."""

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        store: Optional[ReferenceEmbeddingStore] = None,
        device: str = DEVICE,
        tau_match: float = DINOV2_TAU_MATCH,
        tau_mismatch: float = DINOV2_TAU_MISMATCH,
        min_references: int = DINOV2_MIN_REFERENCES,
    ):
        self.device = device
        self.model = model if model is not None else load_dinov2_model(device=self.device)
        self.store = store if store is not None else ReferenceEmbeddingStore()
        self.transform = get_dinov2_transform()
        self.tau_match = tau_match
        self.tau_mismatch = tau_mismatch
        self.min_references = min_references

    def extract_embedding(
        self,
        image_input: Union[Image.Image, bytes, io.BytesIO, torch.Tensor],
    ) -> np.ndarray:
        """Extract a 384-dimensional L2-normalized embedding for an input image.

        Parameters
        ----------
        image_input : Union[Image.Image, bytes, io.BytesIO, torch.Tensor]
            Input image representation.

        Returns
        -------
        np.ndarray
            L2-normalized 1D float32 numpy array of shape (384,).
        """
        if isinstance(image_input, torch.Tensor):
            tensor = image_input
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.to(self.device)
        else:
            if isinstance(image_input, bytes):
                img = Image.open(io.BytesIO(image_input))
            elif isinstance(image_input, io.BytesIO):
                img = Image.open(image_input)
            elif isinstance(image_input, Image.Image):
                img = image_input
            else:
                raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            emb = self.model(tensor)
            emb = F.normalize(emb, p=2, dim=-1)
            emb_np = emb.squeeze(0).cpu().numpy().astype(np.float32)

        return emb_np

    def verify(
        self,
        image_input: Union[Image.Image, bytes, io.BytesIO, torch.Tensor, np.ndarray],
        claimed_canonical_class: str,
        tau_match: Optional[float] = None,
        tau_mismatch: Optional[float] = None,
        min_references: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Verify whether an image visually resembles reference exemplars of the claimed class.

        Parameters
        ----------
        image_input : Union[Image.Image, bytes, io.BytesIO, torch.Tensor, np.ndarray]
            Image to verify, or pre-extracted (384,) embedding.
        claimed_canonical_class : str
            Canonical class name chosen or confirmed by the user.
        tau_match : Optional[float]
            Optional custom match threshold (default: self.tau_match).
        tau_mismatch : Optional[float]
            Optional custom mismatch threshold (default: self.tau_mismatch).
        min_references : Optional[int]
            Minimum required references before making a definitive decision.

        Returns
        -------
        Dict[str, Any]
            Verification result dictionary with outcome, score, reference count, and diagnostics.
        """
        t_match = tau_match if tau_match is not None else self.tau_match
        t_mismatch = tau_mismatch if tau_mismatch is not None else self.tau_mismatch
        m_refs = min_references if min_references is not None else self.min_references

        # Check reference store availability
        if not self.store.is_loaded:
            return {
                "outcome": "INSUFFICIENT_REFERENCES",
                "similarity_score": None,
                "claimed_class": claimed_canonical_class,
                "reference_count": 0,
                "tau_match": t_match,
                "tau_mismatch": t_mismatch,
                "top_similarities": [],
                "message": "Reference embeddings cache is not available.",
            }

        ref_embeddings = self.store.get_class_embeddings(claimed_canonical_class)
        ref_count = len(ref_embeddings)

        if ref_count < m_refs:
            return {
                "outcome": "INSUFFICIENT_REFERENCES",
                "similarity_score": None,
                "claimed_class": claimed_canonical_class,
                "reference_count": ref_count,
                "tau_match": t_match,
                "tau_mismatch": t_mismatch,
                "top_similarities": [],
                "message": (
                    f"Class '{claimed_canonical_class}' has {ref_count} reference(s), "
                    f"fewer than the required quorum of {m_refs}."
                ),
            }

        # Extract query embedding if not already provided
        if isinstance(image_input, np.ndarray) and image_input.shape == (DINOV2_EMBEDDING_DIM,):
            query_emb = image_input
            norm = np.linalg.norm(query_emb)
            if not np.isclose(norm, 1.0, atol=1e-3):
                query_emb = query_emb / max(norm, 1e-12)
        else:
            query_emb = self.extract_embedding(image_input)

        # Compute cosine similarities (dot product since both are L2 normalized)
        sims = np.dot(ref_embeddings, query_emb)
        sorted_sims = np.sort(sims)[::-1]
        top3 = sorted_sims[:3].tolist()
        top3_mean_val = round(float(np.mean(top3)), 4)
        t_match_val = round(float(t_match), 4)
        t_mismatch_val = round(float(t_mismatch), 4)

        # Determine conservative verification outcome
        if top3_mean_val >= t_match_val:
            outcome = "MATCH"
            message = (
                f"Image strongly resembles reference exemplars for '{claimed_canonical_class}' "
                f"(Top-3 similarity: {top3_mean_val:.3f} >= {t_match_val:.2f})."
            )
        elif top3_mean_val < t_mismatch_val:
            outcome = "MISMATCH"
            message = (
                f"Image visual features diverge from reference exemplars for '{claimed_canonical_class}' "
                f"(Top-3 similarity: {top3_mean_val:.3f} < {t_mismatch_val:.2f})."
            )
        else:
            outcome = "UNCERTAIN"
            message = (
                f"Image similarity for '{claimed_canonical_class}' is inconclusive "
                f"({t_mismatch_val:.2f} <= Top-3 similarity: {top3_mean_val:.3f} < {t_match_val:.2f})."
            )

        return {
            "outcome": outcome,
            "similarity_score": top3_mean_val,
            "claimed_class": claimed_canonical_class,
            "reference_count": ref_count,
            "tau_match": t_match_val,
            "tau_mismatch": t_mismatch_val,
            "top_similarities": [round(float(s), 4) for s in top3],
            "message": message,
        }


# Backwards compatibility and casing alias
DINOV2Verifier = DINOv2Verifier

__all__ = [
    "DINOv2Verifier",
    "DINOV2Verifier",
    "ReferenceEmbeddingStore",
    "get_dinov2_transform",
    "load_dinov2_model",
]
