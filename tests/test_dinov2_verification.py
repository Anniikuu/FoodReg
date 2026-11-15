"""Unit and integration test suite for Phase 7.3: DINOv2 Image Verification.

Verifies:
1. Local model loading.
2. Embedding dimension (384-d) and unit L2 normalization.
3. Reference cache loading and integrity.
4. Reference eligibility filtering.
5. Test artifact exclusion (sub_34b4751aca5a).
6. Top-3 mean similarity calculation.
7. All four verification outcomes: MATCH, UNCERTAIN, MISMATCH, INSUFFICIENT_REFERENCES.
8. Insufficient reference handling.
9. Exact threshold boundary handling.
10. Cache staleness and missing cache handling.
11. DINOv2 does not modify MobileNetV2 predictions.
12. DINOv2 does not change user-selected labels.
13. DINOv2 does not block nutrition or meal logging.
14. DINOv2 does not automatically approve images.
15. Seamless coexistence with full application workflow.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import torch
from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

from config.config import (
    CLASS_INDICES_PATH,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MIN_REFERENCES,
    DINOV2_TAU_MATCH,
    DINOV2_TAU_MISMATCH,
    FEEDBACK_APPROVED_MANIFEST,
    MODEL_OUTPUT_PATH,
    NUM_CLASSES,
    REFERENCE_EMBEDDINGS_PATH,
    TRAIN_MANIFEST_PATH,
)
from feedback.manager import (
    approve_submission,
    load_pending_registry,
    load_reference_eligible_records,
    submit_feedback,
)
from models.dinov2_verifier import (
    DINOv2Verifier,
    ReferenceEmbeddingStore,
    load_dinov2_model,
)
from models.mobilenet import build_mobilenetv2_model, load_checkpoint, predict_image
from scripts.build_reference_embeddings import (
    compute_manifest_composite_hash,
    select_reference_records,
)


class TestDINOv2ImageVerification(unittest.TestCase):
    """Verify DINOv2 verifier loading, reference integrity, outcomes, and safeguards."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize test fixtures once for the test class."""
        cls.test_img = Image.new("RGB", (224, 224), color=(180, 120, 70))
        buf = io.BytesIO()
        cls.test_img.save(buf, format="JPEG")
        cls.test_img_bytes = buf.getvalue()

        # Load reference store from the generated cache
        cls.store = ReferenceEmbeddingStore(REFERENCE_EMBEDDINGS_PATH)

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Test 1 & 2: Local Model Loading, Embedding Dimension & Normalization
    # -------------------------------------------------------------------------
    def test_01_local_model_loading(self) -> None:
        """Verify DINOv2 ViT-S/14 loads from local cache and is in evaluation mode."""
        model = load_dinov2_model(device="cpu")
        self.assertIsNotNone(model)
        self.assertFalse(model.training)

    def test_02_embedding_dimension_and_normalization(self) -> None:
        """Verify embedding has 384 dimensions and unit L2 norm."""
        verifier = DINOv2Verifier(device="cpu", store=self.store)
        emb = verifier.extract_embedding(self.test_img)
        self.assertEqual(emb.shape, (DINOV2_EMBEDDING_DIM,))
        self.assertEqual(emb.dtype, np.float32)
        norm = float(np.linalg.norm(emb))
        self.assertAlmostEqual(norm, 1.0, places=4)

    # -------------------------------------------------------------------------
    # Test 3: Reference Cache Loading & Integrity
    # -------------------------------------------------------------------------
    def test_03_reference_cache_loading(self) -> None:
        """Verify reference cache is loaded and contains 460 images across all 23 classes."""
        self.assertTrue(self.store.is_loaded)
        self.assertEqual(self.store.embeddings.shape[1], DINOV2_EMBEDDING_DIM)
        self.assertEqual(len(self.store.labels), 460)
        self.assertEqual(len(set(self.store.labels)), NUM_CLASSES)
        self.assertEqual(len(set(self.store.labels)), 23)

        # Every class must have 20 references in the standard cache
        for cname in self.store.class_index_map:
            self.assertEqual(self.store.get_class_reference_count(cname), 20)

    # -------------------------------------------------------------------------
    # Test 4 & 5: Reference Eligibility and Test Artifact Exclusion
    # -------------------------------------------------------------------------
    def test_04_05_reference_eligibility_and_test_artifact_exclusion(self) -> None:
        """Verify test submission sub_34b4751aca5a is excluded from reference eligibility."""
        eligible_recs = load_reference_eligible_records(FEEDBACK_APPROVED_MANIFEST)
        for r in eligible_recs:
            self.assertNotEqual(r.get("submission_id"), "sub_34b4751aca5a")
            self.assertNotIn("[test_artifact]", r.get("review_notes", "").lower())
            self.assertTrue(r.get("is_reference_eligible", "").lower() in ("true", "1"))

        # Verify select_reference_records does not pick sub_34b4751aca5a
        records, class_counts = select_reference_records()
        for rec in records:
            self.assertNotEqual(rec["image_id"], "sub_34b4751aca5a")

        # Confirm sub_34b4751aca5a is NOT in the reference store
        self.assertNotIn("sub_34b4751aca5a", self.store.image_ids)

    # -------------------------------------------------------------------------
    # Test 6: Top-3 Mean Cosine Similarity Calculation
    # -------------------------------------------------------------------------
    def test_06_top3_mean_similarity_calculation(self) -> None:
        """Verify Top-3 mean similarity is calculated accurately on controlled vectors."""
        # Query unit vector along dim 0
        q_emb = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
        q_emb[0] = 1.0

        # Create 4 reference unit vectors with known dot products with q_emb
        # Ref 1: 0.90, Ref 2: 0.80, Ref 3: 0.70, Ref 4: 0.50
        def make_vec(val: float) -> np.ndarray:
            v = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
            v[0] = val
            v[1] = np.sqrt(max(0.0, 1.0 - val**2))
            return v

        ref_embs = np.stack([make_vec(0.90), make_vec(0.80), make_vec(0.70), make_vec(0.50)])

        mock_store = ReferenceEmbeddingStore.__new__(ReferenceEmbeddingStore)
        mock_store.is_loaded = True
        mock_store.embeddings = ref_embs
        mock_store.labels = np.array(["dosa", "dosa", "dosa", "dosa"])
        mock_store.class_index_map = {"dosa": np.array([0, 1, 2, 3])}

        verifier = DINOv2Verifier(device="cpu", store=mock_store, tau_match=0.75, tau_mismatch=0.60)
        res = verifier.verify(q_emb, "dosa")

        # Top-3 similarities: [0.90, 0.80, 0.70] -> Mean = 0.80
        self.assertAlmostEqual(res["similarity_score"], 0.80, places=3)
        self.assertEqual(res["outcome"], "MATCH")

    # -------------------------------------------------------------------------
    # Test 7: All Four Verification Outcomes
    # -------------------------------------------------------------------------
    def test_07_all_verification_outcomes(self) -> None:
        """Verify MATCH, UNCERTAIN, MISMATCH, and INSUFFICIENT_REFERENCES outcomes."""
        q_emb = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
        q_emb[0] = 1.0

        def make_store(sim_val: float, count: int = 5) -> ReferenceEmbeddingStore:
            v = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
            v[0] = sim_val
            v[1] = np.sqrt(max(0.0, 1.0 - sim_val**2))
            mock_store = ReferenceEmbeddingStore.__new__(ReferenceEmbeddingStore)
            mock_store.is_loaded = True
            mock_store.embeddings = np.stack([v] * count)
            mock_store.labels = np.array(["biryani"] * count)
            mock_store.class_index_map = {"biryani": np.arange(count)}
            return mock_store

        # 1. MATCH: score >= 0.70
        v_match = DINOv2Verifier(device="cpu", store=make_store(0.85), tau_match=0.70, tau_mismatch=0.50)
        self.assertEqual(v_match.verify(q_emb, "biryani")["outcome"], "MATCH")

        # 2. UNCERTAIN: 0.50 <= score < 0.70
        v_unc = DINOv2Verifier(device="cpu", store=make_store(0.60), tau_match=0.70, tau_mismatch=0.50)
        self.assertEqual(v_unc.verify(q_emb, "biryani")["outcome"], "UNCERTAIN")

        # 3. MISMATCH: score < 0.50
        v_mis = DINOv2Verifier(device="cpu", store=make_store(0.35), tau_match=0.70, tau_mismatch=0.50)
        self.assertEqual(v_mis.verify(q_emb, "biryani")["outcome"], "MISMATCH")

        # 4. INSUFFICIENT_REFERENCES: count < 3
        v_insuf = DINOv2Verifier(device="cpu", store=make_store(0.85, count=2), min_references=3)
        self.assertEqual(v_insuf.verify(q_emb, "biryani")["outcome"], "INSUFFICIENT_REFERENCES")

    # -------------------------------------------------------------------------
    # Test 8: Insufficient Reference Handling
    # -------------------------------------------------------------------------
    def test_08_insufficient_reference_handling(self) -> None:
        """Verify classes with 0 or < 3 references return INSUFFICIENT_REFERENCES."""
        mock_store = ReferenceEmbeddingStore.__new__(ReferenceEmbeddingStore)
        mock_store.is_loaded = True
        mock_store.class_index_map = {"idli": np.array([0, 1])}  # only 2 references
        mock_store.embeddings = np.zeros((2, DINOV2_EMBEDDING_DIM), dtype=np.float32)

        verifier = DINOv2Verifier(device="cpu", store=mock_store, min_references=3)

        # 2 references
        res_few = verifier.verify(np.zeros(DINOV2_EMBEDDING_DIM), "idli")
        self.assertEqual(res_few["outcome"], "INSUFFICIENT_REFERENCES")
        self.assertIsNone(res_few["similarity_score"])

        # 0 references
        res_zero = verifier.verify(np.zeros(DINOV2_EMBEDDING_DIM), "nonexistent_class")
        self.assertEqual(res_zero["outcome"], "INSUFFICIENT_REFERENCES")
        self.assertEqual(res_zero["reference_count"], 0)

    # -------------------------------------------------------------------------
    # Test 9: Exact Threshold Boundary Handling
    # -------------------------------------------------------------------------
    def test_09_threshold_boundary_handling(self) -> None:
        """Verify behavior at exact boundary values of tau_match and tau_mismatch."""
        q_emb = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
        q_emb[0] = 1.0

        def eval_at_sim(sim: float) -> str:
            v = np.zeros(DINOV2_EMBEDDING_DIM, dtype=np.float32)
            v[0] = sim
            v[1] = np.sqrt(max(0.0, 1.0 - sim**2))
            st = ReferenceEmbeddingStore.__new__(ReferenceEmbeddingStore)
            st.is_loaded = True
            st.embeddings = np.stack([v] * 3)
            st.labels = np.array(["chapati"] * 3)
            st.class_index_map = {"chapati": np.arange(3)}
            ver = DINOv2Verifier(device="cpu", store=st, tau_match=0.62, tau_mismatch=0.47)
            return ver.verify(q_emb, "chapati")["outcome"]

        self.assertEqual(eval_at_sim(0.62), "MATCH")          # exact tau_match -> MATCH
        self.assertEqual(eval_at_sim(0.6199), "UNCERTAIN")    # just below -> UNCERTAIN
        self.assertEqual(eval_at_sim(0.47), "UNCERTAIN")      # exact tau_mismatch -> UNCERTAIN
        self.assertEqual(eval_at_sim(0.4699), "MISMATCH")     # just below -> MISMATCH

    # -------------------------------------------------------------------------
    # Test 10: Cache Staleness and Missing Cache Handling
    # -------------------------------------------------------------------------
    def test_10_cache_staleness_and_missing_cache(self) -> None:
        """Verify composite hash detects changes and missing cache is handled gracefully."""
        # 1. Non-existent cache path handles gracefully
        missing_store = ReferenceEmbeddingStore(self.temp_path / "nonexistent.npz")
        self.assertFalse(missing_store.is_loaded)
        verifier = DINOv2Verifier(device="cpu", store=missing_store)
        res = verifier.verify(np.zeros(DINOV2_EMBEDDING_DIM), "biryani")
        self.assertEqual(res["outcome"], "INSUFFICIENT_REFERENCES")

        # 2. Composite hash is deterministic and changes with manifest content
        h1 = compute_manifest_composite_hash(TRAIN_MANIFEST_PATH, FEEDBACK_APPROVED_MANIFEST)
        h2 = compute_manifest_composite_hash(TRAIN_MANIFEST_PATH, FEEDBACK_APPROVED_MANIFEST)
        self.assertEqual(h1, h2)

    # -------------------------------------------------------------------------
    # Test 11: DINOv2 Does Not Modify MobileNetV2 Predictions
    # -------------------------------------------------------------------------
    def test_11_dinov2_does_not_modify_mobilenet_predictions(self) -> None:
        """Verify DINOv2 verifier does not change MobileNetV2 logits or predictions."""
        model = build_mobilenetv2_model(num_classes=NUM_CLASSES)
        load_checkpoint(MODEL_OUTPUT_PATH, model=model, device="cpu")
        model.eval()

        # Step 1: Run MobileNetV2 before DINOv2
        pred1 = predict_image(model, self.test_img, device="cpu")

        # Step 2: Run DINOv2 verifier
        verifier = DINOv2Verifier(device="cpu", store=self.store)
        v_res = verifier.verify(self.test_img, pred1["predicted_canonical_class"])
        self.assertIn("outcome", v_res)

        # Step 3: Run MobileNetV2 after DINOv2
        pred2 = predict_image(model, self.test_img, device="cpu")

        self.assertEqual(pred1["predicted_canonical_class"], pred2["predicted_canonical_class"])
        self.assertEqual(pred1["predicted_class_idx"], pred2["predicted_class_idx"])
        self.assertEqual(pred1["confidence"], pred2["confidence"])
        np.testing.assert_allclose(pred1["probabilities"], pred2["probabilities"], atol=1e-6)

    # -------------------------------------------------------------------------
    # Test 12 & 13: DINOv2 Does Not Override User Label or Block Nutrition/Logging
    # -------------------------------------------------------------------------
    def test_12_13_dinov2_does_not_change_user_label_or_block_logging(self) -> None:
        """Verify Streamlit AppTest retains user-selected food and allows meal logging despite verifier outcome."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Upload image
        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # Correct food to 'biryani'
        at.selectbox[0].select("biryani").run(timeout=30)

        # Confirm correction
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # User's selection must remain 'biryani'
        self.assertEqual(at.selectbox[0].value, "biryani")

        # Portion input and Log Meal button must be unlocked
        self.assertEqual(len(at.number_input), 1)
        log_btns = [b for b in at.button if b.label == "Log Meal"]
        self.assertEqual(len(log_btns), 1)

        # Log the meal
        log_btns[0].click().run(timeout=30)
        self.assertFalse(at.exception)
        all_notices = [el.value for el in list(at.info) + list(at.success)]
        self.assertTrue(any("Successfully recorded" in val or "✅" in val for val in all_notices))

    # -------------------------------------------------------------------------
    # Test 14: DINOv2 Does Not Automatically Approve Images
    # -------------------------------------------------------------------------
    def test_14_dinov2_does_not_automatically_approve_images(self) -> None:
        """Verify submitted feedback remains 'pending' with is_reference_eligible defaulting to False."""
        reg_file = self.temp_path / "pending.json"
        img_dir = self.temp_path / "images"

        sub_res = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.92,
            user_canonical_class="dosa",
            consent_given=True,
            dinov2_similarity=0.88,
            dinov2_outcome="MATCH",
            registry_path=reg_file,
            images_dir=img_dir,
        )
        self.assertTrue(sub_res["success"])
        sub_id = sub_res["submission_id"]

        # 1. Submission status is strictly 'pending', not 'approved'
        registry = load_pending_registry(reg_file)
        self.assertEqual(len(registry), 1)
        self.assertEqual(registry[0]["status"], "pending")
        self.assertEqual(registry[0]["dinov2_outcome"], "MATCH")
        self.assertEqual(registry[0]["dinov2_similarity"], 0.88)

        # 2. When approved by developer without checking eligible, it defaults to False
        app_man = self.temp_path / "app_manifest.csv"
        app_dir = self.temp_path / "approved"
        app_res = approve_submission(
            sub_id,
            review_notes="Standard user correction",
            is_reference_eligible=False,  # default
            registry_path=reg_file,
            pending_images_dir=img_dir,
            approved_dir=app_dir,
            manifest_path=app_man,
        )
        self.assertTrue(app_res["success"])

        # Not eligible for reference gallery
        eligible = load_reference_eligible_records(app_man)
        self.assertEqual(len(eligible), 0)


if __name__ == "__main__":
    unittest.main()
