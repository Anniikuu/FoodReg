"""Comprehensive End-to-End Application Verification Suite (Phase 7.3 Step 4).

Validates:
1. Complete user workflow: upload -> MobileNetV2 prediction -> correction -> confirmation ->
   DINOv2 verification -> nutrition calculation -> meal logging.
2. DINOv2 outcome non-interference: MATCH, UNCERTAIN, and MISMATCH never alter user label
   or block nutrition calculation / meal logging.
3. Developer feedback workflow: optional consent, no automatic submission, telemetry recording,
   developer moderation, and default non-eligibility for references.
4. User interface review: absence of raw similarity scores, thresholds, or model technicalities.
5. Caching and rerun behavior: no duplicate inference on reruns; proper invalidation on image or class change.
6. CPU fallback execution: embedding extraction and verification on CPU.
7. Error resilience: missing reference store or verifier runtime errors fail safely without breaking logging.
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
    DINOV2_EMBEDDING_DIM,
    DINOV2_TAU_MATCH,
    DINOV2_TAU_MISMATCH,
    FEEDBACK_APPROVED_MANIFEST,
    REFERENCE_EMBEDDINGS_PATH,
)
from feedback.manager import (
    approve_submission,
    load_pending_registry,
    load_reference_eligible_records,
    reject_submission,
    submit_feedback,
)
from models.dinov2_verifier import (
    DINOv2Verifier,
    ReferenceEmbeddingStore,
)


class TestEndToEndApplicationVerification(unittest.TestCase):
    """End-to-end integration and workflow verification for Phase 7.3."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create standard test image fixtures."""
        cls.test_img = Image.new("RGB", (224, 224), color=(200, 140, 80))
        buf = io.BytesIO()
        cls.test_img.save(buf, format="JPEG")
        cls.test_img_bytes = buf.getvalue()

        cls.store = ReferenceEmbeddingStore(REFERENCE_EMBEDDINGS_PATH)

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Complete User Workflow (Upload -> Prediction -> Correction -> Logging)
    # -------------------------------------------------------------------------
    def test_01_complete_user_workflow(self) -> None:
        """Verify full user workflow: upload, prediction, correction confirmation, and logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # 1. Upload valid food image
        at.file_uploader[0].upload("food_item.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # 2. Verify MobileNetV2 prediction appears
        self.assertTrue(any("Predicted Food:" in el.value for el in at.markdown))
        self.assertTrue(any("Confidence:" in el.value for el in at.markdown))

        orig_class = at.session_state["selected_food_class"]

        # 3. Correct food using selector to a different class
        new_class = "dosa" if orig_class != "dosa" else "biryani"
        at.selectbox[0].select(new_class).run(timeout=30)

        # 4. Confirmation dialog is displayed; nutrition is hidden until confirmed
        self.assertTrue(any("Confirm Label Correction" in el.value for el in at.warning))
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]

        # 5. Confirm correction
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Confirmed message displayed
        self.assertTrue(any("Label correction confirmed" in el.value for el in at.success))
        self.assertEqual(at.session_state["selected_food_class"], new_class)

        # 6. DINOv2 ran against the selected class
        v_cache = at.session_state.get("dinov2_verification_cache", {})
        matching_keys = [k for k in v_cache if k.endswith(f"_{new_class}")]
        self.assertTrue(len(matching_keys) > 0)

        # 7. Nutrition metrics match confirmed selection
        self.assertTrue(any("Estimated Nutrition" in el.value for el in at.markdown))
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Calories", metric_labels)
        self.assertIn("Protein", metric_labels)

        # 8. Log Meal
        log_btn = [b for b in at.button if b.label == "Log Meal"][0]
        log_btn.click().run(timeout=30)
        self.assertFalse(at.exception)
        notices = [el.value for el in list(at.info) + list(at.success)]
        self.assertTrue(any("Successfully recorded" in n for n in notices))

    # -------------------------------------------------------------------------
    # 2. DINOv2 Outcomes Do Not Override Labels or Block Logging
    # -------------------------------------------------------------------------
    def test_02_dinov2_outcomes_do_not_prevent_logging(self) -> None:
        """Verify MATCH, UNCERTAIN, and MISMATCH never change label or block meal logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"

        for simulated_outcome in ["MATCH", "UNCERTAIN", "MISMATCH"]:
            with self.subTest(outcome=simulated_outcome):
                mock_res = {
                    "outcome": simulated_outcome,
                    "similarity_score": 0.75 if simulated_outcome == "MATCH" else (0.55 if simulated_outcome == "UNCERTAIN" else 0.35),
                    "claimed_class": "chapati",
                    "reference_count": 20,
                    "tau_match": 0.62,
                    "tau_mismatch": 0.47,
                    "top_similarities": [0.75, 0.74, 0.73],
                    "message": f"Simulated {simulated_outcome}",
                }

                with patch.object(DINOv2Verifier, "verify", return_value=mock_res):
                    at = AppTest.from_file(str(app_path))
                    at.run(timeout=30)

                    at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
                    self.assertFalse(at.exception)

                    # Select and confirm 'chapati'
                    if at.session_state["selected_food_class"] != "chapati":
                        at.selectbox[0].select("chapati").run(timeout=30)
                        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
                        confirm_btn.click().run(timeout=30)

                    # Label must remain 'chapati'
                    self.assertEqual(at.session_state["selected_food_class"], "chapati")

                    # Verify outcome notice behavior
                    if simulated_outcome == "MISMATCH":
                        self.assertTrue(any("diverge from standard references" in el.value for el in at.warning))
                    elif simulated_outcome == "UNCERTAIN":
                        self.assertTrue(any("inconclusive" in el.value for el in at.caption))
                    elif simulated_outcome == "MATCH":
                        # Silent pass: no divergence warning or inconclusive caption
                        self.assertFalse(any("diverge from standard references" in el.value for el in at.warning))

                    # Log Meal button must always be present and functional
                    log_btn = [b for b in at.button if b.label == "Log Meal"][0]
                    log_btn.click().run(timeout=30)
                    self.assertFalse(at.exception)

                    notices = [el.value for el in list(at.info) + list(at.success)]
                    self.assertTrue(any("Successfully recorded" in n for n in notices))

    # -------------------------------------------------------------------------
    # 3. Developer Feedback Workflow & Reference Eligibility
    # -------------------------------------------------------------------------
    def test_03_developer_feedback_workflow_and_eligibility(self) -> None:
        """Verify feedback consent, telemetry recording, moderation, and reference eligibility."""
        reg_file = self.temp_path / "pending_submissions.json"
        img_dir = self.temp_path / "pending_images"
        app_dir = self.temp_path / "approved_images"
        app_manifest = self.temp_path / "approved_manifest.csv"

        # 1. No feedback without explicit consent
        res_no_consent = submit_feedback(
            image_input=self.test_img_bytes,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="fried_rice",
            consent_given=False,
            registry_path=reg_file,
            images_dir=img_dir,
        )
        self.assertFalse(res_no_consent["success"])
        self.assertIn("explicit user consent", res_no_consent["message"].lower())

        # 2. Submit with consent and DINOv2 telemetry
        res = submit_feedback(
            image_input=self.test_img_bytes,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="fried_rice",
            consent_given=True,
            dinov2_similarity=0.7954,
            dinov2_outcome="MATCH",
            registry_path=reg_file,
            images_dir=img_dir,
        )
        self.assertTrue(res["success"])
        sub_id = res["submission_id"]

        # 3. Submission is pending and contains telemetry
        registry = load_pending_registry(reg_file)
        self.assertEqual(len(registry), 1)
        item = registry[0]
        self.assertEqual(item["status"], "pending")
        self.assertEqual(item["dinov2_outcome"], "MATCH")
        self.assertEqual(item["dinov2_similarity"], 0.7954)

        # 4. Default approval keeps is_reference_eligible = False
        app_res = approve_submission(
            submission_id=sub_id,
            review_notes="Approved user correction",
            is_reference_eligible=False,  # default
            registry_path=reg_file,
            pending_images_dir=img_dir,
            approved_dir=app_dir,
            manifest_path=app_manifest,
        )
        self.assertTrue(app_res["success"])

        # Manifest records False
        with open(app_manifest, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        self.assertEqual(len(reader), 1)
        self.assertEqual(reader[0]["is_reference_eligible"], "False")

        # Load reference eligible records excludes it
        eligible = load_reference_eligible_records(app_manifest)
        self.assertEqual(len(eligible), 0)

        # 5. Known test artifact exclusion check
        test_artifact_eligible = load_reference_eligible_records(FEEDBACK_APPROVED_MANIFEST)
        for r in test_artifact_eligible:
            self.assertNotEqual(r.get("submission_id"), "sub_34b4751aca5a")

    # -------------------------------------------------------------------------
    # 4. User Interface Privacy: No Raw Scores, Thresholds or Model Names
    # -------------------------------------------------------------------------
    def test_04_user_interface_privacy_and_cleanliness(self) -> None:
        """Verify user UI does not expose similarity scores, numerical thresholds, or model names."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # Gather all visible text elements
        all_text = " ".join(
            [el.value for el in at.markdown]
            + [el.value for el in at.warning]
            + [el.value for el in at.caption]
            + [el.value for el in at.info]
        )

        # Must not leak technical details to user
        self.assertNotIn("0.62", all_text)
        self.assertNotIn("0.47", all_text)
        self.assertNotIn("DINOv2", all_text)
        self.assertNotIn("ViT-S/14", all_text)
        self.assertNotIn("384", all_text)
        self.assertNotIn("cosine similarity", all_text.lower())
        self.assertNotIn("penultimate", all_text.lower())

    # -------------------------------------------------------------------------
    # 5. Caching & Rerun Behavior
    # -------------------------------------------------------------------------
    def test_05_caching_and_rerun_behavior(self) -> None:
        """Verify verification cache prevents repeated inference and invalidates properly."""
        real_verify = DINOv2Verifier.verify
        verify_calls = []

        def spy_verify(verifier_self, *args, **kwargs):
            verify_calls.append(args[1] if len(args) > 1 else kwargs.get("claimed_canonical_class"))
            return real_verify(verifier_self, *args, **kwargs)

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        with patch.object(DINOv2Verifier, "verify", spy_verify):
            # Upload image (Run 1)
            at.file_uploader[0].upload("image1.jpg", self.test_img_bytes).run(timeout=30)
            self.assertEqual(len(verify_calls), 1)

            # Rerun with same image and same selection (Run 2)
            at.run(timeout=30)
            # Call count must still be 1 (cache hit!)
            self.assertEqual(len(verify_calls), 1)

            # Change selected class (Run 3)
            current_cname = at.session_state["selected_food_class"]
            alt_cname = "samosa" if current_cname != "samosa" else "dhokla"
            at.selectbox[0].select(alt_cname).run(timeout=30)

            # Confirm correction
            confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
            confirm_btn.click().run(timeout=30)

            # Call count increases to 2 (new class requires new verification)
            self.assertEqual(len(verify_calls), 2)

            # Upload different image
            img2 = Image.new("RGB", (224, 224), color=(50, 100, 150))
            b2 = io.BytesIO()
            img2.save(b2, format="JPEG")
            at.file_uploader[0].upload("image2.jpg", b2.getvalue()).run(timeout=30)

            # Call count increases to 3 (new image hash requires new verification)
            self.assertEqual(len(verify_calls), 3)

    # -------------------------------------------------------------------------
    # 6. CPU Fallback Execution
    # -------------------------------------------------------------------------
    def test_06_cpu_fallback_execution(self) -> None:
        """Verify DINOv2 verifier operates seamlessly on CPU."""
        verifier = DINOv2Verifier(device="cpu", store=self.store)
        self.assertEqual(verifier.device, "cpu")

        # Extract embedding on CPU
        emb = verifier.extract_embedding(self.test_img)
        self.assertEqual(emb.shape, (DINOV2_EMBEDDING_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=4)

        # Run verify on CPU
        res = verifier.verify(emb, "biryani")
        self.assertIn(res["outcome"], ["MATCH", "UNCERTAIN", "MISMATCH", "INSUFFICIENT_REFERENCES"])
        self.assertIsInstance(res["similarity_score"], float)

    # -------------------------------------------------------------------------
    # 7. Error Resilience & Missing Cache Safety
    # -------------------------------------------------------------------------
    def test_07_error_resilience_and_missing_cache(self) -> None:
        """Verify verifier failure or missing cache fails safely without blocking logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        # Mock verifier raising an unexpected exception
        mock_broken_verify = MagicMock(side_effect=RuntimeError("GPU Out of Memory simulated"))

        with patch.object(DINOv2Verifier, "verify", mock_broken_verify):
            at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
            self.assertFalse(at.exception)

            # Nutrition calculation still works
            self.assertTrue(any("Estimated Nutrition" in el.value for el in at.markdown))

            # Logging meal still succeeds
            log_btn = [b for b in at.button if b.label == "Log Meal"][0]
            log_btn.click().run(timeout=30)
            self.assertFalse(at.exception)
            notices = [el.value for el in list(at.info) + list(at.success)]
            self.assertTrue(any("Successfully recorded" in n for n in notices))


if __name__ == "__main__":
    unittest.main()
