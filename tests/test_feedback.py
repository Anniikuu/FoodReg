"""Unit and integration tests for Phase 7.2: User Feedback and Developer Moderation.

Tests:
1. Correction confirmation appears when the selected food differs from the AI prediction.
2. Nutrition remains hidden before confirmation.
3. Logging is disabled before confirmation.
4. Confirmation unlocks the corrected food's nutrition.
5. Changing the selection after confirmation requires new confirmation.
6. Changing back to the AI prediction cancels correction state.
7. Changing images resets correction state.
8. Feedback cannot be submitted without consent.
9. Feedback submission creates a pending record.
10. Duplicate submissions are rejected.
11. EXIF metadata is stripped.
12. Unauthorized users cannot access the developer dashboard.
13. Approved images enter only the curated directory and manifest.
14. Rejected images require explicit deletion confirmation.
15. Rejected images are deleted while their metadata remains.
16. Pending submissions can be cleaned up after 60 days.
17. Existing Phase 6 and Phase 7.1 tests continue passing.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

from app.main import get_food_classes_and_display_names
from config.config import (
    MAX_FEEDBACK_IMAGE_SIZE_BYTES,
    TRAIN_MANIFEST_PATH,
)
from feedback.manager import (
    approve_submission,
    cleanup_expired_pending_submissions,
    get_submission_counts,
    get_submissions_by_status,
    load_pending_registry,
    reject_submission,
    strip_exif_and_normalize_image,
    submit_feedback,
    verify_admin_password,
)


class TestFeedbackAndModerationSystem(unittest.TestCase):
    """Verify Phase 7.2 user correction confirmation, feedback storage, and developer moderation."""

    def setUp(self) -> None:
        """Create isolated temporary directory for feedback storage."""
        self.temp_dir = tempfile.mkdtemp()
        self.base_path = Path(self.temp_dir)
        self.pending_dir = self.base_path / "pending"
        self.pending_images_dir = self.pending_dir / "images"
        self.registry_path = self.pending_dir / "pending_submissions.json"

        self.approved_dir = self.base_path / "approved"
        self.approved_images_dir = self.approved_dir / "images"
        self.approved_manifest_path = self.approved_dir / "approved_manifest.csv"

        # Create sample test image
        self.test_img = Image.new("RGB", (224, 224), color=(180, 120, 70))
        buf = io.BytesIO()
        self.test_img.save(buf, format="JPEG")
        self.test_img_bytes = buf.getvalue()

    def tearDown(self) -> None:
        """Clean up temporary test directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Test 1, 2, 3: Correction Confirmation & Hidden Nutrition/Logging
    # -------------------------------------------------------------------------
    def test_01_02_03_confirmation_appears_and_hides_nutrition_and_logging(self) -> None:
        """Verify confirmation gate appears and blocks nutrition/logging before confirmation."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Upload image
        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        classes, _ = get_food_classes_and_display_names()
        pred_food = at.selectbox[0].value
        # Select a different food
        alt_food = [c for c in classes if c != pred_food][0]
        at.selectbox[0].select(alt_food).run(timeout=30)
        self.assertFalse(at.exception)

        # 1. Confirmation warning must appear
        self.assertTrue(any("Confirm Label Correction" in w.value for w in at.warning))
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        go_back_btns = [b for b in at.button if b.key == "btn_go_back_correction"]
        self.assertEqual(len(confirm_btns), 1)
        self.assertEqual(len(go_back_btns), 1)

        # 2 & 3. Nutrition metrics and meal logging must be hidden
        self.assertEqual(len(at.number_input), 0)
        log_btns = [b for b in at.button if b.label == "Log Meal"]
        self.assertEqual(len(log_btns), 0)

    # -------------------------------------------------------------------------
    # Test 4: Confirmation Unlocks Nutrition & Meal Logging
    # -------------------------------------------------------------------------
    def test_04_confirmation_unlocks_nutrition_and_logging(self) -> None:
        """Verify clicking Confirm Correction unlocks portion input, nutrition, and meal logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        classes, _ = get_food_classes_and_display_names()
        pred_food = at.selectbox[0].value
        alt_food = [c for c in classes if c != pred_food and c == "biryani"][0]
        at.selectbox[0].select(alt_food).run(timeout=30)

        # Click Confirm Correction
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Now portion input, nutrition metrics, and log meal button must appear
        self.assertEqual(len(at.number_input), 1)
        self.assertTrue(len(at.metric) >= 5)  # 5 nutrition metrics + dashboard
        log_btns = [b for b in at.button if b.label == "Log Meal"]
        self.assertEqual(len(log_btns), 1)

        # Success notice must be present
        self.assertTrue(any("Label correction confirmed" in s.value for s in at.success))

    # -------------------------------------------------------------------------
    # Test 5: Changing Selection After Confirmation Requires New Confirmation
    # -------------------------------------------------------------------------
    def test_05_changing_selection_after_confirmation_requires_new_confirmation(self) -> None:
        """Verify selecting a different food after confirming one requires confirmation again."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        classes, _ = get_food_classes_and_display_names()
        pred_food = at.selectbox[0].value

        # Select first alternative food and confirm it
        alt_food_1 = [c for c in classes if c != pred_food][0]
        at.selectbox[0].select(alt_food_1).run(timeout=30)
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertEqual(len(at.number_input), 1)

        # Now change to a second alternative food
        alt_food_2 = [c for c in classes if c not in (pred_food, alt_food_1)][0]
        at.selectbox[0].select(alt_food_2).run(timeout=30)

        # Must require confirmation again!
        self.assertTrue(any("Confirm Label Correction" in w.value for w in at.warning))
        self.assertEqual(len(at.number_input), 0)

    # -------------------------------------------------------------------------
    # Test 6: Changing Back to AI Prediction Cancels Correction State
    # -------------------------------------------------------------------------
    def test_06_changing_back_to_ai_prediction_cancels_correction(self) -> None:
        """Verify changing the dropdown back to AI prediction cancels correction state."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        pred_food = at.selectbox[0].value
        classes, _ = get_food_classes_and_display_names()
        alt_food = [c for c in classes if c != pred_food][0]

        # Trigger correction warning
        at.selectbox[0].select(alt_food).run(timeout=30)
        self.assertTrue(any("Confirm Label Correction" in w.value for w in at.warning))

        # Re-select AI prediction
        at.selectbox[0].select(pred_food).run(timeout=30)

        # Confirmation warning should disappear and normal prediction metrics appear
        self.assertFalse(any("Confirm Label Correction" in w.value for w in at.warning))
        self.assertEqual(len(at.number_input), 1)

    # -------------------------------------------------------------------------
    # Test 7: Changing Images Resets Correction State
    # -------------------------------------------------------------------------
    def test_07_changing_images_resets_correction_state(self) -> None:
        """Verify uploading a new image resets all correction and confirmation state."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        # Upload image 1
        at.file_uploader[0].upload("img1.jpg", self.test_img_bytes).run(timeout=30)
        classes, _ = get_food_classes_and_display_names()
        pred_food_1 = at.selectbox[0].value
        alt_food = [c for c in classes if c != pred_food_1][0]
        at.selectbox[0].select(alt_food).run(timeout=30)

        # Upload image 2 with different content
        img2 = Image.new("RGB", (224, 224), color=(50, 150, 250))
        buf2 = io.BytesIO()
        img2.save(buf2, format="JPEG")
        at.file_uploader[0].upload("img2.jpg", buf2.getvalue()).run(timeout=30)

        # Should default back to image 2's prediction without pending confirmation warning
        self.assertFalse(any("Confirm Label Correction" in w.value for w in at.warning))
        self.assertEqual(len(at.number_input), 1)

    # -------------------------------------------------------------------------
    # Test 8: Feedback Cannot Be Submitted Without Consent
    # -------------------------------------------------------------------------
    def test_08_feedback_cannot_be_submitted_without_consent(self) -> None:
        """Verify submit_feedback rejects requests where consent_given is False."""
        res = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.85,
            user_canonical_class="chapati",
            consent_given=False,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "no_consent")
        self.assertIn("consent", res["message"].lower())
        self.assertFalse(self.registry_path.exists())

    # -------------------------------------------------------------------------
    # Test 9: Feedback Submission Creates a Pending Record
    # -------------------------------------------------------------------------
    def test_09_feedback_submission_creates_pending_record(self) -> None:
        """Verify consenting submission creates a pending record and stores stripped image."""
        res = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="chapati",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "pending")
        sub_id = res["submission_id"]

        # Check saved image
        saved_img_path = self.pending_images_dir / f"{sub_id}.jpg"
        self.assertTrue(saved_img_path.exists())

        # Check registry
        submissions = load_pending_registry(self.registry_path)
        self.assertEqual(len(submissions), 1)
        record = submissions[0]
        self.assertEqual(record["submission_id"], sub_id)
        self.assertEqual(record["status"], "pending")
        self.assertEqual(record["user_canonical_class"], "chapati")
        self.assertEqual(record["predicted_canonical_class"], "biryani")
        self.assertIsNone(record["reviewed_at"])

    # -------------------------------------------------------------------------
    # Test 10: Duplicate Submissions Are Rejected
    # -------------------------------------------------------------------------
    def test_10_duplicate_submissions_are_rejected(self) -> None:
        """Verify identical image and food label cannot be submitted twice."""
        # First submission
        res1 = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="chapati",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        self.assertTrue(res1["success"])

        # Second submission with identical image and class
        res2 = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="chapati",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        self.assertFalse(res2["success"])
        self.assertEqual(res2["status"], "duplicate")
        self.assertIn("already been submitted", res2["message"])

        # Only 1 record should exist
        submissions = load_pending_registry(self.registry_path)
        self.assertEqual(len(submissions), 1)

    # -------------------------------------------------------------------------
    # Test 11: EXIF Metadata Is Stripped
    # -------------------------------------------------------------------------
    def test_11_exif_metadata_is_stripped(self) -> None:
        """Verify all EXIF metadata is stripped from saved feedback images."""
        # Create an image with synthetic EXIF info
        img = Image.new("RGB", (300, 300), color=(120, 200, 100))
        exif_dict = img.getexif()
        exif_dict[0x010E] = "Personal Image Description with Sensitive PII"  # ImageDescription
        exif_dict[0x0131] = "Antigravity Camera Software"  # Software

        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif_dict)
        raw_bytes_with_exif = buf.getvalue()

        # Check raw image has EXIF
        probe_img = Image.open(io.BytesIO(raw_bytes_with_exif))
        self.assertTrue(bool(probe_img.getexif()))

        # Strip EXIF
        clean_img, clean_bytes, _ = strip_exif_and_normalize_image(raw_bytes_with_exif)

        # Inspect resulting bytes
        inspected = Image.open(io.BytesIO(clean_bytes))
        clean_exif = inspected.getexif()
        # Clean EXIF must be empty
        self.assertEqual(len(clean_exif), 0)

    # -------------------------------------------------------------------------
    # Test 12: Unauthorized Users Cannot Access Developer Dashboard
    # -------------------------------------------------------------------------
    def test_12_unauthorized_users_cannot_access_developer_dashboard(self) -> None:
        """Verify passkey verification fails closed without env secret and protects admin dashboard."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ADMIN_PASSWORD", None)
            self.assertFalse(verify_admin_password(""))
            self.assertFalse(verify_admin_password("wrong-pass"))
            self.assertFalse(verify_admin_password("any-fallback-passkey"))

            # AppTest fails closed when ADMIN_PASSWORD is unset
            admin_app = PROJECT_ROOT / "app" / "admin.py"
            at_unset = AppTest.from_file(str(admin_app))
            at_unset.run(timeout=30)
            self.assertTrue(any("Authentication required" in w.value for w in at_unset.warning))
            at_unset.sidebar.text_input[0].set_value("any-fallback-passkey").run(timeout=30)
            self.assertFalse(at_unset.exception)
            self.assertTrue(any("Invalid developer passkey" in e.value for e in at_unset.error))

        # Test with custom environment password
        with patch.dict(os.environ, {"ADMIN_PASSWORD": "super-secret-key-123"}):
            self.assertFalse(verify_admin_password(""))
            self.assertFalse(verify_admin_password("wrong-pass"))
            self.assertTrue(verify_admin_password("super-secret-key-123"))

            # AppTest for app/admin.py unauthorized then authorized
            admin_app = PROJECT_ROOT / "app" / "admin.py"
            at = AppTest.from_file(str(admin_app))
            at.run(timeout=30)
            self.assertTrue(any("Authentication required" in w.value for w in at.warning))

            # Enter correct passkey
            at.sidebar.text_input[0].set_value("super-secret-key-123").run(timeout=30)
            self.assertFalse(at.exception)
            self.assertTrue(any("Developer Moderation" in t.value for t in at.title))

    # -------------------------------------------------------------------------
    # Test 13: Approved Images Enter Only Curated Directory and Manifest
    # -------------------------------------------------------------------------
    def test_13_approved_images_enter_only_curated_directory_and_manifest(self) -> None:
        """Verify approving a submission moves image to curated pool and appends to manifest."""
        sub_res = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.82,
            user_canonical_class="dosa",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        sub_id = sub_res["submission_id"]
        pending_file = self.pending_images_dir / f"{sub_id}.jpg"
        self.assertTrue(pending_file.exists())

        # Record modification time of production training manifest to verify immutability
        prod_mtime = TRAIN_MANIFEST_PATH.stat().st_mtime

        # Approve submission
        app_res = approve_submission(
            submission_id=sub_id,
            review_notes="Verified crispy dosa",
            registry_path=self.registry_path,
            pending_images_dir=self.pending_images_dir,
            approved_dir=self.approved_dir,
            manifest_path=self.approved_manifest_path,
        )
        self.assertTrue(app_res["success"])

        # Pending file moved out of pending
        self.assertFalse(pending_file.exists())

        # Curated file created under approved/images/dosa/<sub_id>.jpg
        curated_file = self.approved_images_dir / "dosa" / f"{sub_id}.jpg"
        self.assertTrue(curated_file.exists())

        # Manifest created and contains record
        self.assertTrue(self.approved_manifest_path.exists())
        with open(self.approved_manifest_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            self.assertEqual(len(reader), 1)
            row = reader[0]
            self.assertEqual(row["submission_id"], sub_id)
            self.assertEqual(row["user_canonical_class"], "dosa")
            self.assertEqual(row["review_notes"], "Verified crispy dosa")

        # Verify production training manifest was NOT modified
        self.assertEqual(TRAIN_MANIFEST_PATH.stat().st_mtime, prod_mtime)

    # -------------------------------------------------------------------------
    # Test 14 & 15: Rejection Requires Double Confirmation and Deletes Image
    # -------------------------------------------------------------------------
    def test_14_15_rejection_requires_confirmation_and_deletes_image_retaining_metadata(self) -> None:
        """Verify rejection requires confirmation, deletes image, and keeps metadata."""
        sub_res = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.75,
            user_canonical_class="idli",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        sub_id = sub_res["submission_id"]
        pending_file = self.pending_images_dir / f"{sub_id}.jpg"
        self.assertTrue(pending_file.exists())

        # Attempt reject without confirm_delete=True
        rej1 = reject_submission(
            submission_id=sub_id,
            confirm_delete=False,
            registry_path=self.registry_path,
            pending_images_dir=self.pending_images_dir,
        )
        self.assertFalse(rej1["success"])
        self.assertTrue(rej1["requires_confirmation"])
        self.assertTrue(pending_file.exists())  # Image must NOT be deleted yet!

        # Now reject with confirm_delete=True
        rej2 = reject_submission(
            submission_id=sub_id,
            confirm_delete=True,
            review_notes="Blurry non-food image",
            registry_path=self.registry_path,
            pending_images_dir=self.pending_images_dir,
        )
        self.assertTrue(rej2["success"])

        # Image file must now be permanently deleted
        self.assertFalse(pending_file.exists())

        # Metadata must remain in registry with status 'rejected'
        submissions = load_pending_registry(self.registry_path)
        self.assertEqual(len(submissions), 1)
        record = submissions[0]
        self.assertEqual(record["submission_id"], sub_id)
        self.assertEqual(record["status"], "rejected")
        self.assertTrue(record["image_deleted"])
        self.assertEqual(record["review_notes"], "Blurry non-food image")

    # -------------------------------------------------------------------------
    # Test 16: Pending Submissions Can Be Cleaned Up After 60 Days
    # -------------------------------------------------------------------------
    def test_16_pending_submissions_can_be_cleaned_up_after_60_days(self) -> None:
        """Verify cleanup_expired_pending_submissions deletes images older than threshold."""
        # 1. Create a recent submission (10 days old)
        res_recent = submit_feedback(
            image_input=self.test_img,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="dal",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        id_recent = res_recent["submission_id"]

        # 2. Create an old submission (65 days old)
        # Create second synthetic image
        img_old = Image.new("RGB", (224, 224), color=(20, 40, 60))
        res_old = submit_feedback(
            image_input=img_old,
            predicted_canonical_class="biryani",
            predicted_confidence=0.88,
            user_canonical_class="naan",
            consent_given=True,
            registry_path=self.registry_path,
            images_dir=self.pending_images_dir,
        )
        id_old = res_old["submission_id"]

        # Backdate the second submission to 65 days ago in the registry
        submissions = load_pending_registry(self.registry_path)
        old_time = (datetime.now() - timedelta(days=65)).isoformat()
        for s in submissions:
            if s["submission_id"] == id_old:
                s["submission_timestamp"] = old_time
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(submissions, f)

        # Run 60-day cleanup
        clean_res = cleanup_expired_pending_submissions(
            max_age_days=60,
            registry_path=self.registry_path,
            pending_images_dir=self.pending_images_dir,
        )
        self.assertTrue(clean_res["success"])
        self.assertEqual(clean_res["cleaned_count"], 1)

        # Recent image should still exist
        self.assertTrue((self.pending_images_dir / f"{id_recent}.jpg").exists())

        # Old image should be deleted
        self.assertFalse((self.pending_images_dir / f"{id_old}.jpg").exists())

        # Old record marked as expired
        updated_subs = load_pending_registry(self.registry_path)
        old_rec = [s for s in updated_subs if s["submission_id"] == id_old][0]
        self.assertEqual(old_rec["status"], "expired")
        self.assertTrue(old_rec["image_deleted"])


if __name__ == "__main__":
    unittest.main()

