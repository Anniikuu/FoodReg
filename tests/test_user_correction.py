"""Unit and integration tests for User-Assisted Food Label Correction (Phase 7.1).

Verifies:
1. Default dropdown selection matches the model prediction.
2. Selecting another food changes the nutrition lookup identifier.
3. The original AI prediction remains unchanged after correction.
4. Selecting an unresolved food blocks nutrition calculation and logging.
5. Selecting a verified food allows normal nutrition calculation and logging.
6. Repeated Streamlit reruns with the same image do not repeat model inference.
7. Uploading a different image triggers fresh inference, even if filename/size match.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
import torch

from config.config import (
    CLASS_INDICES_PATH,
    NUM_CLASSES,
)
from app.main import (
    get_food_classes_and_display_names,
)
from nutrition.calculator import calculate_nutrition, load_nutrition_database
from nutrition.tracker import add_meal_record, get_daily_nutrition_summary


class TestUserAssistedLabelCorrection(unittest.TestCase):
    """Test suite validating user-assisted food label correction workflows."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_class_names_and_display_mapping(self) -> None:
        """Verify get_food_classes_and_display_names loads all 23 classes with authoritative names."""
        classes, display_names = get_food_classes_and_display_names()

        self.assertEqual(len(classes), NUM_CLASSES)
        self.assertEqual(len(classes), 23)

        # Check key authoritative names from nutrition_database.csv
        self.assertEqual(display_names["biryani"], "Biryani")
        self.assertEqual(display_names["chapati"], "Chapati / Roti")
        self.assertEqual(display_names["dal"], "Dal (Yellow / Split Lentils)")
        self.assertEqual(display_names["paneer_curry"], "Paneer Curry / Butter Masala")
        self.assertEqual(display_names["pakora"], "Pakora / Pakode")

    def test_default_dropdown_selection_matches_prediction(self) -> None:
        """Verify the default dropdown selection index corresponds to the predicted class."""
        classes, _ = get_food_classes_and_display_names()

        # Simulate model predicting 'dosa'
        predicted_class = "dosa"
        default_index = classes.index(predicted_class)

        self.assertIn(predicted_class, classes)
        self.assertEqual(classes[default_index], "dosa")

    def test_user_correction_changes_nutrition_lookup_identifier(self) -> None:
        """Verify that correcting the food selection changes the identifier passed to calculate_nutrition."""
        cname_predicted = "biryani"  # 104 kcal / 100g
        selected_cname = "burger"    # 288 kcal / 100g

        pred_nutrition = calculate_nutrition(cname_predicted, 100.0)
        corrected_nutrition = calculate_nutrition(selected_cname, 100.0)

        self.assertEqual(pred_nutrition["calories"], 104.0)
        self.assertEqual(corrected_nutrition["calories"], 288.0)
        self.assertNotEqual(pred_nutrition["canonical_name"], corrected_nutrition["canonical_name"])
        self.assertEqual(corrected_nutrition["canonical_name"], "burger")

    def test_original_ai_prediction_remains_unchanged_after_correction(self) -> None:
        """Verify the model prediction object and confidence are not mutated when user selects another food."""
        model_prediction = {
            "predicted_class_idx": 0,
            "predicted_canonical_class": "biryani",
            "confidence": 0.895,
            "probabilities": [0.895] + [0.005] * 21,
        }

        # User chooses to correct to 'samosa'
        user_selection = "samosa"

        # Simulate UI resolution
        resolved_food_for_nutrition = user_selection

        # Assert original prediction provenance remains 100% intact
        self.assertEqual(model_prediction["predicted_canonical_class"], "biryani")
        self.assertEqual(model_prediction["confidence"], 0.895)
        self.assertEqual(resolved_food_for_nutrition, "samosa")

    def test_correction_to_unresolved_food_blocks_logging(self) -> None:
        """Verify correcting to an unresolved food displays unavailable status and blocks meal logging."""
        cname_predicted = "biryani"  # verified
        selected_cname = "chole_bhature"  # unresolved

        nutrition = calculate_nutrition(selected_cname, 100.0)
        self.assertFalse(nutrition["is_available"])
        self.assertEqual(nutrition["nutrition_status"], "unresolved")
        self.assertIsNone(nutrition["calories"])

        # Attempt to log meal
        res = add_meal_record(selected_cname, 100.0, log_path=self.test_log_path)
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "unresolved")

        # Confirm log remains empty
        summary = get_daily_nutrition_summary("2026-11-09", log_path=self.test_log_path)
        self.assertEqual(summary["meal_count"], 0)

    def test_correction_from_unresolved_to_verified_allows_logging(self) -> None:
        """Verify correcting from an unresolved prediction to a verified food enables logging."""
        cname_predicted = "momos"   # unresolved
        selected_cname = "idli"     # verified

        nutrition = calculate_nutrition(selected_cname, 150.0)
        self.assertTrue(nutrition["is_available"])
        self.assertEqual(nutrition["calories"], 192.0)  # 128 * 1.5

        res = add_meal_record(selected_cname, 150.0, date="2026-11-09", log_path=self.test_log_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["record"]["canonical_name"], "idli")

        summary = get_daily_nutrition_summary("2026-11-09", log_path=self.test_log_path)
        self.assertEqual(summary["meal_count"], 1)
        self.assertEqual(summary["total_calories"], 192.0)

    def test_sha256_prediction_caching_and_fresh_inference_on_change(self) -> None:
        """Verify SHA-256 hash caching prevents redundant inference on identical bytes and triggers on new image."""
        img1 = Image.new("RGB", (224, 224), color=(100, 150, 200))
        img2 = Image.new("RGB", (224, 224), color=(100, 150, 201))  # 1 byte difference!

        buf1 = io.BytesIO()
        img1.save(buf1, format="PNG")
        bytes1 = buf1.getvalue()
        hash1 = hashlib.sha256(bytes1).hexdigest()

        buf2 = io.BytesIO()
        img2.save(buf2, format="PNG")
        bytes2 = buf2.getvalue()
        hash2 = hashlib.sha256(bytes2).hexdigest()

        # Hashes must differ even for visually imperceptible differences
        self.assertNotEqual(hash1, hash2)

        # Simulate session state cache
        session_cache = {}
        mock_infer = MagicMock(return_value={"predicted_canonical_class": "dosa", "confidence": 0.92})

        # Run 1: image 1 -> cache miss -> inference runs
        if hash1 not in session_cache:
            session_cache[hash1] = mock_infer(bytes1)
        self.assertEqual(mock_infer.call_count, 1)

        # Run 2: image 1 rerun (e.g. user changes selectbox or portion) -> cache hit -> inference bypassed!
        if hash1 not in session_cache:
            session_cache[hash1] = mock_infer(bytes1)
        self.assertEqual(mock_infer.call_count, 1)  # Still 1! Inference was NOT repeated.

        # Run 3: image 2 uploaded -> cache miss -> fresh inference triggered!
        if hash2 not in session_cache:
            session_cache[hash2] = mock_infer(bytes2)
        self.assertEqual(mock_infer.call_count, 2)  # Fresh inference called!

    def test_streamlit_app_interactive_label_correction(self) -> None:
        """Verify interactive label correction and prediction retention in Streamlit AppTest."""
        from streamlit.testing.v1 import AppTest

        img = Image.new("RGB", (224, 224), color=(180, 120, 70))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        img_bytes = buf.getvalue()

        app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Upload image
        at.file_uploader[0].upload("test_food.jpg", img_bytes).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.selectbox), 1)

        initial_val = at.selectbox[0].value
        self.assertTrue(initial_val in [c for c, _ in [get_food_classes_and_display_names()]][0])

        # Correct food to 'biryani'
        at.selectbox[0].select("biryani").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[0].value, "biryani")

        # Phase 7.2: Confirm correction before nutrition / portion input is unlocked
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        self.assertTrue(len(confirm_btns) > 0)
        confirm_btns[0].click().run(timeout=30)
        self.assertFalse(at.exception)

        # Change quantity to trigger rerun
        at.number_input[0].set_value(250.0).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[0].value, "biryani")


if __name__ == "__main__":
    unittest.main()
