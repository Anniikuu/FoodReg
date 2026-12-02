"""Automated verification suite for Phase 8 Step 4: Food Recognition & Correction Feature Redesign.

Verifies:
1. Image upload and preview rendering (including empty state).
2. MobileNetV2 prediction display with confidence.
3. User correction selection and confirmation dialog.
4. DINOv2 advisory messages for all four outcomes (MATCH, UNCERTAIN, MISMATCH, INSUFFICIENT_REFERENCES).
5. Non-blocking verification behavior across all outcomes.
6. Portion input validation (>0, decimals, limits).
7. Nutrition calculation display for verified foods.
8. Unresolved food handling (nutrition unavailable, logging disabled).
9. Meal logging success, session state updates, and duplicate click prevention.
10. Optional developer feedback submission (consent requirement and duplicate prevention).
11. Prediction caching (no redundant inference on identical image).
"""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

from app.main import get_food_classes_and_display_names
from feedback.manager import load_pending_registry
from models.dinov2_verifier import DINOv2Verifier
import models.mobilenet as mobilenet_module
from nutrition.calculator import calculate_nutrition
from nutrition.tracker import get_daily_nutrition_summary


class TestPhase8Step4Recognition(unittest.TestCase):
    """Focused test suite for redesigned Food Recognition & Correction section."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create sample test image fixtures."""
        cls.test_img = Image.new("RGB", (224, 224), color=(180, 120, 70))
        buf = io.BytesIO()
        cls.test_img.save(buf, format="JPEG")
        cls.test_img_bytes = buf.getvalue()

        cls.test_img2 = Image.new("RGB", (224, 224), color=(60, 140, 210))
        buf2 = io.BytesIO()
        cls.test_img2.save(buf2, format="JPEG")
        cls.test_img2_bytes = buf2.getvalue()

    def setUp(self) -> None:
        """Create isolated temporary directory for meal logs and patch config to guarantee production safety."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"
        self._cfg_patcher = patch("config.config.MEAL_LOG_PATH", self.test_log_path)
        self._cfg_patcher.start()
        self._trk_patcher = patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path)
        self._trk_patcher.start()

    def tearDown(self) -> None:
        """Clean up patches and temporary directory."""
        self._trk_patcher.stop()
        self._cfg_patcher.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Image Upload & Preview Rendering (Empty state vs Uploaded)
    # -------------------------------------------------------------------------
    def test_01_image_upload_and_preview_rendering(self) -> None:
        """Verify empty state guidance card when no image is uploaded and preview upon upload."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Before upload: empty state card is rendered
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("Upload a Food Photo to Begin", all_markdown)
        self.assertIn("Drag and drop or browse an image of your meal", all_markdown)
        self.assertEqual(len(at.file_uploader), 1)
        self.assertEqual(len(at.selectbox), 0)
        self.assertEqual(len(at.number_input), 0)

        # Upload valid image
        at.file_uploader[0].upload("meal.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # After upload: image preview rendered, empty state card absent
        self.assertTrue(len(at.image) >= 1)
        if hasattr(at.image[0], "caption"):
            self.assertEqual(at.image[0].caption, "Uploaded Image")
        elif hasattr(at.image[0], "proto") and hasattr(at.image[0].proto, "caption"):
            self.assertEqual(at.image[0].proto.caption, "Uploaded Image")
        all_markdown_after = " ".join([m.value for m in at.markdown])
        self.assertNotIn("Upload a Food Photo to Begin", all_markdown_after)

    # -------------------------------------------------------------------------
    # 2. MobileNetV2 Prediction Display
    # -------------------------------------------------------------------------
    def test_02_mobilenet_prediction_display(self) -> None:
        """Verify MobileNetV2 predicted food item and confidence are clearly displayed."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("meal.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("Predicted Food:", all_markdown)
        self.assertIn("Confidence:", all_markdown)

        # Verify predicted class is stored in session state
        pred_class = at.session_state.get("selected_food_class")
        classes, display_name_map = get_food_classes_and_display_names()
        self.assertIn(pred_class, classes)
        self.assertIn(display_name_map[pred_class], all_markdown)

    # -------------------------------------------------------------------------
    # 3. User Correction Selection and Confirmation Dialog
    # -------------------------------------------------------------------------
    def test_03_user_correction_selection_and_confirmation(self) -> None:
        """Verify user label correction requires explicit confirmation, with Go Back and Confirm flows."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("meal.jpg", self.test_img_bytes).run(timeout=30)
        orig_class = at.session_state["selected_food_class"]
        new_class = "dosa" if orig_class != "dosa" else "biryani"

        # Change dropdown selection to differing food
        at.selectbox[0].select(new_class).run(timeout=30)
        self.assertFalse(at.exception)

        # Confirmation warning must be displayed
        self.assertTrue(any("Confirm Label Correction" in w.value for w in at.warning))
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        go_back_btns = [b for b in at.button if b.key == "btn_go_back_correction"]
        self.assertEqual(len(confirm_btns), 1)
        self.assertEqual(len(go_back_btns), 1)

        # Nutrition and logging are blocked while unconfirmed
        self.assertEqual(len(at.number_input), 0)
        self.assertEqual(len([b for b in at.button if b.label == "Log Meal"]), 0)

        # Test Go Back
        go_back_btns[0].click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_food_class"], orig_class)
        self.assertFalse(any("Confirm Label Correction" in w.value for w in at.warning))
        self.assertEqual(len(at.number_input), 1)

        # Select differing food again and Confirm
        at.selectbox[0].select(new_class).run(timeout=30)
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Confirmed status notice displayed, portion input & logging unlocked
        self.assertTrue(any("Label correction confirmed" in s.value for s in at.success))
        self.assertEqual(at.session_state["selected_food_class"], new_class)
        self.assertEqual(len(at.number_input), 1)
        self.assertGreaterEqual(len(at.number_input), 1)
        self.assertEqual(len([b for b in at.button if b.label == "Log Meal"]), 1)

    # -------------------------------------------------------------------------
    # 4. DINOv2 Advisory Messages for All Four Outcomes
    # -------------------------------------------------------------------------
    def test_04_dinov2_advisory_messages_for_all_outcomes(self) -> None:
        """Verify advisory messages for MATCH, UNCERTAIN, MISMATCH, and INSUFFICIENT_REFERENCES."""
        app_path = PROJECT_ROOT / "app" / "main.py"

        outcomes_and_checks = [
            ("MATCH", lambda at: any("visual match confirmed" in c.value.lower() for c in at.caption)),
            ("UNCERTAIN", lambda at: any("inconclusive" in c.value.lower() for c in at.caption)),
            ("MISMATCH", lambda at: any("diverge from standard references" in w.value.lower() for w in at.warning)),
            ("INSUFFICIENT_REFERENCES", lambda at: any("limited" in c.value.lower() for c in at.caption)),
        ]

        for outcome, check_fn in outcomes_and_checks:
            with self.subTest(outcome=outcome):
                mock_res = {
                    "outcome": outcome,
                    "similarity_score": 0.78 if outcome == "MATCH" else (0.52 if outcome == "UNCERTAIN" else 0.32),
                    "claimed_class": "biryani",
                    "reference_count": 20 if outcome != "INSUFFICIENT_REFERENCES" else 2,
                    "tau_match": 0.62,
                    "tau_mismatch": 0.47,
                    "top_similarities": [0.78, 0.77, 0.76],
                    "message": f"Simulated {outcome}",
                }

                with patch.object(DINOv2Verifier, "verify", return_value=mock_res):
                    at = AppTest.from_file(str(app_path))
                    at.run(timeout=30)
                    at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
                    self.assertFalse(at.exception)

                    # Advisory message matches outcome
                    self.assertTrue(check_fn(at), f"Outcome check failed for {outcome}")

                    # User interface privacy: no internal math or model names leaked
                    all_text = " ".join(
                        [el.value for el in at.markdown]
                        + [el.value for el in at.warning]
                        + [el.value for el in at.caption]
                        + [el.value for el in at.info]
                    )
                    self.assertNotIn("0.62", all_text)
                    self.assertNotIn("0.47", all_text)
                    self.assertNotIn("384", all_text)
                    self.assertNotIn("dinov2", all_text.lower())
                    self.assertNotIn("vit-s/14", all_text.lower())
                    self.assertNotIn("cosine similarity", all_text.lower())

    # -------------------------------------------------------------------------
    # 5. Non-Blocking Verification Behavior Across All Outcomes
    # -------------------------------------------------------------------------
    def test_05_non_blocking_verification_across_all_outcomes(self) -> None:
        """Verify that MATCH, UNCERTAIN, MISMATCH, and INSUFFICIENT_REFERENCES never block meal logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"

        for outcome in ["MATCH", "UNCERTAIN", "MISMATCH", "INSUFFICIENT_REFERENCES"]:
            with self.subTest(outcome=outcome):
                mock_res = {
                    "outcome": outcome,
                    "similarity_score": 0.75,
                    "claimed_class": "biryani",
                    "reference_count": 20,
                    "tau_match": 0.62,
                    "tau_mismatch": 0.47,
                    "top_similarities": [0.75, 0.74, 0.73],
                    "message": f"Simulated {outcome}",
                }

                with patch.object(DINOv2Verifier, "verify", return_value=mock_res):
                    at = AppTest.from_file(str(app_path))
                    at.run(timeout=30)
                    at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)

                    # Ensure verified food is selected
                    at.selectbox[0].select("biryani").run(timeout=30)
                    confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
                    if confirm_btns:
                        confirm_btns[0].click().run(timeout=30)

                    # Select a mandatory meal category
                    if len(at.pills) > 0:
                        at.pills[0].select("Lunch").run(timeout=30)

                    # Portion input and Log Meal must be present and active
                    self.assertEqual(len(at.number_input), 1)
                    self.assertGreaterEqual(len(at.number_input), 1)
                    log_btns = [b for b in at.button if b.label == "Log Meal"]
                    self.assertEqual(len(log_btns), 1)

                    # Log Meal can be clicked and succeeds
                    log_btns[0].click().run(timeout=30)
                    self.assertFalse(at.exception)
                    all_notices = [el.value for el in list(at.info) + list(at.success)]
                    self.assertTrue(any("Successfully recorded" in n for n in all_notices))

    # -------------------------------------------------------------------------
    # 6. Portion Input Validation (>0, Decimals, Limits)
    # -------------------------------------------------------------------------
    def test_06_portion_input_validation_and_scaling(self) -> None:
        """Verify portion input constraints (1-2000g, step 10, default 100g) and nutrient scaling."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        at.selectbox[0].select("biryani").run(timeout=30)
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        if confirm_btns:
            confirm_btns[0].click().run(timeout=30)

        portion_widget = at.number_input[0]
        self.assertEqual(portion_widget.value, 100.0)
        self.assertEqual(portion_widget.min, 1.0)
        self.assertEqual(portion_widget.max, 2000.0)
        self.assertEqual(portion_widget.step, 10.0)

        # Baseline 100g Biryani is 104 kcal
        cal_100 = [m.value for m in at.metric if m.label == "Calories"][0]
        self.assertIn("104.0 kcal", cal_100)

        # Change portion to 250g -> 104 * 2.5 = 260.0 kcal
        at.number_input[0].set_value(250.0).run(timeout=30)
        self.assertFalse(at.exception)
        cal_250 = [m.value for m in at.metric if m.label == "Calories"][0]
        self.assertIn("260.0 kcal", cal_250)

    # -------------------------------------------------------------------------
    # 7. Nutrition Calculation Display for Verified Foods
    # -------------------------------------------------------------------------
    def test_07_nutrition_calculation_display_verified_foods(self) -> None:
        """Verify all 5 macronutrients are displayed with tabular metrics matching authoritative data."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        at.selectbox[0].select("biryani").run(timeout=30)
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        if confirm_btns:
            confirm_btns[0].click().run(timeout=30)

        expected_nutr = calculate_nutrition("biryani", 100.0)
        metric_dict = {m.label: m.value for m in at.metric}

        self.assertIn("Calories", metric_dict)
        self.assertIn("Protein", metric_dict)
        self.assertIn("Carbs", metric_dict)
        self.assertIn("Fat", metric_dict)
        self.assertIn("Fiber", metric_dict)

        self.assertIn(f"{expected_nutr['calories']:.1f}", metric_dict["Calories"])
        self.assertIn(f"{expected_nutr['protein_g']:.1f}", metric_dict["Protein"])
        self.assertIn(f"{expected_nutr['carbs_g']:.1f}", metric_dict["Carbs"])
        self.assertIn(f"{expected_nutr['fat_g']:.1f}", metric_dict["Fat"])
        self.assertIn(f"{expected_nutr['fiber_g']:.1f}", metric_dict["Fiber"])

    # -------------------------------------------------------------------------
    # 8. Unresolved Food Handling (Nutrition Unavailable, Logging Disabled)
    # -------------------------------------------------------------------------
    def test_08_unresolved_food_handling(self) -> None:
        """Verify selecting an unresolved food displays unavailable notice and disables meal logging."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)

        # Select unresolved food 'chole_bhature'
        at.selectbox[0].select("chole_bhature").run(timeout=30)
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Unresolved warning displayed
        self.assertTrue(any("unresolved in the database" in w.value for w in at.warning))

        # Meal logging button must NOT be rendered
        log_btns = [b for b in at.button if b.label == "Log Meal"]
        self.assertEqual(len(log_btns), 0)

    # -------------------------------------------------------------------------
    # 9. Meal Logging Success, Session State & Duplicate Prevention
    # -------------------------------------------------------------------------
    def test_09_meal_logging_success_and_duplicate_prevention(self) -> None:
        """Verify meal logging writes record, updates session state, and blocks duplicate clicks."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        at.selectbox[0].select("biryani").run(timeout=30)
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        if confirm_btns:
            confirm_btns[0].click().run(timeout=30)

        if len(at.pills) > 0:
            at.pills[0].select("Lunch").run(timeout=30)

        log_btn = [b for b in at.button if b.label == "Log Meal"][0]

        # First click: logs meal successfully
        log_btn.click().run(timeout=30)
        self.assertFalse(at.exception)
        all_notices = [el.value for el in list(at.info) + list(at.success)]
        self.assertTrue(any("Successfully recorded" in n for n in all_notices))

        # Session state is populated
        self.assertIsNotNone(at.session_state.get("last_logged_meal"))
        self.assertIsNotNone(at.session_state.get("meal_logged_timestamp"))
        self.assertEqual(at.session_state["last_logged_meal"]["canonical_name"], "biryani")

        # Second click with same image and portion: duplicate prevention warning triggered
        log_btn = [b for b in at.button if b.label == "Log Meal"][0]
        log_btn.click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Duplicate log prevented" in w.value for w in at.warning))

    # -------------------------------------------------------------------------
    # 10. Developer Feedback Submission (Consent Required & Duplicate Prevention)
    # -------------------------------------------------------------------------
    def test_10_feedback_submission_consent_and_duplicate_prevention(self) -> None:
        """Verify feedback drawer appears only on confirmed corrections, enforces consent, and prevents re-submission."""
        test_reg = Path(self.temp_dir) / "test_feedback_pending.json"
        test_img_dir = Path(self.temp_dir) / "test_feedback_images"

        with patch("feedback.manager.FEEDBACK_PENDING_REGISTRY", test_reg), \
             patch("feedback.manager.FEEDBACK_PENDING_IMAGES_DIR", test_img_dir):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.run(timeout=30)

            at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
            pred_food = at.session_state["selected_food_class"]

            # Before correction: feedback section must not be present
            all_markdown_before = " ".join([m.value for m in at.markdown])
            self.assertNotIn("Help Improve AI Food Recognition", all_markdown_before)

            # Correct food and confirm
            classes, _ = get_food_classes_and_display_names()
            alt_food = [c for c in classes if c != pred_food and c == "dosa"][0]
            at.selectbox[0].select(alt_food).run(timeout=30)
            confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
            confirm_btn.click().run(timeout=30)

            # Now feedback section is present
            all_markdown_after = " ".join([m.value for m in at.markdown])
            self.assertIn("Help Improve AI Food Recognition", all_markdown_after)

            fb_submit_btns = [b for b in at.button if b.key and b.key.startswith("btn_fb_")]
            self.assertEqual(len(fb_submit_btns), 1)

            # 1. Click submit without checking consent -> warning, nothing saved
            fb_submit_btns[0].click().run(timeout=30)
            self.assertTrue(any("check the consent box" in w.value for w in at.warning))
            self.assertFalse(test_reg.exists())

            # 2. Check consent and submit -> success, saved to isolated test registry
            consent_checkboxes = [c for c in at.checkbox if c.key and c.key.startswith("consent_")]
            self.assertEqual(len(consent_checkboxes), 1)
            consent_checkboxes[0].check().run(timeout=30)

            fb_submit_btns = [b for b in at.button if b.key and b.key.startswith("btn_fb_")]
            fb_submit_btns[0].click().run(timeout=30)
            self.assertFalse(at.exception)

            # Submission persisted in isolated test registry
            self.assertTrue(test_reg.exists())
            pending_records = load_pending_registry(test_reg)
            self.assertEqual(len(pending_records), 1)
            self.assertEqual(pending_records[0]["user_canonical_class"], "dosa")
            self.assertEqual(pending_records[0]["status"], "pending")

            # Success message displayed in UI
            all_success = [s.value for s in at.success]
            self.assertTrue(any("Feedback submitted" in s or "submitted" in s.lower() for s in all_success))

            # Re-run: displays already submitted info and hides submission form
            at.run(timeout=30)
            all_info = [i.value for i in at.info]
            self.assertTrue(any("Feedback submitted for this correction" in i for i in all_info))
            self.assertEqual(len([b for b in at.button if b.key and b.key.startswith("btn_fb_")]), 0)

    # -------------------------------------------------------------------------
    # 11. Prediction Caching (No Re-Inference on Identical Image)
    # -------------------------------------------------------------------------
    def test_11_prediction_caching_behavior(self) -> None:
        """Verify MobileNetV2 predict_image is called once per unique image and cached across reruns."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        real_predict = mobilenet_module.predict_image
        call_count = [0]

        def spy_predict(*args, **kwargs):
            call_count[0] += 1
            return real_predict(*args, **kwargs)

        with patch.object(mobilenet_module, "predict_image", spy_predict):
            at = AppTest.from_file(str(app_path))
            at.run(timeout=30)
            self.assertEqual(call_count[0], 0)

            # Upload image 1 -> inference run once
            at.file_uploader[0].upload("img1.jpg", self.test_img_bytes).run(timeout=30)
            self.assertEqual(call_count[0], 1)

            # Rerun without changes -> cached, count remains 1
            at.run(timeout=30)
            self.assertEqual(call_count[0], 1)

            # Change portion size -> cached, count remains 1
            at.number_input[0].set_value(175.0).run(timeout=30)
            self.assertEqual(call_count[0], 1)

            # Change dropdown selection and confirm -> cached, count remains 1
            curr_class = at.session_state["selected_food_class"]
            alt_class = "idli" if curr_class != "idli" else "dosa"
            at.selectbox[0].select(alt_class).run(timeout=30)
            confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
            if confirm_btns:
                confirm_btns[0].click().run(timeout=30)
            self.assertEqual(call_count[0], 1)

            # Upload different image -> fresh inference triggered!
            at.file_uploader[0].upload("img2.jpg", self.test_img2_bytes).run(timeout=30)
            self.assertEqual(call_count[0], 2)

    # -------------------------------------------------------------------------
    # 12. Direct Sidebar Navigation Requires Category Selection
    # -------------------------------------------------------------------------
    def test_12_direct_sidebar_navigation_requires_category_selection(self) -> None:
        """Verify direct navigation to Recognition leaves category unselected by default."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Navigate directly to Recognize & Log Meal via sidebar
        at.sidebar.radio[0].set_value("Recognize & Log Meal").run(timeout=30)
        self.assertFalse(at.exception)

        # Category pills must be present and initially unselected (None)
        self.assertTrue(len(at.pills) >= 1)
        self.assertIsNone(at.pills[0].value)
        self.assertIsNone(at.session_state.get("selected_meal_category"))

        # Clear required notice must be visible
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("Required: Please select a category", all_markdown)

    # -------------------------------------------------------------------------
    # 13. Logging is Blocked When No Category is Selected
    # -------------------------------------------------------------------------
    def test_13_logging_blocked_when_no_category_selected(self) -> None:
        """Verify Log Meal button is disabled and prevents saving when category is not selected."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        at.selectbox[0].select("biryani").run(timeout=30)
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        if confirm_btns:
            confirm_btns[0].click().run(timeout=30)

        # Category remains unselected
        self.assertIsNone(at.pills[0].value)

        # Log Meal button must be disabled
        log_btns = [b for b in at.button if b.label == "Log Meal"]
        self.assertEqual(len(log_btns), 1)
        self.assertTrue(log_btns[0].disabled)

        # Verified that user cannot log without category, and no meal was saved
        self.assertIsNone(at.session_state.get("last_logged_meal"))
        self.assertTrue(any("select a meal category" in el.value.lower() for el in list(at.info) + list(at.warning)))

    # -------------------------------------------------------------------------
    # 14. All Four Categories Can Be Selected and Changed Before Logging
    # -------------------------------------------------------------------------
    def test_14_all_four_categories_selectable_and_changeable(self) -> None:
        """Verify all four categories (Breakfast, Lunch, Dinner, Snacks) can be selected and switched."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        categories = ["Breakfast", "Lunch", "Dinner", "Snacks"]
        for cat in categories:
            with self.subTest(category=cat):
                at.pills[0].select(cat).run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(at.pills[0].value, cat)
                self.assertEqual(at.session_state.get("selected_meal_category"), cat)
                all_markdown = " ".join([m.value for m in at.markdown])
                self.assertIn("Selected Category:</span>", all_markdown)
                self.assertIn(cat, all_markdown)

    # -------------------------------------------------------------------------
    # 15. Meal Logging Stores the Selected Category
    # -------------------------------------------------------------------------
    def test_15_meal_logging_stores_selected_category(self) -> None:
        """Verify meal logging successfully persists the exact selected meal category."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.run(timeout=30)

        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        at.selectbox[0].select("biryani").run(timeout=30)
        confirm_btns = [b for b in at.button if b.key == "btn_confirm_correction"]
        if confirm_btns:
            confirm_btns[0].click().run(timeout=30)

        # Select Dinner
        at.pills[0].select("Dinner").run(timeout=30)
        log_btn = [b for b in at.button if b.label == "Log Meal"][0]
        self.assertFalse(log_btn.disabled)

        log_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Verify session state and persisted record contain 'dinner'
        logged = at.session_state.get("last_logged_meal")
        self.assertIsNotNone(logged)
        self.assertEqual(logged.get("meal_category"), "dinner")

    # -------------------------------------------------------------------------
    # 16. Preselected Category State Preparation (Step 5 Preparation)
    # -------------------------------------------------------------------------
    def test_16_preselected_category_from_session_state(self) -> None:
        """Verify passing preselected_meal_category initializes the selector without default silencing."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["preselected_meal_category"] = "breakfast"
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Selector must be initialized to Breakfast
        self.assertEqual(at.pills[0].value, "Breakfast")
        self.assertEqual(at.session_state.get("selected_meal_category"), "Breakfast")


if __name__ == "__main__":
    unittest.main()
