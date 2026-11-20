"""Automated unit and integration test suite for Phase 8 Step 5:
Dashboard Add Meal Navigation, Meal Allocations & Editable Nutrition.

Strictly isolated using temporary storage:
- Patches config.config.MEAL_LOG_PATH and nutrition.tracker.MEAL_LOG_PATH
- Patches config.config.USER_PROFILE_PATH and nutrition.targets.USER_PROFILE_PATH
- Patches get_dinov2_verifier to avoid downloading/loading DINOv2 model
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

import config.config as cfg
from nutrition.targets import (
    get_default_meal_allocations,
    get_meal_allocations,
    save_meal_allocations,
    save_user_profile,
)
from nutrition.tracker import (
    add_meal_record,
    get_all_meal_records,
    get_daily_nutrition_summary,
)


MAIN_APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


class TestPhase8Step5DashboardNavAllocations(unittest.TestCase):
    """Test suite for Phase 8 Step 5 features with guaranteed storage isolation."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="calc_test_p8s5_")
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"
        self.test_profile_path = Path(self.temp_dir) / "test_user_profile.json"

        # Initialize mock profile with 2000 kcal target
        mock_profile = {
            "profile": {
                "name": "Test Runner",
                "age_years": 25,
                "sex": "male",
                "height_cm": 175.0,
                "weight_kg": 70.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            "targets": {
                "bmr_kcal": 1673.75,
                "tdee_kcal": 2008.5,
                "daily_calorie_target_kcal": 2000.0,
                "goal_adjustment_kcal": 0.0,
                "activity_multiplier": 1.2,
            },
            "meal_allocations": {
                "breakfast": 400.0,
                "lunch": 700.0,
                "dinner": 700.0,
                "snacks": 200.0,
            },
        }
        with open(self.test_profile_path, "w", encoding="utf-8") as f:
            json.dump(mock_profile, f, indent=2)

        # Setup patches
        self.patch_cfg_log = patch("config.config.MEAL_LOG_PATH", self.test_log_path)
        self.patch_trk_log = patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path)
        self.patch_cfg_prof = patch("config.config.USER_PROFILE_PATH", self.test_profile_path)
        self.patch_tgt_prof = patch("nutrition.targets.USER_PROFILE_PATH", self.test_profile_path)
        self.patch_dino = patch("app.main.get_dinov2_verifier")

        self.patch_cfg_log.start()
        self.patch_trk_log.start()
        self.patch_cfg_prof.start()
        self.patch_tgt_prof.start()
        self.mock_dino = self.patch_dino.start()
        self.mock_dino.return_value.verify.return_value = {
            "outcome": "MATCH",
            "similarity_score": 0.95,
        }

    def tearDown(self):
        self.patch_dino.stop()
        self.patch_tgt_prof.stop()
        self.patch_cfg_prof.stop()
        self.patch_trk_log.stop()
        self.patch_cfg_log.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Meal Allocations
    # -------------------------------------------------------------------------
    def test_01_default_allocations_sum_to_daily_target(self):
        """Verify default allocations remain 20%, 35%, 35%, 10% and sum to 100% of target."""
        allocs = get_default_meal_allocations(2000.0)
        self.assertEqual(allocs["breakfast"], 400.0)
        self.assertEqual(allocs["lunch"], 700.0)
        self.assertEqual(allocs["dinner"], 700.0)
        self.assertEqual(allocs["snacks"], 200.0)
        self.assertAlmostEqual(sum(allocs.values()), 2000.0, places=1)

    def test_02_custom_allocations_scale_when_target_changes(self):
        """When daily calorie target changes, custom allocations update proportionally."""
        profile = {
            "targets": {"daily_calorie_target_kcal": 2500.0},
            "meal_allocations": {
                "breakfast": 500.0,  # 25% of 2000
                "lunch": 700.0,      # 35% of 2000
                "dinner": 600.0,     # 30% of 2000
                "snacks": 200.0,     # 10% of 2000
            },
        }
        # Target changed from 2000 to 2500
        new_allocs = get_meal_allocations(profile_payload=profile)
        self.assertAlmostEqual(sum(new_allocs.values()), 2500.0, places=1)
        self.assertAlmostEqual(new_allocs["breakfast"], 625.0, places=1)
        self.assertAlmostEqual(new_allocs["lunch"], 875.0, places=1)
        self.assertAlmostEqual(new_allocs["dinner"], 750.0, places=1)
        self.assertAlmostEqual(new_allocs["snacks"], 250.0, places=1)

    # -------------------------------------------------------------------------
    # 2. Tracker Custom Nutrition & Custom Food
    # -------------------------------------------------------------------------
    def test_03_tracker_supports_custom_nutrition_overrides(self):
        """Verify add_meal_record stores user-edited nutrition values."""
        custom_nutr = {
            "calories": 350.0,
            "protein_g": 22.5,
            "carbs_g": 30.0,
            "fat_g": 15.0,
            "fiber_g": 4.0,
        }
        res = add_meal_record(
            food_identifier="burger",
            quantity_g=120.0,
            date="2026-11-19",
            meal_category="lunch",
            log_path=self.test_log_path,
            custom_nutrition=custom_nutr,
        )
        self.assertTrue(res["success"])
        record = res["record"]
        self.assertEqual(record["food_name"], "Burger")
        self.assertEqual(record["calories_kcal"], 350.0)
        self.assertEqual(record["protein_g"], 22.5)
        self.assertEqual(record["meal_category"], "lunch")

    def test_04_tracker_supports_unlisted_custom_food(self):
        """Verify unlisted custom food (e.g. Jalebi) can be logged with manual nutrition."""
        custom_nutr = {
            "calories": 450.0,
            "protein_g": 3.0,
            "carbs_g": 85.0,
            "fat_g": 12.0,
            "fiber_g": 1.5,
        }
        res = add_meal_record(
            food_identifier="custom",
            quantity_g=100.0,
            date="2026-11-19",
            meal_category="snacks",
            log_path=self.test_log_path,
            custom_nutrition=custom_nutr,
            custom_food_name="Jalebi",
        )
        self.assertTrue(res["success"])
        record = res["record"]
        self.assertEqual(record["food_id"], "CUSTOM")
        self.assertEqual(record["food_name"], "Jalebi")
        self.assertEqual(record["canonical_name"], "jalebi")
        self.assertEqual(record["calories_kcal"], 450.0)
        self.assertEqual(record["meal_category"], "snacks")

    def test_05_tracker_rejects_negative_or_missing_nutrients(self):
        """Verify negative or invalid custom nutrient values are rejected."""
        bad_nutr = {
            "calories": -100.0,
            "protein_g": 10.0,
            "carbs_g": 20.0,
            "fat_g": 5.0,
            "fiber_g": 2.0,
        }
        res = add_meal_record(
            food_identifier="burger",
            quantity_g=100.0,
            date="2026-11-19",
            meal_category="lunch",
            log_path=self.test_log_path,
            custom_nutrition=bad_nutr,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "invalid_nutrition")

    # -------------------------------------------------------------------------
    # 3. Streamlit AppTest Navigation & Integration
    # -------------------------------------------------------------------------
    def test_06_dashboard_add_meal_wires_to_recognition_with_preselected_category(self):
        """Verify Dashboard Add Meal button navigates to Recognition with category preselected."""
        at = AppTest.from_file(MAIN_APP_PATH, default_timeout=30)
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.run()

        # Find Add Meal for Breakfast
        add_btn = None
        for b in at.button:
            if b.key == "btn_dash_add_breakfast":
                add_btn = b
                break

        self.assertNotNull = getattr(self, "assertNotNull", lambda x: self.assertTrue(x is not None))
        self.assertTrue(add_btn is not None, "btn_dash_add_breakfast not found")

        add_btn.click().run()

        # Destination should now be Recognize & Log Meal
        self.assertEqual(at.session_state.get("app_navigation_destination"), "Recognize & Log Meal")
        # Category selector should be preselected to Breakfast
        self.assertEqual(at.session_state.get("meal_category_selector"), "Breakfast")
        self.assertEqual(at.session_state.get("selected_meal_category"), "Breakfast")

    def test_07_direct_sidebar_nav_resets_category_selection(self):
        """Verify direct sidebar navigation to Recognize & Log Meal requires manual category."""
        at = AppTest.from_file(MAIN_APP_PATH, default_timeout=30)
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.run()

        # Navigate via sidebar radio
        at.sidebar.radio[0].set_value("Recognize & Log Meal").run(timeout=30)

        self.assertEqual(at.session_state.get("app_navigation_destination"), "Recognize & Log Meal")
        self.assertIsNone(at.session_state.get("meal_category_selector"))
        self.assertIsNone(at.session_state.get("selected_meal_category"))

    def test_08_editable_nutrition_scaled_by_quantity(self):
        """Verify nutrition fields are editable and scale with quantity."""
        sample_img_path = Path("data/staging/ewanlong/burger/001.jpg")
        if not sample_img_path.exists():
            self.skipTest("Sample image not found")

        at = AppTest.from_file(MAIN_APP_PATH, default_timeout=30)
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Recognize & Log Meal"
        at.session_state["selected_meal_category"] = "Lunch"
        at.session_state["meal_category_selector"] = "Lunch"
        at.run()

        # Upload image using positional arguments (filename, data)
        at.file_uploader[0].upload(
            "001.jpg",
            sample_img_path.read_bytes(),
        ).run(timeout=30)

        # Check that editable nutrition fields exist
        self.assertIn("nutr_cals_100g", at.session_state)
        orig_cals_100 = at.session_state["nutr_cals_100g"]
        self.assertGreater(orig_cals_100, 0)

        # Modify quantity to 200g
        qty_input = None
        for num in at.number_input:
            if num.key == "meal_quantity_g_input":
                qty_input = num
                break
        self.assertTrue(qty_input is not None)
        qty_input.set_value(200.0).run(timeout=30)

        # Verify scaled calories in metric
        metrics = {m.label: m.value for m in at.metric}
        self.assertIn("Calories", metrics)
        expected_cals = f"{orig_cals_100 * 2.0:.1f} kcal"
        self.assertEqual(metrics["Calories"], expected_cals)


if __name__ == "__main__":
    unittest.main()
