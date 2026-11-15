"""Automated unit and integration test suite for Phase 8 Step 3: Daily Dashboard Redesign.

Verifies:
1. No meal records: clean empty state, zero totals, no exceptions.
2. Missing user calorie target: graceful fallback ("Not configured", no fabricated percentages).
3. Zero calorie target: safe calculation without division by zero.
4. Calorie target exceeded: excess clearly displayed, negative remaining not shown as positive balance.
5. Date switching: date changes correctly update all dashboard metrics and sections.
6. Missing optional macro targets: displays actual consumed quantities without fabricated completion percentages.
7. Dashboard values match backend calculations: strict numerical consistency.
8. Complete Streamlit dashboard component rendering: gauge SVG, metrics, guidance, and meals table.
"""

from __future__ import annotations

import datetime
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import _generate_circular_gauge_svg, render_daily_nutrition_dashboard
from nutrition.recommendations import generate_nutrition_recommendation
from nutrition.targets import compute_calorie_comparison, save_user_profile
from nutrition.tracker import add_meal_record, get_daily_nutrition_summary


class TestPhase8Step3Dashboard(unittest.TestCase):
    """Focused test suite for redesigned Daily Nutrition Dashboard."""

    def setUp(self) -> None:
        """Create isolated temporary directory for profile and meal log."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_profile_path = Path(self.temp_dir) / "test_user_profile.json"
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_no_meal_records_empty_state(self) -> None:
        """Verify dashboard handles empty meal records with clean zero totals and empty state."""
        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        self.assertEqual(summary["meal_count"], 0)
        self.assertEqual(summary["total_calories"], 0.0)
        self.assertEqual(summary["total_protein_g"], 0.0)
        self.assertEqual(summary["total_carbs_g"], 0.0)
        self.assertEqual(summary["total_fat_g"], 0.0)
        self.assertEqual(summary["total_fiber_g"], 0.0)
        self.assertEqual(summary["meals"], [])

        comp = compute_calorie_comparison(summary["total_calories"], daily_target_calories=2000.0)
        self.assertEqual(comp["status"], "under")
        self.assertEqual(comp["consumed_calories"], 0.0)
        self.assertEqual(comp["remaining_calories"], 2000.0)
        self.assertEqual(comp["percent_of_target"], 0.0)

        # SVG gauge renders safely
        svg = _generate_circular_gauge_svg(0.0, 2000.0, 0.0, "under")
        self.assertIn("0%", svg)
        self.assertIn("0 / 2000 kcal", svg)
        self.assertIn("OF TARGET", svg)

    def test_02_missing_user_calorie_target(self) -> None:
        """Verify missing user calorie target is handled gracefully without fabricated targets."""
        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        comp = compute_calorie_comparison(summary["total_calories"], daily_target_calories=None)

        self.assertFalse(comp["has_target"])
        self.assertIsNone(comp["target_calories"])
        self.assertIsNone(comp["remaining_calories"])
        self.assertIsNone(comp["percent_of_target"])
        self.assertEqual(comp["status"], "no_target")
        self.assertIn("No user profile found", comp["message"])

        # SVG gauge renders neutral dashed indicator with NO TARGET
        svg = _generate_circular_gauge_svg(0.0, None, None, "no_target")
        self.assertIn("NO TARGET", svg)
        self.assertIn("stroke-dasharray", svg)

    def test_03_zero_calorie_target_safety(self) -> None:
        """Verify zero calorie target does not cause division by zero or errors."""
        comp = compute_calorie_comparison(consumed_calories=250.0, daily_target_calories=0.0)
        self.assertTrue(comp["has_target"])
        self.assertEqual(comp["target_calories"], 0.0)
        self.assertEqual(comp["consumed_calories"], 250.0)
        self.assertEqual(comp["remaining_calories"], -250.0)
        self.assertEqual(comp["percent_of_target"], 0.0)
        self.assertEqual(comp["status"], "exceeded")

        # SVG gauge handles target <= 0 safely
        svg = _generate_circular_gauge_svg(250.0, 0.0, 0.0, "exceeded")
        self.assertIn("NO TARGET", svg)

    def test_04_calorie_target_exceeded_handling(self) -> None:
        """Verify exceeded target clearly displays excess without showing negative remaining as positive balance."""
        comp = compute_calorie_comparison(consumed_calories=2450.0, daily_target_calories=2000.0)
        self.assertTrue(comp["has_target"])
        self.assertEqual(comp["status"], "exceeded")
        self.assertEqual(comp["remaining_calories"], -450.0)
        self.assertEqual(comp["percent_of_target"], 122.5)
        self.assertIn("exceeded by 450.00 kcal", comp["message"])

        # When status == exceeded, gauge reflects EXCEEDED status in coral
        svg = _generate_circular_gauge_svg(2450.0, 2000.0, 122.5, "exceeded")
        self.assertIn("#F43F5E", svg)
        self.assertIn("EXCEEDED", svg)
        self.assertIn("122%", svg)

    def test_05_date_switching_consistency(self) -> None:
        """Verify changing dates updates nutrition summary and meal records consistently."""
        date_a = "2026-11-10"
        date_b = "2026-11-11"

        # Record meals on two separate dates
        add_meal_record("idli", 100, date=date_a, log_path=self.test_log_path)
        add_meal_record("dosa", 150, date=date_b, log_path=self.test_log_path)

        summary_a = get_daily_nutrition_summary(date_a, log_path=self.test_log_path)
        summary_b = get_daily_nutrition_summary(date_b, log_path=self.test_log_path)

        self.assertEqual(summary_a["date"], date_a)
        self.assertEqual(summary_a["meal_count"], 1)
        self.assertEqual(summary_a["meals"][0]["canonical_name"], "idli")

        self.assertEqual(summary_b["date"], date_b)
        self.assertEqual(summary_b["meal_count"], 1)
        self.assertEqual(summary_b["meals"][0]["canonical_name"], "dosa")

        # Different calorie totals
        self.assertNotEqual(summary_a["total_calories"], summary_b["total_calories"])

    def test_06_missing_optional_macro_targets_no_fabrication(self) -> None:
        """Verify macronutrient cards display actual consumed values without fabricating targets."""
        add_meal_record("biryani", 200, date="2026-11-15", log_path=self.test_log_path)
        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)

        # Non-zero macros present
        self.assertGreater(summary["total_protein_g"], 0.0)
        self.assertGreater(summary["total_carbs_g"], 0.0)
        self.assertGreater(summary["total_fat_g"], 0.0)

        # Backend profile contains only daily calorie target, no macro gram targets
        save_user_profile(
            {
                "age_years": 28,
                "sex": "female",
                "height_cm": 165,
                "weight_kg": 58,
                "activity_level": "moderate",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        from nutrition.targets import load_user_profile
        profile = load_user_profile(profile_path=self.test_profile_path)
        self.assertIn("daily_calorie_target_kcal", profile["targets"])
        # Confirm no macro targets exist in profile targets
        self.assertNotIn("protein_target_g", profile["targets"])
        self.assertNotIn("fiber_target_g", profile["targets"])

    def test_07_dashboard_values_match_backend_calculations(self) -> None:
        """Verify strict numerical agreement between tracker calculations and comparison outputs."""
        add_meal_record("samosa", 100, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("dal_makhani", 150, date="2026-11-15", log_path=self.test_log_path)

        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        expected_calories = round(sum(m["calories_kcal"] for m in summary["meals"]), 2)
        expected_protein = round(sum(m["protein_g"] for m in summary["meals"]), 2)

        self.assertEqual(summary["total_calories"], expected_calories)
        self.assertEqual(summary["total_protein_g"], expected_protein)

        comparison = compute_calorie_comparison(summary["total_calories"], daily_target_calories=2000.0)
        self.assertEqual(comparison["consumed_calories"], expected_calories)
        self.assertEqual(comparison["remaining_calories"], round(2000.0 - expected_calories, 2))

    def test_08_streamlit_dashboard_elements_rendered(self) -> None:
        """Verify Streamlit AppTest renders redesigned dashboard, gauge SVG, and macro cards."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        self.assertFalse(at.exception, f"App threw exception: {at.exception}")

        # Obsolete Phase 1 setup banner is absent
        self.assertEqual(len(at.success), 0)

        # Header branding
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("🥗 FoodReg", all_markdown)
        self.assertIn("v8.0", all_markdown)

        # Dashboard components
        self.assertTrue(any("Daily Nutrition Dashboard" in h.value for h in at.header))
        self.assertEqual(len(at.date_input), 1)

        # Calorie Budget & Macros metrics
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Consumed", metric_labels)
        self.assertIn("Daily Target", metric_labels)
        self.assertIn("Remaining", metric_labels)
        self.assertIn("Protein", metric_labels)
        self.assertIn("Carbohydrates", metric_labels)
        self.assertIn("Fat", metric_labels)
        self.assertIn("Fiber", metric_labels)
        self.assertGreaterEqual(len(at.metric), 7)

        # Circular Gauge SVG rendered in markdown
        self.assertTrue(any("<svg" in m.value and "viewBox" in m.value for m in at.markdown))

        # Macronutrient accent borders rendered in markdown
        self.assertIn("#F43F5E", all_markdown)  # Protein Coral
        self.assertIn("#F59E0B", all_markdown)  # Carbs Amber
        self.assertIn("#8B5CF6", all_markdown)  # Fat Violet
        self.assertIn("#10B981", all_markdown)  # Fiber Emerald


if __name__ == "__main__":
    unittest.main()

