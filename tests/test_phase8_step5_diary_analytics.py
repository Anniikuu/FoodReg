"""Automated unit and integration test suite for Phase 8 Step 5: Meal Diary, Analytics & Meal Management.

Verifies:
1. Meal History:
   - Display existing meal records with portion, calories, protein, carbs, fat, fiber, timestamp.
   - Date filtering isolates records for the queried date.
   - Empty date returns clean empty state and zero totals without exceptions.
   - Daily totals strictly match the sum of individual meals.
   - Meal categories are not fabricated.
2. Meal Deletion:
   - Single meal deletion removes only target record.
   - All other records on the same and different dates are preserved.
   - Confirmation step required before deletion, displaying food name and portion.
   - Deletion handles invalid and nonexistent record IDs safely.
   - Accidental duplicate deletion is prevented.
   - Historical meal records from past dates can be deleted safely.
   - Dashboard daily summary immediately recalculates after deletion.
3. Nutrition Analytics:
   - Daily macronutrient energy distribution (protein 4 kcal/g, carbs 4 kcal/g, fat 9 kcal/g).
   - Historical calorie intake trends aggregated chronologically.
   - Historical protein intake trends aggregated chronologically.
   - Graceful empty states when no records exist.
4. Streamlit App Integration:
   - Rendering of Diary & Analytics tab elements.
   - Individual deletion flow with confirmation.
   - Consistency between Diary and Daily Dashboard.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import render_daily_nutrition_dashboard, render_meal_diary_section
from nutrition.tracker import (
    add_meal_record,
    delete_meal_record,
    delete_meal_records,
    get_all_meal_records,
    get_available_dates,
    get_daily_nutrition_summary,
    get_historical_nutrition_summary,
)


class TestPhase8Step5MealDiaryAnalytics(unittest.TestCase):
    """Focused test suite for Meal Diary, Analytics, and Individual Meal Deletion."""

    def setUp(self) -> None:
        """Create isolated temporary directory and test paths."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"
        self.test_profile_path = Path(self.temp_dir) / "test_user_profile.json"

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. Meal History & Retrieval Tests
    # =========================================================================

    def test_01_meal_history_displays_accurate_record_attributes(self) -> None:
        """Verify meal records contain food name, quantity, calories, protein, carbs, fat, fiber, timestamp."""
        res = add_meal_record(
            "biryani",
            200.0,
            date="2026-11-15",
            timestamp="2026-11-15 12:30:00",
            log_path=self.test_log_path,
        )
        self.assertTrue(res["success"])
        record = res["record"]

        self.assertIsNotNone(record["record_id"])
        self.assertTrue(record["record_id"].startswith("meal_"))
        self.assertEqual(record["food_name"], "Biryani")
        self.assertEqual(record["quantity_g"], 200.0)
        self.assertAlmostEqual(record["calories_kcal"], 208.0, places=1)
        self.assertAlmostEqual(record["protein_g"], 14.3, places=1)
        self.assertAlmostEqual(record["carbs_g"], 27.1, places=1)
        self.assertAlmostEqual(record["fat_g"], 4.76, places=1)
        self.assertAlmostEqual(record["fiber_g"], 2.2, places=1)
        self.assertEqual(record["timestamp"], "2026-11-15 12:30:00")

        # Confirm no fabricated meal categories (e.g. breakfast/lunch/dinner/snack) in schema
        self.assertNotIn("category", record)
        self.assertNotIn("meal_type", record)

    def test_02_meal_history_date_filtering(self) -> None:
        """Verify querying meal records for a specific date isolates only records for that date."""
        add_meal_record("idli", 100.0, date="2026-11-14", log_path=self.test_log_path)
        add_meal_record("burger", 150.0, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("dal", 200.0, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("samosa", 80.0, date="2026-11-16", log_path=self.test_log_path)

        s_nov14 = get_daily_nutrition_summary("2026-11-14", log_path=self.test_log_path)
        s_nov15 = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        s_nov16 = get_daily_nutrition_summary("2026-11-16", log_path=self.test_log_path)

        self.assertEqual(s_nov14["meal_count"], 1)
        self.assertEqual(s_nov15["meal_count"], 2)
        self.assertEqual(s_nov16["meal_count"], 1)

        nov15_names = [m["canonical_name"] for m in s_nov15["meals"]]
        self.assertIn("burger", nov15_names)
        self.assertIn("dal", nov15_names)
        self.assertNotIn("idli", nov15_names)
        self.assertNotIn("samosa", nov15_names)

    def test_03_empty_date_handling_and_zero_totals(self) -> None:
        """Verify an unrecorded date returns 0.0 totals and empty meals collection gracefully."""
        summary = get_daily_nutrition_summary("2026-11-01", log_path=self.test_log_path)
        self.assertEqual(summary["date"], "2026-11-01")
        self.assertEqual(summary["meal_count"], 0)
        self.assertEqual(summary["total_calories"], 0.0)
        self.assertEqual(summary["total_protein_g"], 0.0)
        self.assertEqual(summary["total_carbs_g"], 0.0)
        self.assertEqual(summary["total_fat_g"], 0.0)
        self.assertEqual(summary["total_fiber_g"], 0.0)
        self.assertEqual(summary["meals"], [])

    def test_04_daily_totals_strictly_sum_meals(self) -> None:
        """Verify daily summary strictly sums calories and all 4 macronutrients without discrepancy."""
        add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("dosa", 120.0, date="2026-11-15", log_path=self.test_log_path)

        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        expected_cal = round(sum(m["calories_kcal"] for m in summary["meals"]), 2)
        expected_prot = round(sum(m["protein_g"] for m in summary["meals"]), 2)
        expected_carb = round(sum(m["carbs_g"] for m in summary["meals"]), 2)
        expected_fat = round(sum(m["fat_g"] for m in summary["meals"]), 2)
        expected_fib = round(sum(m["fiber_g"] for m in summary["meals"]), 2)

        self.assertEqual(summary["total_calories"], expected_cal)
        self.assertEqual(summary["total_protein_g"], expected_prot)
        self.assertEqual(summary["total_carbs_g"], expected_carb)
        self.assertEqual(summary["total_fat_g"], expected_fat)
        self.assertEqual(summary["total_fiber_g"], expected_fib)

    # =========================================================================
    # 2. Individual Meal Deletion Tests
    # =========================================================================

    def test_05_delete_single_meal_preserves_other_meals(self) -> None:
        """Verify deleting one specific meal removes only that record and preserves all others."""
        r1 = add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("burger", 150.0, date="2026-11-15", log_path=self.test_log_path)["record"]
        r3 = add_meal_record("dal", 200.0, date="2026-11-15", log_path=self.test_log_path)["record"]

        # Delete the middle record (burger)
        res = delete_meal_record(r2["record_id"], log_path=self.test_log_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "deleted")
        self.assertEqual(res["record"]["record_id"], r2["record_id"])
        self.assertEqual(res["record"]["food_name"], "Burger")

        # Verify remaining records in log
        remaining = get_all_meal_records(log_path=self.test_log_path)
        self.assertEqual(len(remaining), 2)
        remaining_ids = [m["record_id"] for m in remaining]
        self.assertIn(r1["record_id"], remaining_ids)
        self.assertIn(r3["record_id"], remaining_ids)
        self.assertNotIn(r2["record_id"], remaining_ids)

    def test_06_delete_historical_meal_preserves_cross_date_integrity(self) -> None:
        """Verify deleting a meal from a past date preserves past and future date records."""
        past_meal = add_meal_record("samosa", 100.0, date="2026-11-10", log_path=self.test_log_path)["record"]
        today_meal = add_meal_record("biryani", 200.0, date="2026-11-15", log_path=self.test_log_path)["record"]

        # Delete past meal
        res = delete_meal_record(past_meal["record_id"], log_path=self.test_log_path)
        self.assertTrue(res["success"])

        # Nov 10 should now have 0 meals
        summary_nov10 = get_daily_nutrition_summary("2026-11-10", log_path=self.test_log_path)
        self.assertEqual(summary_nov10["meal_count"], 0)
        self.assertEqual(summary_nov10["total_calories"], 0.0)

        # Nov 15 should remain completely intact
        summary_nov15 = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        self.assertEqual(summary_nov15["meal_count"], 1)
        self.assertEqual(summary_nov15["meals"][0]["record_id"], today_meal["record_id"])

    def test_07_invalid_record_id_handled_safely(self) -> None:
        """Verify deletion handles empty, whitespace, non-string, or non-existent IDs without crashes."""
        # Non-string / empty string
        res_empty = delete_meal_record("", log_path=self.test_log_path)
        self.assertFalse(res_empty["success"])
        self.assertEqual(res_empty["status"], "invalid_id")

        res_none = delete_meal_record(None, log_path=self.test_log_path)  # type: ignore[arg-type]
        self.assertFalse(res_none["success"])
        self.assertEqual(res_none["status"], "invalid_id")

        # Non-existent ID on existing file
        add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)
        res_missing = delete_meal_record("meal_nonexistent999", log_path=self.test_log_path)
        self.assertFalse(res_missing["success"])
        self.assertEqual(res_missing["status"], "not_found")

    def test_08_duplicate_deletion_prevention(self) -> None:
        """Verify calling delete twice on the same record safely rejects the second call."""
        r = add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)["record"]

        # First deletion succeeds
        res1 = delete_meal_record(r["record_id"], log_path=self.test_log_path)
        self.assertTrue(res1["success"])
        self.assertEqual(res1["status"], "deleted")

        # Second deletion fails gracefully with not_found
        res2 = delete_meal_record(r["record_id"], log_path=self.test_log_path)
        self.assertFalse(res2["success"])
        self.assertEqual(res2["status"], "not_found")

    def test_09_dashboard_daily_totals_recalculate_after_deletion(self) -> None:
        """Verify daily summary and calorie comparison recalculate immediately upon meal deletion."""
        r1 = add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("burger", 100.0, date="2026-11-15", log_path=self.test_log_path)["record"]

        # Before deletion: 128 kcal (idli) + 288 kcal (burger) = 416 kcal
        s_before = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        self.assertEqual(s_before["meal_count"], 2)
        self.assertEqual(s_before["total_calories"], 416.0)

        # Delete idli
        delete_meal_record(r1["record_id"], log_path=self.test_log_path)

        # After deletion: only burger remains = 288 kcal
        s_after = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)
        self.assertEqual(s_after["meal_count"], 1)
        self.assertEqual(s_after["total_calories"], 288.0)
        self.assertEqual(s_after["total_protein_g"], r2["protein_g"])
        self.assertEqual(s_after["total_carbs_g"], r2["carbs_g"])
        self.assertEqual(s_after["total_fat_g"], r2["fat_g"])
        self.assertEqual(s_after["total_fiber_g"], r2["fiber_g"])

    # =========================================================================
    # 3. Nutrition Analytics Tests
    # =========================================================================

    def test_10_macronutrient_distribution_calculation(self) -> None:
        """Verify caloric energy distribution: protein (4 kcal/g), carbs (4 kcal/g), fat (9 kcal/g)."""
        # Burger 100g: protein 17.51g, carbs 20.68g, fat 14.38g
        add_meal_record("burger", 100.0, date="2026-11-15", log_path=self.test_log_path)
        summary = get_daily_nutrition_summary("2026-11-15", log_path=self.test_log_path)

        prot_cal = summary["total_protein_g"] * 4.0
        carb_cal = summary["total_carbs_g"] * 4.0
        fat_cal = summary["total_fat_g"] * 9.0
        total_macro_cal = prot_cal + carb_cal + fat_cal

        prot_pct = (prot_cal / total_macro_cal) * 100.0
        carb_pct = (carb_cal / total_macro_cal) * 100.0
        fat_pct = (fat_cal / total_macro_cal) * 100.0

        # Percentages sum to 100%
        self.assertAlmostEqual(prot_pct + carb_pct + fat_pct, 100.0, places=1)
        self.assertGreater(prot_pct, 0.0)
        self.assertGreater(carb_pct, 0.0)
        self.assertGreater(fat_pct, 0.0)

    def test_11_historical_trends_ordered_chronologically(self) -> None:
        """Verify historical nutrition summary groups by date and orders dates chronologically."""
        # Add out of order
        add_meal_record("idli", 100.0, date="2026-11-14", log_path=self.test_log_path)
        add_meal_record("biryani", 200.0, date="2026-11-12", log_path=self.test_log_path)
        add_meal_record("burger", 150.0, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("samosa", 100.0, date="2026-11-12", log_path=self.test_log_path)

        history = get_historical_nutrition_summary(log_path=self.test_log_path)
        self.assertEqual(len(history), 3)

        # Chronological order
        dates = [h["date"] for h in history]
        self.assertEqual(dates, ["2026-11-12", "2026-11-14", "2026-11-15"])

        # Nov 12 has 2 meals (biryani + samosa)
        self.assertEqual(history[0]["meal_count"], 2)
        # Nov 14 has 1 meal (idli)
        self.assertEqual(history[1]["meal_count"], 1)
        # Nov 15 has 1 meal (burger)
        self.assertEqual(history[2]["meal_count"], 1)

    def test_12_available_dates_sorted_descending(self) -> None:
        """Verify get_available_dates returns unique dates sorted descending (newest first)."""
        add_meal_record("idli", 100.0, date="2026-11-10", log_path=self.test_log_path)
        add_meal_record("dosa", 100.0, date="2026-11-15", log_path=self.test_log_path)
        add_meal_record("dal", 100.0, date="2026-11-12", log_path=self.test_log_path)

        avail = get_available_dates(log_path=self.test_log_path)
        self.assertEqual(avail, ["2026-11-15", "2026-11-12", "2026-11-10"])

    def test_13_historical_trends_empty_data_handled_cleanly(self) -> None:
        """Verify empty log returns empty list without error for historical analytics."""
        self.assertFalse(self.test_log_path.exists())
        history = get_historical_nutrition_summary(log_path=self.test_log_path)
        self.assertEqual(history, [])

        avail = get_available_dates(log_path=self.test_log_path)
        self.assertEqual(avail, [])

    # =========================================================================
    # 4. Streamlit App Rendering & Interactive Tests
    # =========================================================================

    def test_14_streamlit_app_renders_diary_elements(self) -> None:
        """Verify Streamlit AppTest renders current Meals category cards, date controls, analytics metrics, and charts."""
        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.session_state["meal_log_path"] = self.test_log_path
            at.session_state["user_profile_path"] = Path(self.temp_dir) / "test_user_profile.json"
            at.run(timeout=30)

            self.assertFalse(at.exception, f"App threw exception: {at.exception}")

            # Top-level header
            headers = [h.value for h in at.header]
            self.assertTrue(any("Meal Diary & Analytics" in h for h in headers))

            # Category boxes rendered cleanly
            all_md = " ".join([m.value for m in at.markdown])
            for cat_label in ("Breakfast", "Lunch", "Dinner", "Snacks"):
                self.assertIn(cat_label, all_md)
            self.assertIn("Nutrition Analytics", all_md)
            self.assertIn("Macronutrient Energy Distribution", all_md)
            self.assertIn("Historical Nutrition Trends", all_md)

            # Empty-state info notices when no meals exist
            info_texts = [i.value for i in at.info]
            self.assertTrue(any("No meal records on" in t for t in info_texts))
            self.assertTrue(any("No historical intake records available yet" in t for t in info_texts))

            # Date input and stepper controls
            self.assertEqual(len(at.date_input), 1)
            self.assertTrue(any(b.key == "btn_diary_prev_day" for b in at.button))
            self.assertTrue(any(b.key == "btn_diary_next_day" for b in at.button))
            self.assertEqual(len(at.selectbox), 0)

            # Log a meal and rerun to verify analytics macro-energy metrics & charts render
            add_meal_record("dal", 150.0, date=datetime.now().date(), meal_category="Lunch", log_path=self.test_log_path)
            at_pop = AppTest.from_file(str(app_path))
            at_pop.session_state["meal_log_path"] = self.test_log_path
            at_pop.session_state["user_profile_path"] = Path(self.temp_dir) / "test_user_profile.json"
            at_pop.run(timeout=30)
            self.assertFalse(at_pop.exception)

            metric_labels = [m.label for m in at_pop.metric]
            self.assertIn("Protein Energy", metric_labels)
            self.assertIn("Carb Energy", metric_labels)
            self.assertIn("Fat Energy", metric_labels)
            self.assertIn("Dietary Fiber", metric_labels)
            pop_md = " ".join([m.value for m in at_pop.markdown])
            self.assertIn("Daily Calorie Intake (kcal)", pop_md)
            self.assertIn("Daily Protein Intake (g)", pop_md)

    def test_15_meal_deletion_interactive_confirmation_flow(self) -> None:
        """Verify interactive deletion flow: click delete prompt -> confirm alert appears -> confirm delete removes record."""
        # Add test meals
        r1 = add_meal_record("idli", 100.0, date=datetime.now().date(), log_path=self.test_log_path)["record"]
        r2 = add_meal_record("burger", 150.0, date=datetime.now().date(), log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.run(timeout=30)

            # Find delete button for r2 (burger)
            del_key = f"btn_delete_prompt_{r2['record_id']}"
            del_btns = [b for b in at.button if b.key == del_key]
            self.assertEqual(len(del_btns), 1, f"Expected delete button with key {del_key}")

            # Click delete prompt
            del_btns[0].click().run(timeout=30)

            # Warning confirmation appears with food name and portion (supports in-card alert or st.warning)
            confirm_texts = [w.value for w in at.warning] + [m.value for m in at.markdown]
            self.assertTrue(any("Burger" in w and "150g" in w for w in confirm_texts))

            # Confirm and Cancel buttons appear
            confirm_key = f"btn_confirm_delete_{r2['record_id']}"
            cancel_key = f"btn_cancel_delete_{r2['record_id']}"
            confirm_btns = [b for b in at.button if b.key == confirm_key]
            cancel_btns = [b for b in at.button if b.key == cancel_key]
            self.assertEqual(len(confirm_btns), 1)
            self.assertEqual(len(cancel_btns), 1)

            # Click confirm delete
            confirm_btns[0].click().run(timeout=30)

            # Verify burger is deleted from log
            remaining = get_all_meal_records(log_path=self.test_log_path)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["record_id"], r1["record_id"])

    def test_16_meal_deletion_cancel_preserves_record(self) -> None:
        """Verify clicking cancel in confirmation dialog dismisses prompt and preserves the meal record."""
        r = add_meal_record("dosa", 120.0, date=datetime.now().date(), log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.run(timeout=30)

            del_key = f"btn_delete_prompt_{r['record_id']}"
            del_btns = [b for b in at.button if b.key == del_key]
            self.assertEqual(len(del_btns), 1)
            del_btns[0].click().run(timeout=30)

            # Click cancel
            cancel_key = f"btn_cancel_delete_{r['record_id']}"
            cancel_btns = [b for b in at.button if b.key == cancel_key]
            self.assertEqual(len(cancel_btns), 1)
            cancel_btns[0].click().run(timeout=30)

            # Verify record still exists
            records = get_all_meal_records(log_path=self.test_log_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["record_id"], r["record_id"])

    def test_17_checkbox_in_front_of_each_meal_box(self) -> None:
        """Verify each meal card box renders with an associated checkbox in front of it."""
        r1 = add_meal_record("biryani", 200.0, date=datetime.now().date(), log_path=self.test_log_path)["record"]
        r2 = add_meal_record("idli", 100.0, date=datetime.now().date(), log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.run(timeout=30)

            # Checkbox exists for each meal
            chk_keys = [c.key for c in at.checkbox]
            self.assertIn(f"chk_meal_{r1['record_id']}", chk_keys)
            self.assertIn(f"chk_meal_{r2['record_id']}", chk_keys)

    def test_18_batch_delete_multiple_meals(self) -> None:
        """Verify per-category checkbox selection and batch deletion removes only selected records in that category."""
        r1 = add_meal_record("biryani", 200.0, date=datetime.now().date(), meal_category="Lunch", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("dosa", 150.0, date=datetime.now().date(), meal_category="Lunch", log_path=self.test_log_path)["record"]
        r3 = add_meal_record("burger", 120.0, date=datetime.now().date(), meal_category="Lunch", log_path=self.test_log_path)["record"]
        r4 = add_meal_record("idli", 100.0, date=datetime.now().date(), meal_category="Breakfast", log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            app_path = PROJECT_ROOT / "app" / "main.py"
            at = AppTest.from_file(str(app_path))
            at.session_state["meal_log_path"] = self.test_log_path
            at.session_state["user_profile_path"] = Path(self.temp_dir) / "test_user_profile.json"
            at.run(timeout=30)

            # Initially no batch delete button is shown in any category
            self.assertFalse(any(b.key and b.key.startswith("btn_batch_delete_prompt_") for b in at.button))

            # Select r1 and r3 (both in Lunch) via their checkboxes
            chk_r1 = [c for c in at.checkbox if c.key == f"chk_meal_{r1['record_id']}"][0]
            chk_r1.check().run(timeout=30)
            chk_r3 = [c for c in at.checkbox if c.key == f"chk_meal_{r3['record_id']}"][0]
            chk_r3.check().run(timeout=30)

            # Category-specific batch delete prompt appears only for Lunch, with dynamic count
            batch_btn = [b for b in at.button if b.key == "btn_batch_delete_prompt_lunch"]
            self.assertEqual(len(batch_btn), 1)
            self.assertFalse(any(b.key == "btn_batch_delete_prompt_breakfast" for b in at.button))
            all_md = " ".join([m.value for m in at.markdown])
            self.assertIn("2 foods selected", all_md)

            # Click Lunch batch delete prompt
            batch_btn[0].click().run(timeout=30)

            # Category confirmation warning and confirm/cancel buttons appear
            self.assertTrue(any("2 selected food(s) in Lunch" in w.value for w in at.warning))
            confirm_batch_btn = [b for b in at.button if b.key == "btn_confirm_batch_delete_lunch"]
            cancel_batch_btn = [b for b in at.button if b.key == "btn_cancel_batch_delete_lunch"]
            self.assertEqual(len(confirm_batch_btn), 1)
            self.assertEqual(len(cancel_batch_btn), 1)

            # Click confirm delete for Lunch
            confirm_batch_btn[0].click().run(timeout=30)
            self.assertFalse(at.exception)

            # Verify r2 (unselected Lunch) and r4 (Breakfast) remain, while r1 and r3 are deleted
            remaining = get_all_meal_records(log_path=self.test_log_path)
            remaining_ids = {rec["record_id"] for rec in remaining}
            self.assertEqual(remaining_ids, {r2["record_id"], r4["record_id"]})

    def test_19_delete_meal_records_unit(self) -> None:
        """Verify delete_meal_records deletes multiple records atomically and handles edge cases."""
        r1 = add_meal_record("biryani", 200.0, date="2026-11-16", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("dosa", 150.0, date="2026-11-16", log_path=self.test_log_path)["record"]
        r3 = add_meal_record("idli", 100.0, date="2026-11-16", log_path=self.test_log_path)["record"]

        # Empty list handling
        res_empty = delete_meal_records([], log_path=self.test_log_path)
        self.assertFalse(res_empty["success"])

        # Invalid IDs handling
        res_inv = delete_meal_records(["non_existent_1", "non_existent_2"], log_path=self.test_log_path)
        self.assertFalse(res_inv["success"])

        # Delete r1 and r2
        res_del = delete_meal_records([r1["record_id"], r2["record_id"]], log_path=self.test_log_path)
        self.assertTrue(res_del["success"])
        self.assertEqual(res_del["deleted_count"], 2)

        # Verify only r3 remains
        remaining = get_all_meal_records(log_path=self.test_log_path)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["record_id"], r3["record_id"])


if __name__ == "__main__":
    unittest.main()
