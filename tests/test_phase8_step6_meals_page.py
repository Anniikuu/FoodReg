"""Unit and integration test suite for CalC Phase 8 UI Corrections: Meals Page Redesign.

Tests:
1. Overall layout: Centered Date Selector, 3 Equal-Width Boxes (Breakfast, Lunch, Dinner), Snacks below.
2. Verification that unwanted UI is removed:
   - No Daily Nutrition Metric pills (Calories, Protein, etc.)
   - No 6-column summary metrics row (Meals Logged, Total Calories, etc.)
   - No global Select all checkbox
   - No global bulk delete button
3. Centered Date Selector with functional previous-day (◀) and next-day (▶) navigation.
4. Three horizontal meal boxes (Breakfast, Lunch, Dinner) displaying category names, calorie totals, and food cards.
5. Separate Snacks box below three main meal boxes.
6. Empty category state displaying 'No meals logged'.
7. Individual food card layout: Checkbox on left of food name, hover cross button (✕) on top-right.
8. In-place deletion confirmation replacing the cross button immediately without shifting.
9. Independent Category Selection & Deletion:
   - Independent per-category Select all checkbox (chk_select_all_{cat})
   - Dynamic count (e.g. '1 food selected')
   - Red circular bulk delete button (btn_batch_delete_prompt_{cat})
   - Confirmation prompt and deletion affecting only that category
10. Meal grouping independence: uncategorized records do not pollute Breakfast, Lunch, or Dinner.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from config.config import PROJECT_ROOT
from nutrition.tracker import add_meal_record, delete_meal_record, delete_meal_records, get_all_meal_records


class TestPhase8Step6MealsPage(unittest.TestCase):
    """Test suite validating Phase 8 UI Corrections: Meals Page Redesign."""

    def setUp(self) -> None:
        """Create an isolated temporary environment with a dedicated meal log."""
        self.test_dir = tempfile.mkdtemp()
        self.test_log_path = Path(self.test_dir) / "test_meal_log.csv"
        self.app_path = str(PROJECT_ROOT / "app" / "main.py")

    def tearDown(self) -> None:
        """Clean up isolated temporary environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_01_meals_page_unwanted_ui_removed_and_empty_state(self) -> None:
        """Verify Meals page removes unwanted UI (pills, summary metrics, global select all/delete) and renders 3 meal boxes + snacks."""
        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)
            self.assertFalse(at.exception, f"App threw exception: {at.exception}")

            # Date stepper buttons exist
            prev_btns = [b for b in at.button if b.key == "btn_diary_prev_day"]
            next_btns = [b for b in at.button if b.key == "btn_diary_next_day"]
            self.assertEqual(len(prev_btns), 1)
            self.assertEqual(len(next_btns), 1)

            # Exactly 1 date input
            self.assertEqual(len(at.date_input), 1)
            self.assertEqual(at.date_input[0].key, "diary_date_filter_input")

            # 1. Unwanted UI completely removed:
            # Daily Nutrition metric pills do NOT exist
            pills = [p for p in at.pills if p.key == "diary_nutrition_metric_selector"]
            self.assertEqual(len(pills), 0, "Daily Nutrition metric selector pills must be completely removed")

            # 6 metric summary row does NOT exist
            metric_labels = [m.label for m in at.metric]
            self.assertNotIn("Meals Logged", metric_labels)
            self.assertNotIn("Total Calories", metric_labels)
            self.assertNotIn("Total Protein", metric_labels)
            self.assertNotIn("Total Carbs", metric_labels)
            self.assertNotIn("Total Fat", metric_labels)
            self.assertNotIn("Total Fiber", metric_labels)

            # Global Select all checkbox does NOT exist
            chk_all_global = [c for c in at.checkbox if c.key == "chk_select_all_meals"]
            self.assertEqual(len(chk_all_global), 0, "Global Select all checkbox must be completely removed")

            # Global batch delete prompt button does NOT exist
            btn_batch_global = [b for b in at.button if b.key == "btn_batch_delete_prompt"]
            self.assertEqual(len(btn_batch_global), 0, "Global bulk-delete button must be completely removed")

            # Empty state displays "No meals logged"
            markdown_texts = [m.value for m in at.markdown]
            self.assertTrue(any("No meals logged" in text for text in markdown_texts))

    def test_02_date_stepper_arrows_functional(self) -> None:
        """Verify previous-day (◀) and next-day (▶) buttons update active date and prevent future navigation."""
        today = datetime.now().date()
        yesterday = today - timedelta(days=1)
        future_day = today + timedelta(days=5)

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)

            # 1. On today: next-day arrow is disabled
            next_btn = [b for b in at.button if b.key == "btn_diary_next_day"][0]
            self.assertTrue(next_btn.disabled, "Next-day button must be disabled when today is selected")

            # Date input has max_value set to today
            self.assertEqual(at.date_input[0].max, today, "Date input max_value must be today")

            # 2. Click previous day -> moves to yesterday
            prev_btn = [b for b in at.button if b.key == "btn_diary_prev_day"][0]
            prev_btn.click().run(timeout=30)
            self.assertFalse(at.exception)

            date_val = at.date_input[0].value
            if isinstance(date_val, datetime):
                date_val = date_val.date()
            self.assertEqual(date_val, yesterday)

            # On yesterday: next-day arrow is enabled
            next_btn_yesterday = [b for b in at.button if b.key == "btn_diary_next_day"][0]
            self.assertFalse(next_btn_yesterday.disabled, "Next-day button must be enabled when viewing a past date")

            # 3. Click next day -> returns to today
            next_btn_yesterday.click().run(timeout=30)
            self.assertFalse(at.exception)

            date_val2 = at.date_input[0].value
            if isinstance(date_val2, datetime):
                date_val2 = date_val2.date()
            self.assertEqual(date_val2, today)
            next_btn_today = [b for b in at.button if b.key == "btn_diary_next_day"][0]
            self.assertTrue(next_btn_today.disabled, "Next-day button must be disabled again on today")

            # 4. Attempting to set future date is clamped/rejected
            at.session_state["diary_date_filter_input"] = future_day
            at.run(timeout=30)
            active_d = at.session_state["app_active_date"]
            if isinstance(active_d, datetime):
                active_d = active_d.date()
            self.assertLessEqual(active_d, today, "Selected date must never exceed today")

    def test_03_three_meal_boxes_and_snacks_display_allocated_meals(self) -> None:
        """Verify meals logged in Breakfast, Lunch, Dinner, and Snacks render in their respective boxes with calorie totals."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        r_bk = add_meal_record("idli", 100.0, date=today_str, meal_category="breakfast", log_path=self.test_log_path)["record"]
        r_lu = add_meal_record("dal", 150.0, date=today_str, meal_category="lunch", log_path=self.test_log_path)["record"]
        r_di = add_meal_record("chapati", 120.0, date=today_str, meal_category="dinner", log_path=self.test_log_path)["record"]
        r_sn = add_meal_record("samosa", 80.0, date=today_str, meal_category="snacks", log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)
            self.assertFalse(at.exception)

            # Checkboxes for all 4 meals exist with their keys
            chk_keys = [c.key for c in at.checkbox]
            self.assertIn(f"chk_meal_{r_bk['record_id']}", chk_keys)
            self.assertIn(f"chk_meal_{r_lu['record_id']}", chk_keys)
            self.assertIn(f"chk_meal_{r_di['record_id']}", chk_keys)
            self.assertIn(f"chk_meal_{r_sn['record_id']}", chk_keys)

            # Category Select all checkboxes exist
            self.assertIn("chk_select_all_breakfast", chk_keys)
            self.assertIn("chk_select_all_lunch", chk_keys)
            self.assertIn("chk_select_all_dinner", chk_keys)
            self.assertIn("chk_select_all_snacks", chk_keys)

            # Delete prompt buttons exist for all 4 meals with "✕"
            del_keys = [b.key for b in at.button]
            self.assertIn(f"btn_delete_prompt_{r_bk['record_id']}", del_keys)
            self.assertIn(f"btn_delete_prompt_{r_lu['record_id']}", del_keys)
            self.assertIn(f"btn_delete_prompt_{r_di['record_id']}", del_keys)
            self.assertIn(f"btn_delete_prompt_{r_sn['record_id']}", del_keys)

            del_labels = [b.label for b in at.button if b.key.startswith("btn_delete_prompt_")]
            self.assertTrue(all(lbl == "✕" for lbl in del_labels))

            # Calorie totals render in markdown
            md_texts = [m.value for m in at.markdown]
            # Idli (100g) = 128 kcal
            self.assertTrue(any("128.0 kcal" in t for t in md_texts))

    def test_04_hover_cross_delete_flow_in_category_box(self) -> None:
        """Verify clicking the cross icon (✕) displays in-place confirmation without shifting."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        r = add_meal_record("burger", 150.0, date=today_str, meal_category="lunch", log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)

            del_btn = [b for b in at.button if b.key == f"btn_delete_prompt_{r['record_id']}"][0]
            del_btn.click().run(timeout=30)
            self.assertFalse(at.exception)

            # In-place confirmation warning
            warning_texts = [w.value for w in at.warning]
            self.assertTrue(any("Burger" in w and "150g" in w for w in warning_texts))

            # Confirm and Cancel buttons appear
            confirm_btn = [b for b in at.button if b.key == f"btn_confirm_delete_{r['record_id']}"]
            cancel_btn = [b for b in at.button if b.key == f"btn_cancel_delete_{r['record_id']}"]
            self.assertEqual(len(confirm_btn), 1)
            self.assertEqual(len(cancel_btn), 1)

            # Click cancel restores normal card
            cancel_btn[0].click().run(timeout=30)
            self.assertFalse(at.exception)
            confirm_btn_after_cancel = [b for b in at.button if b.key == f"btn_confirm_delete_{r['record_id']}"]
            self.assertEqual(len(confirm_btn_after_cancel), 0)

            # Click delete prompt again and confirm delete
            del_btn2 = [b for b in at.button if b.key == f"btn_delete_prompt_{r['record_id']}"][0]
            del_btn2.click().run(timeout=30)
            confirm_btn2 = [b for b in at.button if b.key == f"btn_confirm_delete_{r['record_id']}"][0]
            confirm_btn2.click().run(timeout=30)
            self.assertFalse(at.exception)

            # Meal is deleted
            remaining = get_all_meal_records(log_path=self.test_log_path)
            self.assertEqual(len(remaining), 0)

    def test_05_independent_category_selection_and_batch_delete(self) -> None:
        """Verify per-category Select All operates independently without selecting other categories."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        r_bk = add_meal_record("idli", 100.0, date=today_str, meal_category="breakfast", log_path=self.test_log_path)["record"]
        r_lu = add_meal_record("dal", 150.0, date=today_str, meal_category="lunch", log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)

            # Select all in Breakfast ONLY
            chk_bk_all = [c for c in at.checkbox if c.key == "chk_select_all_breakfast"][0]
            chk_bk_all.check().run(timeout=30)
            self.assertFalse(at.exception)

            # Breakfast item is checked
            self.assertTrue(at.session_state.get(f"chk_meal_{r_bk['record_id']}"))
            # Lunch item is NOT checked
            self.assertFalse(at.session_state.get(f"chk_meal_{r_lu['record_id']}"))

            # Red circular batch delete button appears for Breakfast
            bk_del_btn = [b for b in at.button if b.key == "btn_batch_delete_prompt_breakfast"]
            self.assertEqual(len(bk_del_btn), 1)

            # Lunch does NOT show batch delete button
            lu_del_btn = [b for b in at.button if b.key == "btn_batch_delete_prompt_lunch"]
            self.assertEqual(len(lu_del_btn), 0)

            # Dynamic count appears for Breakfast
            md_texts = [m.value for m in at.markdown]
            self.assertTrue(any("1 food selected" in t for t in md_texts))

            # Click batch delete prompt for Breakfast
            bk_del_btn[0].click().run(timeout=30)
            self.assertFalse(at.exception)

            # Confirm batch delete
            confirm_btn = [b for b in at.button if b.key == "btn_confirm_batch_delete_breakfast"][0]
            confirm_btn.click().run(timeout=30)
            self.assertFalse(at.exception)

            # Only Breakfast meal is deleted; Lunch meal remains intact
            remaining = get_all_meal_records(log_path=self.test_log_path)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["record_id"], r_lu["record_id"])

    def test_06_meal_grouping_independence(self) -> None:
        """Verify historical uncategorized records do not pollute Breakfast, Lunch, or Dinner categories."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        # Add an uncategorized meal using a known food
        r_uncat = add_meal_record("samosa", 80.0, date=today_str, meal_category="uncategorized", log_path=self.test_log_path)["record"]

        with patch("config.config.MEAL_LOG_PATH", self.test_log_path), patch("nutrition.tracker.MEAL_LOG_PATH", self.test_log_path):
            at = AppTest.from_file(self.app_path)
            at.run(timeout=30)
            self.assertFalse(at.exception)

            # Breakfast, Lunch, Dinner still show "0 foods"
            md_texts = [m.value for m in at.markdown]
            self.assertTrue(any("0 foods" in t for t in md_texts))

            # Uncategorized section renders
            self.assertTrue(any("Other / Uncategorized Meals" in t for t in md_texts))
            chk_uncat = [c for c in at.checkbox if c.key == f"chk_meal_{r_uncat['record_id']}"]
            self.assertEqual(len(chk_uncat), 1)


if __name__ == "__main__":
    unittest.main()
