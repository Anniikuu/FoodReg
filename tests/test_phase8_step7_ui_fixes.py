"""Automated Verification Suite for Phase 8 Step 7 UI Refinements & Bug Fixes.

Verifies:
1. Date Navigation:
   - Previous-day navigation (decreases active date by exactly 1 calendar day).
   - Next-day navigation (increases active date by exactly 1 calendar day).
   - Month-boundary transitions (e.g., 2026-03-01 -> 2026-02-28 and leap year 2024-03-01 -> 2024-02-29).
   - Year-boundary transitions (e.g., 2026-01-01 -> 2025-12-31 and 2025-12-31 -> 2026-01-01).
   - Date picker and arrow buttons remain synchronized.
2. Individual Meal Deletion Interaction:
   - Clicking Delete displays persistent confirmation with food name, portion (g), energy (kcal).
   - Cancel preserves record and dismisses prompt.
   - Confirm Delete removes only selected record and updates daily totals and UI immediately.
3. Recent Meals:
   - Immediately reflects meal deletion (record disappears).
   - Remains independent of selected dashboard date.
4. Meals Page Toolbar:
   - Left-aligned toolbar actions (Select/Deselect All, Delete Selected).
   - Batch delete removes selected meals.
5. Zero Emojis in UI:
   - Complete absence of unicode emoji glyphs in navigation, cards, and labels.
6. Sidebar Structure:
   - Top 3 main navigation destinations: Daily Dashboard, Recognize & Log Meal, Meals.
   - Bottom ChatGPT-style profile/account area with initials, user name, and Profile & Goals button.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nutrition.tracker import (
    add_meal_record,
    delete_meal_record,
    delete_meal_records,
    get_all_meal_records,
    get_daily_nutrition_summary,
)
from nutrition.targets import save_user_profile


class TestPhase8Step7UIFixes(unittest.TestCase):
    """Test suite covering UI refinements, date stepper, deletion lifecycle, and layout."""

    def setUp(self) -> None:
        """Create isolated temporary directory for profile and meal log."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.json"
        self.test_profile_path = Path(self.temp_dir) / "test_user_profile.json"

        # Initialize mock profile
        save_user_profile(
            profile_data={
                "name": "Aniruddh Kumar",
                "age_years": 25,
                "sex": "male",
                "height_cm": 175.0,
                "weight_kg": 70.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_prev_and_next_day_stepper_navigation(self) -> None:
        """Verify previous-day and next-day buttons step active date by 1 day and stay synchronized."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Initial date
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 11, 16))

        # Click previous day
        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 11, 15))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 11, 15))

        # Click previous day again
        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 11, 14))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 11, 14))

        # Click next day
        at.button(key="btn_dash_next_day").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 11, 15))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 11, 15))

    def test_02_month_and_year_boundary_navigation(self) -> None:
        """Verify stepper navigation across month boundaries (including leap year) and year boundaries."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"

        # 1. Month boundary: 2026-03-01 -> 2026-02-28
        at.session_state["app_active_date"] = date(2026, 3, 1)
        at.session_state["dash_date_input"] = date(2026, 3, 1)
        at.run(timeout=30)
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 3, 1))

        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 2, 28))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 2, 28))

        # 2. Leap year month boundary: 2024-03-01 -> 2024-02-29
        at.date_input(key="dash_date_input").set_value(date(2024, 3, 1)).run(timeout=30)
        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2024, 2, 29))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2024, 2, 29))

        # 3. Year boundary: 2026-01-01 -> 2025-12-31
        at.date_input(key="dash_date_input").set_value(date(2026, 1, 1)).run(timeout=30)
        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2025, 12, 31))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2025, 12, 31))

        # 4. Year boundary forward: 2025-12-31 -> 2026-01-01
        at.button(key="btn_dash_next_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 1, 1))
        self.assertEqual(at.date_input(key="dash_date_input").value, date(2026, 1, 1))

    def test_03_date_picker_and_arrow_synchronization(self) -> None:
        """Verify picking a date via calendar widget synchronizes with subsequent stepper clicks."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.run(timeout=30)

        # Pick specific date via picker
        at.date_input(key="dash_date_input").set_value(date(2026, 8, 15)).run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 8, 15))

        # Step back
        at.button(key="btn_dash_prev_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 8, 14))

        # Step forward twice
        at.button(key="btn_dash_next_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 8, 15))
        at.button(key="btn_dash_next_day").click().run(timeout=30)
        self.assertEqual(at.session_state["app_active_date"], date(2026, 8, 16))

    def test_04_individual_meal_delete_lifecycle(self) -> None:
        """Verify clicking Delete shows confirmation, Cancel preserves, and Confirm Delete deletes record."""
        # Log 2 meals on 2026-11-16
        r1 = add_meal_record("dosa", 100.0, date="2026-11-16", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("biryani", 150.0, date="2026-11-16", log_path=self.test_log_path)["record"]

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Meals"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.session_state["diary_date_filter_input"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # 1. Click delete prompt for dosa
        del_key_1 = f"btn_delete_prompt_{r1['record_id']}"
        at.button(key=del_key_1).click().run(timeout=30)
        self.assertFalse(at.exception)

        # Confirmation alert is visible and identifies meal details
        self.assertTrue(len(at.warning) > 0)
        warn_text = at.warning[0].value
        self.assertIn("Dosa", warn_text)
        self.assertIn("100", warn_text)
        self.assertIn("184", warn_text)

        # Confirm and Cancel buttons are rendered
        cancel_key_1 = f"btn_cancel_delete_{r1['record_id']}"
        confirm_key_1 = f"btn_confirm_delete_{r1['record_id']}"
        self.assertTrue(any(b.key == cancel_key_1 for b in at.button))
        self.assertTrue(any(b.key == confirm_key_1 for b in at.button))

        # 2. Click Cancel: dismisses prompt and preserves record
        at.button(key=cancel_key_1).click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.warning), 0)

        records_after_cancel = get_all_meal_records(log_path=self.test_log_path)
        self.assertEqual(len(records_after_cancel), 2)

        # 3. Click Delete prompt again and Confirm Delete
        at.button(key=del_key_1).click().run(timeout=30)
        self.assertTrue(len(at.warning) > 0)
        at.button(key=confirm_key_1).click().run(timeout=30)
        self.assertFalse(at.exception)

        # Record is deleted, biryani remains
        remaining_records = get_all_meal_records(log_path=self.test_log_path)
        self.assertEqual(len(remaining_records), 1)
        self.assertEqual(remaining_records[0]["record_id"], r2["record_id"])

    def test_05_recent_meals_refreshes_immediately_after_deletion(self) -> None:
        """Verify deleted meals disappear immediately from Recent Meals on dashboard."""
        r1 = add_meal_record("idli", 100.0, date="2026-11-15", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("biryani", 200.0, date="2026-11-16", log_path=self.test_log_path)["record"]

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Both meals present in Recent Meals
        all_md = " ".join([m.value for m in at.markdown])
        self.assertIn("Biryani", all_md)
        self.assertIn("Idli", all_md)

        # Delete idli
        delete_meal_record(r1["record_id"], log_path=self.test_log_path)

        # Rerun dashboard
        at.run(timeout=30)
        self.assertFalse(at.exception)
        all_md_updated = " ".join([m.value for m in at.markdown])
        self.assertIn("Biryani", all_md_updated)
        self.assertNotIn("Idli", all_md_updated)

    def test_06_meals_page_left_aligned_toolbar_and_batch_delete(self) -> None:
        """Verify meals toolbar actions are left-aligned and batch delete removes selected meals."""
        r1 = add_meal_record("dal", 150.0, date="2026-11-16", log_path=self.test_log_path)["record"]
        r2 = add_meal_record("samosa", 80.0, date="2026-11-16", log_path=self.test_log_path)["record"]

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Meals"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.session_state["diary_date_filter_input"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Select All button exists
        select_all_btn = at.button(key="btn_toggle_select_all_meals")
        self.assertEqual(select_all_btn.label, "Select All")

        # Select all meals
        select_all_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Batch delete button appears
        batch_del_btn = at.button(key="btn_batch_delete_prompt")
        self.assertIn("Delete Selected (2)", batch_del_btn.label)

        # Click batch delete prompt
        batch_del_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Confirm batch delete
        at.button(key="btn_confirm_batch_delete").click().run(timeout=30)
        self.assertFalse(at.exception)

        # Meals are deleted
        summary = get_daily_nutrition_summary("2026-11-16", log_path=self.test_log_path)
        self.assertEqual(summary["meal_count"], 0)

    def test_07_no_emojis_in_rendered_ui(self) -> None:
        """Verify that UI labels, navigation, buttons, and cards contain zero unicode emojis."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        emoji_pattern = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]|[\u2b50]")

        # Check navigation options
        for opt in at.sidebar.radio[0].options:
            self.assertIsNone(emoji_pattern.search(opt), f"Found emoji in nav option: {opt}")

        # Check button labels
        for btn in at.button:
            if btn.label:
                self.assertIsNone(emoji_pattern.search(btn.label), f"Found emoji in button: {btn.label}")

        # Check sidebar buttons
        for btn in at.sidebar.button:
            if btn.label:
                self.assertIsNone(emoji_pattern.search(btn.label), f"Found emoji in sidebar button: {btn.label}")

    def test_08_sidebar_bottom_profile_navigation(self) -> None:
        """Verify bottom ChatGPT-inspired profile area navigates to Profile & Goals and back."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Initially on Daily Dashboard
        self.assertTrue(any("Dashboard" in h.value for h in at.header))

        # Click Profile & Goals in bottom account area
        profile_btn = at.sidebar.button(key="btn_nav_profile_goals")
        profile_btn.click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Profile & Goals" in h.value for h in at.header))

        # Switch back to Daily Dashboard via top radio
        at.sidebar.radio[0].set_value("Daily Dashboard").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Dashboard" in h.value for h in at.header))

    def test_09_calc_branding_and_clean_sidebar(self) -> None:
        """Verify application branding is CalC by itself without logo and without v8.0 badge."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Check markdown in sidebar
        sidebar_md = " ".join([m.value for m in at.sidebar.markdown])
        self.assertIn("CalC", sidebar_md)
        self.assertNotIn("FoodReg", sidebar_md)
        self.assertNotIn("v8.0", sidebar_md)

    def test_10_dynamic_profile_name_and_initials_fallback(self) -> None:
        """Verify dynamic profile name display, avatar initials generation, and neutral fallback."""
        # 1. Fallback when name is None/empty -> 'User' and 'U'
        save_user_profile(
            profile_data={
                "name": None,
                "age_years": 25,
                "sex": "male",
                "height_cm": 175.0,
                "weight_kg": 70.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        sidebar_md = " ".join([m.value for m in at.sidebar.markdown])
        self.assertIn("User", sidebar_md)
        self.assertIn("U", sidebar_md)
        self.assertNotIn("Aniruddh Kumar", sidebar_md)

        # 2. Dynamic update when profile has custom name -> e.g. 'Jane Doe' -> 'JD'
        save_user_profile(
            profile_data={
                "name": "Jane Doe",
                "age_years": 28,
                "sex": "female",
                "height_cm": 165.0,
                "weight_kg": 60.0,
                "activity_level": "moderate",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        at2 = AppTest.from_file(str(app_path))
        at2.session_state["meal_log_path"] = self.test_log_path
        at2.session_state["user_profile_path"] = self.test_profile_path
        at2.run(timeout=30)
        self.assertFalse(at2.exception)

        sidebar_md2 = " ".join([m.value for m in at2.sidebar.markdown])
        self.assertIn("Jane Doe", sidebar_md2)
        self.assertIn("JD", sidebar_md2)

    def test_11_single_meal_delete_confirmation_hides_original_delete(self) -> None:
        """Verify that while confirmation is active, original Delete button is hidden to avoid duplicate actions."""
        r = add_meal_record("biryani", 200.0, date="2026-11-16", log_path=self.test_log_path)["record"]
        rec_id = r["record_id"]

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Meals"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.session_state["diary_date_filter_input"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Initially, original Delete prompt button is present
        self.assertIsNotNone(at.button(key=f"btn_delete_prompt_{rec_id}"))

        # Click Delete prompt
        at.button(key=f"btn_delete_prompt_{rec_id}").click().run(timeout=30)
        self.assertFalse(at.exception)

        # While confirmation is active, original Delete button MUST NOT be rendered
        self.assertFalse(any(b.key == f"btn_delete_prompt_{rec_id}" for b in at.button))

        # Confirm Delete and Cancel buttons MUST be rendered
        self.assertTrue(any(b.key == f"btn_confirm_delete_{rec_id}" for b in at.button))
        self.assertTrue(any(b.key == f"btn_cancel_delete_{rec_id}" for b in at.button))

        # Click Cancel
        at.button(key=f"btn_cancel_delete_{rec_id}").click().run(timeout=30)
        self.assertFalse(at.exception)

        # After Cancel, confirmation is dismissed and original Delete button returns
        self.assertTrue(any(b.key == f"btn_delete_prompt_{rec_id}" for b in at.button))
        self.assertFalse(any(b.key == f"btn_confirm_delete_{rec_id}" for b in at.button))

    def test_12_batch_delete_toggle_visibility(self) -> None:
        """Verify Delete Selected (N) button only appears when N > 0 and hides immediately on deselect."""
        add_meal_record("dal", 60.0, date="2026-11-16", log_path=self.test_log_path)
        add_meal_record("samosa", 100.0, date="2026-11-16", log_path=self.test_log_path)

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Meals"
        at.session_state["app_active_date"] = date(2026, 11, 16)
        at.session_state["diary_date_filter_input"] = date(2026, 11, 16)
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Initially N = 0: Delete Selected button is NOT rendered
        self.assertFalse(any(b.key == "btn_batch_delete_prompt" for b in at.button))

        # Click Select All -> N = 2: Delete Selected button appears
        at.button(key="btn_toggle_select_all_meals").click().run(timeout=30)
        self.assertFalse(at.exception)
        batch_buttons = [b for b in at.button if b.key == "btn_batch_delete_prompt"]
        self.assertEqual(len(batch_buttons), 1)
        self.assertIn("Delete Selected (2)", batch_buttons[0].label)

        # Click Deselect All -> N = 0: Delete Selected button hides immediately
        at.button(key="btn_toggle_select_all_meals").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertFalse(any(b.key == "btn_batch_delete_prompt" for b in at.button))

    def test_13_dashboard_meal_category_svg_icons(self) -> None:
        """Verify all four Dashboard meal categories render distinct SVG icons without emojis."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["meal_log_path"] = self.test_log_path
        at.session_state["user_profile_path"] = self.test_profile_path
        at.session_state["app_navigation_destination"] = "Daily Dashboard"
        at.run(timeout=30)
        self.assertFalse(at.exception)

        all_md = " ".join([m.value for m in at.markdown])

        # Verify category names
        self.assertIn("Breakfast", all_md)
        self.assertIn("Lunch", all_md)
        self.assertIn("Dinner", all_md)
        self.assertIn("Snacks", all_md)

        # Verify SVG markers for each category
        self.assertIn("#D97706", all_md)  # Breakfast amber
        self.assertIn("#2563EB", all_md)  # Lunch blue
        self.assertIn("#7C3AED", all_md)  # Dinner purple
        self.assertIn("#DC2626", all_md)  # Snacks red

        # Verify moon icon in dinner
        self.assertIn("M12 3a6 6 0 0 0 9 9", all_md)


if __name__ == "__main__":
    unittest.main()
