"""Automated unit and integration test suite for Phase 8 Step 6 Enhancement:
Profile View and Edit Mode.

Verifies:
1. First-time setup when no profile exists (shows setup form, no cancel button).
2. Successful first-time save switches to profile view.
3. Saved profile view hides editable fields.
4. Edit Profile opens the form with saved values.
5. Successful edit returns to profile view.
6. Updated values persist correctly to disk.
7. Cancel returns to saved profile without modifying data.
8. Invalid save remains in edit mode with user values preserved.
9. Existing profiles without a name still load correctly (backward compatibility).
10. Dashboard targets refresh after profile edits.
11. Deterministic BMR/TDEE calculation consistency and biological sex explanation.
"""

from __future__ import annotations

import json
import math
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

from nutrition.targets import (
    ACTIVITY_MULTIPLIERS,
    GOAL_ADJUSTMENTS,
    SUPPORTED_SEXES,
    calculate_bmr,
    calculate_user_targets,
    compute_calorie_comparison,
    load_user_profile,
    save_user_profile,
    validate_profile_inputs,
)


class TestPhase8Step6ProfileGoals(unittest.TestCase):
    """Test suite for Profile & Goals section (Phase 8 Step 6 Enhancement)."""

    def setUp(self) -> None:
        """Create isolated temporary directory for profile and meal log."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_profile_path = Path(self.temp_dir) / "test_user_profile.json"
        self.test_log_path = Path(self.temp_dir) / "test_meal_log.csv"

    def tearDown(self) -> None:
        """Clean up temporary test directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. First-time setup when no profile exists
    # -------------------------------------------------------------------------
    def test_01_first_time_setup_when_no_profile_exists(self) -> None:
        """Verify first-time setup displays editable form without a cancel button."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Set isolated temporary profile path in session state (file does not exist)
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Shows setup form
        all_text = " ".join([m.value for m in at.markdown])
        self.assertIn("First-Time Profile Setup", all_text)

        # Input fields exist
        text_labels = [ti.label for ti in at.text_input]
        self.assertTrue(any("Name" in l for l in text_labels))
        self.assertTrue(any("Age" in l for l in text_labels))
        self.assertTrue(any("Height" in l for l in text_labels))
        self.assertTrue(any("Weight" in l for l in text_labels))

        # Radio selectors exist
        radio_labels = [r.label for r in at.radio]
        self.assertTrue(any("Biological Sex" in l for l in radio_labels))
        self.assertTrue(any("Activity Level" in l for l in radio_labels))
        self.assertTrue(any("Weight Goal" in l for l in radio_labels))

        # Save button exists, but Cancel button must be absent on first-time setup
        save_btns = [b for b in at.button if b.key == "btn_save_profile"]
        self.assertEqual(len(save_btns), 1)
        cancel_btns = [b for b in at.button if b.key == "btn_cancel_edit_profile"]
        self.assertEqual(len(cancel_btns), 0)

    # -------------------------------------------------------------------------
    # 2. Successful first-time save switches to profile view
    # -------------------------------------------------------------------------
    def test_02_first_time_save_switches_to_profile_view(self) -> None:
        """Verify successful first-time save automatically transitions to profile view mode."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # Fill inputs
        name_input = [ti for ti in at.text_input if "Name" in ti.label][0]
        age_input = [ti for ti in at.text_input if "Age" in ti.label][0]
        height_input = [ti for ti in at.text_input if "Height" in ti.label][0]
        weight_input = [ti for ti in at.text_input if "Weight" in ti.label][0]

        name_input.set_value("Aarav")
        age_input.set_value("27")
        height_input.set_value("172.0")
        weight_input.set_value("68.0")

        # Save profile
        save_btn = [b for b in at.button if b.key == "btn_save_profile"][0]
        save_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # File was created
        self.assertTrue(self.test_profile_path.exists())
        saved = load_user_profile(profile_path=self.test_profile_path)
        self.assertEqual(saved["profile"]["name"], "Aarav")
        self.assertEqual(saved["profile"]["age_years"], 27)

        # Automatically switched to Saved Profile View Mode:
        # Success notification shown
        self.assertTrue(any("saved successfully" in s.value.lower() for s in at.success))
        # Edit Profile button is now present
        edit_btns = [b for b in at.button if b.key == "btn_edit_profile"]
        self.assertEqual(len(edit_btns), 1)

    # -------------------------------------------------------------------------
    # 3. Saved profile view hides editable fields
    # -------------------------------------------------------------------------
    def test_03_saved_profile_view_hides_editable_fields(self) -> None:
        """Verify saved profile view mode hides all editable inputs and shows summary cards."""
        # Create profile on disk first
        save_user_profile(
            {
                "name": "Kavita",
                "age_years": 32,
                "sex": "female",
                "height_cm": 160.0,
                "weight_kg": 55.0,
                "activity_level": "moderate",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # In View Mode: editable inputs must be hidden
        self.assertEqual(len(at.text_input), 0)
        profile_radios = [r for r in at.radio if r.label in ["Biological Sex", "Activity Level", "Weight Goal"]]
        self.assertEqual(len(profile_radios), 0)

        # Summary information displayed
        all_text = " ".join([m.value for m in at.markdown])
        self.assertIn("Kavita", all_text)
        self.assertIn("32 years", all_text)
        self.assertIn("Female", all_text)
        self.assertIn("160.0 cm", all_text)
        self.assertIn("55.0 kg", all_text)
        self.assertIn("Maintain Weight", all_text)

        # Target metrics displayed
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Calculated BMR", metric_labels)
        self.assertIn("Estimated TDEE", metric_labels)
        self.assertIn("Daily Calorie Target", metric_labels)

        # Edit Profile button is available
        edit_btns = [b for b in at.button if b.key == "btn_edit_profile"]
        self.assertEqual(len(edit_btns), 1)

    # -------------------------------------------------------------------------
    # 4. Edit Profile opens the form with saved values
    # -------------------------------------------------------------------------
    def test_04_edit_profile_opens_form_with_saved_values(self) -> None:
        """Verify clicking Edit Profile opens the form pre-filled with saved attributes."""
        save_user_profile(
            {
                "name": "Priya",
                "age_years": 31,
                "sex": "female",
                "height_cm": 162.0,
                "weight_kg": 58.0,
                "activity_level": "light",
                "goal": "lose_weight",
            },
            profile_path=self.test_profile_path,
        )

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # Click Edit Profile
        edit_btn = [b for b in at.button if b.key == "btn_edit_profile"][0]
        edit_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Form is open
        self.assertTrue(len(at.text_input) >= 4)
        name_ti = [ti for ti in at.text_input if "Name" in ti.label][0]
        age_ti = [ti for ti in at.text_input if "Age" in ti.label][0]
        height_ti = [ti for ti in at.text_input if "Height" in ti.label][0]
        weight_ti = [ti for ti in at.text_input if "Weight" in ti.label][0]

        self.assertEqual(name_ti.value, "Priya")
        self.assertEqual(age_ti.value, "31")
        self.assertEqual(height_ti.value, "162.0")
        self.assertEqual(weight_ti.value, "58.0")

        # Both Save and Cancel buttons exist
        save_btns = [b for b in at.button if b.key == "btn_save_profile"]
        self.assertEqual(len(save_btns), 1)
        cancel_btns = [b for b in at.button if b.key == "btn_cancel_edit_profile"]
        self.assertEqual(len(cancel_btns), 1)

    # -------------------------------------------------------------------------
    # 5. Successful edit returns to profile view
    # -------------------------------------------------------------------------
    def test_05_successful_edit_returns_to_profile_view(self) -> None:
        """Verify saving edits updates the view and returns to view mode with new data."""
        save_user_profile(
            {
                "name": "Dev",
                "age_years": 26,
                "sex": "male",
                "height_cm": 178.0,
                "weight_kg": 76.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # Click Edit Profile
        edit_btn = [b for b in at.button if b.key == "btn_edit_profile"][0]
        edit_btn.click().run(timeout=30)

        # Change weight to 72.0 and name to "Dev Sharma"
        name_ti = [ti for ti in at.text_input if "Name" in ti.label][0]
        weight_ti = [ti for ti in at.text_input if "Weight" in ti.label][0]
        name_ti.set_value("Dev Sharma")
        weight_ti.set_value("72.0")

        # Click Save Changes
        save_btn = [b for b in at.button if b.key == "btn_save_profile"][0]
        save_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Returned to View Mode
        self.assertEqual(len(at.text_input), 0)
        edit_btns = [b for b in at.button if b.key == "btn_edit_profile"]
        self.assertEqual(len(edit_btns), 1)

        # Displays updated name and weight in markdown
        all_text = " ".join([m.value for m in at.markdown])
        self.assertIn("Dev Sharma", all_text)
        self.assertIn("72.0 kg", all_text)

    # -------------------------------------------------------------------------
    # 6. Updated values persist correctly
    # -------------------------------------------------------------------------
    def test_06_updated_values_persist_to_disk(self) -> None:
        """Verify saved edits are persisted into JSON file on disk."""
        save_user_profile(
            {
                "name": "Ravi",
                "age_years": 35,
                "sex": "male",
                "height_cm": 170.0,
                "weight_kg": 80.0,
                "activity_level": "sedentary",
                "goal": "lose_weight",
            },
            profile_path=self.test_profile_path,
        )

        # Update profile
        save_user_profile(
            {
                "name": "Ravi Kumar",
                "age_years": 35,
                "sex": "male",
                "height_cm": 170.0,
                "weight_kg": 75.0,
                "activity_level": "moderate",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        loaded = load_user_profile(profile_path=self.test_profile_path)
        self.assertEqual(loaded["profile"]["name"], "Ravi Kumar")
        self.assertEqual(loaded["profile"]["weight_kg"], 75.0)
        self.assertEqual(loaded["profile"]["activity_level"], "moderate")
        self.assertEqual(loaded["profile"]["goal"], "maintain_weight")

        # BMR = (10*75) + (6.25*170) - (5*35) + 5 = 750 + 1062.5 - 175 + 5 = 1642.5
        # TDEE = 1642.5 * 1.55 = 2545.875 -> 2545.88
        self.assertEqual(loaded["targets"]["bmr_kcal"], 1642.5)
        self.assertEqual(loaded["targets"]["tdee_kcal"], 2545.88)
        self.assertEqual(loaded["targets"]["daily_calorie_target_kcal"], 2545.88)

    # -------------------------------------------------------------------------
    # 7. Cancel returns to saved profile without modifying data
    # -------------------------------------------------------------------------
    def test_07_cancel_returns_without_modifying_data(self) -> None:
        """Verify clicking Cancel discards edits and preserves the saved profile."""
        save_user_profile(
            {
                "name": "Anita",
                "age_years": 28,
                "sex": "female",
                "height_cm": 165.0,
                "weight_kg": 60.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # Open edit mode
        edit_btn = [b for b in at.button if b.key == "btn_edit_profile"][0]
        edit_btn.click().run(timeout=30)

        # Change weight in form
        weight_ti = [ti for ti in at.text_input if "Weight" in ti.label][0]
        weight_ti.set_value("99.0")

        # Click Cancel
        cancel_btn = [b for b in at.button if b.key == "btn_cancel_edit_profile"][0]
        cancel_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Returned to View Mode
        self.assertEqual(len(at.text_input), 0)
        edit_btns = [b for b in at.button if b.key == "btn_edit_profile"]
        self.assertEqual(len(edit_btns), 1)

        # File on disk remains completely unchanged
        loaded = load_user_profile(profile_path=self.test_profile_path)
        self.assertEqual(loaded["profile"]["weight_kg"], 60.0)

        # Displayed weight is still original 60.0 kg
        all_text = " ".join([m.value for m in at.markdown])
        self.assertIn("60.0 kg", all_text)
        self.assertNotIn("99.0 kg", all_text)

    # -------------------------------------------------------------------------
    # 8. Invalid save remains in edit mode
    # -------------------------------------------------------------------------
    def test_08_invalid_save_remains_in_edit_mode(self) -> None:
        """Verify invalid inputs surface errors, preserve edits, and stay in edit mode."""
        save_user_profile(
            {
                "name": "Siddharth",
                "age_years": 30,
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
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        # Click edit
        edit_btn = [b for b in at.button if b.key == "btn_edit_profile"][0]
        edit_btn.click().run(timeout=30)

        # Enter invalid inputs
        age_ti = [ti for ti in at.text_input if "Age" in ti.label][0]
        height_ti = [ti for ti in at.text_input if "Height" in ti.label][0]
        age_ti.set_value("-5")
        height_ti.set_value("invalid_height")

        # Click Save
        save_btn = [b for b in at.button if b.key == "btn_save_profile"][0]
        save_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Error displayed
        self.assertTrue(len(at.error) > 0)
        error_text = " ".join([e.value for e in at.error])
        self.assertIn("Age must be greater than 0", error_text)
        self.assertIn("Height must be a valid numeric value", error_text)

        # Still in Edit Mode
        self.assertTrue(len(at.text_input) >= 4)
        cancel_btns = [b for b in at.button if b.key == "btn_cancel_edit_profile"]
        self.assertEqual(len(cancel_btns), 1)

        # File was NOT modified
        loaded = load_user_profile(profile_path=self.test_profile_path)
        self.assertEqual(loaded["profile"]["age_years"], 30)
        self.assertEqual(loaded["profile"]["height_cm"], 175.0)

    # -------------------------------------------------------------------------
    # 9. Existing profiles without a name still load correctly
    # -------------------------------------------------------------------------
    def test_09_existing_profiles_without_name_load_correctly(self) -> None:
        """Verify legacy profiles saved without a 'name' field deserialize and render safely."""
        # Create legacy profile without 'name'
        legacy_payload = {
            "updated_at": "2026-11-01T12:00:00",
            "profile": {
                "age_years": 28,
                "sex": "female",
                "height_cm": 165.0,
                "weight_kg": 60.0,
                "activity_level": "moderate",
                "goal": "maintain_weight",
            },
            "targets": {
                "bmr_kcal": 1330.25,
                "activity_level": "moderate",
                "activity_multiplier": 1.55,
                "tdee_kcal": 2061.89,
                "goal": "maintain_weight",
                "calorie_adjustment_kcal": 0.0,
                "daily_calorie_target_kcal": 2061.89,
            },
        }
        with open(self.test_profile_path, "w", encoding="utf-8") as f:
            json.dump(legacy_payload, f, indent=2)

        # Verify load_user_profile works
        loaded = load_user_profile(profile_path=self.test_profile_path)
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded["profile"].get("name"))

        # Verify AppTest handles legacy profile gracefully
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # View mode renders with clean default name fallback
        all_text = " ".join([m.value for m in at.markdown])
        self.assertIn("Personal Profile", all_text)
        self.assertIn("Not specified", all_text)

    # -------------------------------------------------------------------------
    # 10. Dashboard targets refresh after profile edits
    # -------------------------------------------------------------------------
    def test_10_dashboard_targets_refresh_after_profile_edits(self) -> None:
        """Verify Daily Dashboard calorie budget refreshes immediately after profile updates."""
        # 1. Maintain weight target (2008.5 kcal)
        save_user_profile(
            {
                "age_years": 25,
                "sex": "male",
                "height_cm": 175.0,
                "weight_kg": 70.0,
                "activity_level": "sedentary",
                "goal": "maintain_weight",
            },
            profile_path=self.test_profile_path,
        )

        p1 = load_user_profile(profile_path=self.test_profile_path)
        comp1 = compute_calorie_comparison(500.0, p1["targets"]["daily_calorie_target_kcal"])
        self.assertEqual(comp1["target_calories"], 2008.5)
        self.assertEqual(comp1["remaining_calories"], 1508.5)

        # 2. Edit profile to gain weight (+300 kcal -> 2308.5 kcal)
        save_user_profile(
            {
                "age_years": 25,
                "sex": "male",
                "height_cm": 175.0,
                "weight_kg": 70.0,
                "activity_level": "sedentary",
                "goal": "gain_weight",
            },
            profile_path=self.test_profile_path,
        )

        p2 = load_user_profile(profile_path=self.test_profile_path)
        comp2 = compute_calorie_comparison(500.0, p2["targets"]["daily_calorie_target_kcal"])
        self.assertEqual(comp2["target_calories"], 2308.5)
        self.assertEqual(comp2["remaining_calories"], 1808.5)

    # -------------------------------------------------------------------------
    # 11. BMR, TDEE, and biological sex explanation consistency
    # -------------------------------------------------------------------------
    def test_11_bmr_tdee_calculation_and_sex_explanation(self) -> None:
        """Verify Mifflin-St Jeor formula and biological sex explanation in setup/edit mode."""
        male_bmr = calculate_bmr(70.0, 175.0, 25, "male")
        self.assertEqual(male_bmr, 1673.75)

        female_bmr = calculate_bmr(60.0, 165.0, 28, "female")
        self.assertEqual(female_bmr, 1330.25)

        # In edit mode, biological sex explanation is present
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        at.session_state["user_profile_path"] = self.test_profile_path
        at.run(timeout=30)

        all_text = " ".join([c.value for c in at.caption] + [m.value for m in at.markdown])
        self.assertIn("Mifflin-St Jeor", all_text)
        self.assertIn("baseline", all_text.lower())


if __name__ == "__main__":
    unittest.main()
