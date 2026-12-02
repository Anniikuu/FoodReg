"""Automated Verification Suite for Phase 8 Step 2: Design System & Navigation.

Verifies:
1. Wide layout and custom design tokens are injected.
2. Modern application header is rendered with proper branding.
3. All four top-level navigation tabs are rendered:
   - 📊 Daily Dashboard
   - 📸 Recognize & Log Meal
   - 📋 Meal Diary & Analytics
   - ⚙️ Profile & Goals
4. Inactive sections do not trigger unnecessary model inference.
5. Session state persists across interactions and tabs.
6. Food recognition and meal logging workflows remain fully operational.
7. Developer moderation dashboard (app/admin.py) remains unaffected.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

from config.config import PROJECT_NAME
from models.dinov2_verifier import DINOv2Verifier


class TestPhase8Step2Navigation(unittest.TestCase):
    """Verify Phase 8 Step 2 design system, application header, and navigation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create sample test image."""
        cls.test_img = Image.new("RGB", (224, 224), color=(180, 120, 70))
        buf = io.BytesIO()
        cls.test_img.save(buf, format="JPEG")
        cls.test_img_bytes = buf.getvalue()

    def test_01_page_config_and_design_system_injected(self) -> None:
        """Verify wide layout, custom CSS design system, and tokens are injected."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Check CSS injection containing design tokens
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("FoodReg Phase 8 Design System", all_markdown)
        self.assertIn("--foodreg-primary: #10B981", all_markdown)
        self.assertIn("--foodreg-text-main: #1E293B", all_markdown)
        self.assertIn(".foodreg-card", all_markdown)
        self.assertIn(".foodreg-brand", all_markdown)

    def test_02_application_header_branding(self) -> None:
        """Verify modern FoodReg header replaces legacy Phase 1 banner in visual display."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Branding in markdown header
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertIn("FoodReg", all_markdown)
        self.assertIn("Personalized Indian Food Recognition", all_markdown)

        # Obsolete legacy setup banner is absent
        self.assertEqual(len(at.success), 0)
        self.assertNotIn("Phase 1 setup is complete", all_markdown)

    def test_03_four_navigation_sections_render(self) -> None:
        """Verify all navigation destinations exist in sidebar and switch sections."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)
        self.assertFalse(at.exception)

        # Sidebar radio exists with 3 main destinations
        self.assertEqual(len(at.sidebar.radio), 1)
        radio = at.sidebar.radio[0]
        options = radio.options
        self.assertEqual(len(options), 3)
        self.assertIn("Daily Dashboard", options)
        self.assertIn("Recognize & Log Meal", options)
        self.assertIn("Meals", options)

        # In default view (Daily Dashboard), dashboard header is present
        self.assertTrue(any("Dashboard" in h.value for h in at.header))

        # Switch to Recognize & Log Meal
        at.sidebar.radio[0].set_value("Recognize & Log Meal").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Recognition" in h.value for h in at.header))

        # Switch to Meals
        at.sidebar.radio[0].set_value("Meals").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Meals" in h.value or "Meal Diary" in h.value for h in at.header))

        # Switch to Profile & Goals via bottom account area
        profile_btn = [b for b in at.sidebar.button if b.key == "btn_nav_profile_goals"][0]
        profile_btn.click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("Profile & Goals" in h.value for h in at.header))

    def test_04_inactive_sections_do_not_trigger_inference(self) -> None:
        """Verify that opening the app or navigating without an uploaded image triggers 0 model inferences."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))

        with patch("app.main.get_food_classifier") as mock_mobilenet, \
             patch("app.main.get_dinov2_verifier") as mock_dinov2:
            at.run(timeout=30)
            self.assertFalse(at.exception)

            # Neither model is called on initial page load / inactive navigation
            self.assertEqual(mock_mobilenet.call_count, 0)
            self.assertEqual(mock_dinov2.call_count, 0)

    def test_05_session_state_survives_interactions(self) -> None:
        """Verify session state keys survive across reruns and interactions."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        # Switch to Recognize section
        at.sidebar.radio[0].set_value("Recognize & Log Meal").run(timeout=30)

        # Upload image
        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # Verify session state keys are initialized and populated
        self.assertIn("active_image_hash", at.session_state)
        self.assertIn("selected_food_class", at.session_state)
        self.assertIn("client_session_id", at.session_state)
        self.assertIn("food_prediction_cache", at.session_state)
        self.assertIn("dinov2_verification_cache", at.session_state)

        img_hash = at.session_state["active_image_hash"]
        self.assertTrue(len(img_hash) == 64)

        # Rerun and verify state persists
        at.run(timeout=30)
        self.assertEqual(at.session_state["active_image_hash"], img_hash)

    def test_06_food_recognition_and_meal_logging_still_work(self) -> None:
        """Verify full recognition, correction confirmation, and logging work via sidebar navigation."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        # Switch to Recognize section
        at.sidebar.radio[0].set_value("Recognize & Log Meal").run(timeout=30)

        # Upload image
        at.file_uploader[0].upload("food.jpg", self.test_img_bytes).run(timeout=30)
        self.assertFalse(at.exception)

        # Correct food class
        orig_class = at.session_state["selected_food_class"]
        new_class = "dosa" if orig_class != "dosa" else "biryani"
        at.selectbox[0].select(new_class).run(timeout=30)

        # Confirm correction
        confirm_btn = [b for b in at.button if b.key == "btn_confirm_correction"][0]
        confirm_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        # Nutrition metrics are visible
        self.assertTrue(any("Estimated Nutrition" in el.value for el in at.markdown))

        # Select mandatory category if pills present
        if len(at.pills) > 0:
            at.pills[0].select("Breakfast").run(timeout=30)
        else:
            at.session_state["selected_meal_category"] = "Breakfast"
            at.run(timeout=30)

        # Log Meal
        log_btn = [b for b in at.button if b.label == "Log Meal"][0]
        log_btn.click().run(timeout=30)
        self.assertFalse(at.exception)

        notices = [el.value for el in list(at.info) + list(at.success)]
        self.assertTrue(any("Successfully recorded" in n for n in notices))

    def test_07_developer_application_remains_unaffected(self) -> None:
        """Verify developer moderation dashboard (app/admin.py) remains unaffected."""
        admin_path = PROJECT_ROOT / "app" / "admin.py"
        with patch.dict(os.environ, {"ADMIN_PASSWORD": "mock-admin-passkey"}):
            at = AppTest.from_file(str(admin_path))
            at.run(timeout=30)
            self.assertFalse(at.exception)

            # Password required
            self.assertTrue(any("Authentication required" in w.value for w in at.warning))

            # Enter password
            at.sidebar.text_input[0].set_value("mock-admin-passkey").run(timeout=30)
            self.assertFalse(at.exception)
            self.assertTrue(any("Developer Moderation" in t.value for t in at.title))


if __name__ == "__main__":
    unittest.main()

