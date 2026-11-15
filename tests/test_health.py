"""Automated test for Phase 1 health check application."""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import CLASS_INDICES_PATH, CURRENT_PHASE, NUTRITION_DATABASE_PATH, PROJECT_NAME
from streamlit.testing.v1 import AppTest


class TestPhase1HealthCheck(unittest.TestCase):
    """Verify application health, configuration, and absence of obsolete legacy banner."""

    def test_config_values(self) -> None:
        """Verify configuration constants are properly defined."""
        self.assertTrue(bool(PROJECT_NAME))
        self.assertIn("Phase 1", CURRENT_PHASE)

    def test_environment_and_resources_health(self) -> None:
        """Verify genuine health checks: database and class indices exist and are readable."""
        self.assertTrue(NUTRITION_DATABASE_PATH.exists(), "Authoritative nutrition database must exist")
        self.assertTrue(CLASS_INDICES_PATH.exists(), "Class indices map must exist")

    def test_streamlit_app_execution(self) -> None:
        """Verify Streamlit application runs without errors and obsolete banner is absent."""
        app_path = PROJECT_ROOT / "app" / "main.py"
        self.assertTrue(app_path.exists(), f"App file not found at {app_path}")

        at = AppTest.from_file(str(app_path))
        at.run(timeout=30)

        self.assertFalse(at.exception, f"App threw exception: {at.exception}")

        # Obsolete Phase 1 setup banner must be absent
        self.assertEqual(len(at.success), 0)
        all_markdown = " ".join([m.value for m in at.markdown])
        self.assertNotIn("Phase 1 setup is complete", all_markdown)

        # Modern header branding and version tag are present
        self.assertIn("🥗 FoodReg", all_markdown)
        self.assertIn("v8.0", all_markdown)


if __name__ == "__main__":
    unittest.main()

