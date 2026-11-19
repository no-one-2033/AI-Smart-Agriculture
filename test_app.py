import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_starts_without_uploads_or_downloads(self):
        app = AppTest.from_file(str(Path(__file__).with_name('app.py'))).run(timeout=30)
        self.assertFalse(list(app.exception), str(list(app.exception)))
        self.assertEqual([tab.label for tab in app.tabs],
                         ['Mixed-land map', 'Single-tile classification', 'Models & monitoring'])
