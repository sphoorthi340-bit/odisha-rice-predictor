"""Streamlit's in-process runner; no web service or personal account."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_rice_prediction_chart_and_session_save(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / 'app.py')).run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertEqual(len(app.text_input), 0)  # no fake password/account collection
        self.assertEqual(app.selectbox[1].options, ['Rice'])
        app.button[0].click().run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(app.metric[0].label.startswith('Rice Yield'))
        self.assertFalse(any('Feature importance not available' in item.value for item in app.info))
        app.button[1].click().run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state['dashboard']), 1)
        self.assertEqual(app.session_state['dashboard'][0]['crop'], 'Rice')
