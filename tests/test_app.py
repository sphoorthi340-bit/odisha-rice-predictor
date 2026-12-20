from pathlib import Path
import unittest
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
from inference import predict
from train import FEATURES
ROOT = Path(__file__).resolve().parent.parent

class AppTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(ROOT / 'app.py')).run(timeout=20)

    def test_predict_compare_save_reset_and_isolation(self):
        first, other = self.app(), self.app()
        first.button[1].click().run()
        self.assertFalse(first.exception)
        original = first.session_state['results'][0]
        model = joblib.load(ROOT / 'models/yield_model.pkl')
        enc = joblib.load(ROOT / 'models/encoders.joblib')
        self.assertEqual(original['yield_t_ha'], predict(model, enc, original))
        first.number_input[1].set_value(780).run()
        first.button[1].click().run()
        self.assertEqual(len(first.session_state['results']), 2)
        self.assertEqual(other.session_state['results'], [])
        first.button[2].click().run()
        self.assertEqual(len(first.session_state['dashboard']), 1)
        first.button[0].click().run()
        self.assertEqual(first.session_state['results'], [])
        self.assertEqual(first.session_state['dashboard'], [])
        self.assertFalse(first.exception)

    def test_fixed_rows_and_invalid_inputs(self):
        model = joblib.load(ROOT / 'models/yield_model.pkl')
        enc = joblib.load(ROOT / 'models/encoders.joblib')
        for values in pd.read_csv(ROOT / 'odisha_rice.csv').iloc[[0, 6]].to_dict('records'):
            encoded = {**values, **{name+'_enc': int(enc[name].transform([values[name]])[0]) for name in enc}}
            expected = float(model.predict(pd.DataFrame([encoded], columns=FEATURES))[0])
            self.assertEqual(predict(model, enc, values), expected)
            for key, invalid in [('district', 'Unknown'), ('rain_mm', -1), ('temp_c', float('nan')), ('year', 2018.5)]:
                with self.assertRaises(ValueError):
                    predict(model, enc, {**values, key: invalid})
