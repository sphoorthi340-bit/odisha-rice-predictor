from pathlib import Path
import tempfile
import unittest
import joblib
import pandas as pd
from train import train, DATA_PATH, FEATURES


class ModelTests(unittest.TestCase):
    def test_training_artifacts_predict_same_rice_row(self):
        with tempfile.TemporaryDirectory() as output:
            model, encoders = train(output_dir=output)
            row = pd.read_csv(DATA_PATH).iloc[[0]].copy()
            for column, encoder in encoders.items():
                row[column + '_enc'] = encoder.transform(row[column])
            first = model.predict(row[FEATURES])[0]
            restored = joblib.load(Path(output) / 'yield_model.pkl')
            self.assertEqual(first, restored.predict(row[FEATURES])[0])
            self.assertGreater(first, 0)
            self.assertEqual(len(model.feature_importances_), len(FEATURES))
            self.assertEqual(list(model.feature_names_in_), FEATURES)
            self.assertEqual(encoders['season'].classes_.tolist(), joblib.load(Path(output) / 'encoders.joblib')['season'].classes_.tolist())

    def test_missing_columns_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'bad.csv'
            path.write_text('district,season\nCuttack,Kharif\n')
            with self.assertRaisesRegex(ValueError, 'Missing dataset columns'):
                train(path)

    def test_import_does_not_retrain_tracked_model(self):
        import importlib
        import train as module
        before = module.MODEL_PATH.read_bytes()
        importlib.reload(module)
        self.assertEqual(module.MODEL_PATH.read_bytes(), before)
