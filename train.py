"""Train the rice demonstration model explicitly; importing never rewrites artifacts."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "odisha_rice.csv"
MODEL_PATH = ROOT / "models/yield_model.pkl"
ENCODER_PATH = ROOT / "models/encoders.joblib"
FEATURES = ['year', 'district_enc', 'season_enc', 'rain_mm', 'temp_c', 'soil_pH', 'nitrogen']


def train(data_path=DATA_PATH, output_dir=None):
    """Fit a deterministic example model. Persist only when explicitly requested."""
    frame = pd.read_csv(data_path)
    required = {'district', 'season', 'yield_t_ha', 'year', 'rain_mm', 'temp_c', 'soil_pH', 'nitrogen'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing))}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Training data contains missing values")
    encoders = {}
    for column in ['district', 'season']:
        encoders[column] = LabelEncoder().fit(frame[column])
        frame[column + '_enc'] = encoders[column].transform(frame[column])
    features = frame[FEATURES]
    target = frame['yield_t_ha']
    x_train, _, y_train, _ = train_test_split(features, target, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output / MODEL_PATH.name)
        joblib.dump(encoders, output / ENCODER_PATH.name)
    return model, encoders


if __name__ == '__main__':
    train(output_dir=ROOT / 'models')
    print('Training complete. Demonstration model and encoders saved; no field accuracy is implied.')
