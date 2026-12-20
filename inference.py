"""Validated inference contract shared by the UI and regression checks."""
import math
import pandas as pd
from train import FEATURES

LIMITS = {'year': (2000, 2100), 'rain_mm': (0, 5000), 'temp_c': (-10, 50),
          'soil_pH': (3, 9), 'nitrogen': (0, 1000)}


def predict(model, encoders, values):
    for name, (low, high) in LIMITS.items():
        value = float(values[name])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{name} must be between {low} and {high}.')
    if float(values['year']) != int(values['year']):
        raise ValueError('Year must be an integer.')
    encoded = {}
    for name in ('district', 'season'):
        if values[name] not in encoders[name].classes_:
            raise ValueError(f'Unsupported {name}. Choose a fitted category.')
        encoded[name + '_enc'] = int(encoders[name].transform([values[name]])[0])
    frame = pd.DataFrame([{**values, **encoded}], columns=FEATURES)
    return float(model.predict(frame)[0])
