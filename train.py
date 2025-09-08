# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Paths
DATA_PATH = "odisha_rice.csv"
MODEL_PATH = "models/yield_model.pkl"
ENCODER_PATH = "models/encoders.joblib"

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# Rename target
df.rename(columns={'yield_t_ha': 'yield'}, inplace=True)

# Encode categorical features
encoders = {}
for col in ['district', 'season']:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    encoders[col] = le

# Features and target
features = ['year', 'district_enc', 'season_enc', 'rain_mm', 'temp_c', 'soil_pH', 'nitrogen']
X = df[features]
y = df['yield']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model and encoders
joblib.dump(model, MODEL_PATH)
joblib.dump(encoders, ENCODER_PATH)

print("✅ Training complete. Model and encoders saved.")
