# app.py
import streamlit as st
import pandas as pd
import joblib
import os
import altair as alt
import json

# ============================
# PWA Manifest (Optional)
# ============================
if os.path.exists("manifest.json"):
    with open("manifest.json") as f:
        manifest = json.load(f)
    st.markdown(
        f"""
        <link rel="manifest" href="data:application/json,{json.dumps(manifest)}">
        <style>
            body {{
                background-color: {manifest.get('theme_color','#FFFFFF')};
            }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ============================
# PAGE CONFIG
# ============================
st.set_page_config(page_title="🌾 AI Crop Yield Predictor", layout="wide")

MODEL_PATH = "models/yield_model.pkl"
ENCODER_PATH = "models/encoders.joblib"
HIST_PATH = "odisha_rice.csv"

# ============================
# LOGIN PAGE
# ============================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "dashboard" not in st.session_state:
    st.session_state.dashboard = []

if not st.session_state.logged_in:
    st.title("🔐 Farmer Login / କୃଷକ ଲଗଇନ୍")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    name = st.text_input("Name / ନାମ")
    if st.button("Login"):
        if email.strip() and password.strip() and name.strip():
            st.session_state.logged_in = True
            st.session_state.email = email
            st.session_state.username = name
            st.success(f"👋 Welcome {name}!")
            st.rerun()
        else:
            st.error("Please enter all fields.")
    st.stop()

# ============================
# LOAD MODEL + HISTORICAL DATA
# ============================
try:
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)
except Exception:
    st.error("❌ Model or encoders not found. Run train.py first.")
    st.stop()

historical_defaults = {"rain_mm": 1000, "temp_c": 28.0, "soil_pH": 6.5, "nitrogen": 120.0}
if os.path.exists(HIST_PATH):
    try:
        df_hist = pd.read_csv(HIST_PATH)
        historical_defaults = {
            "rain_mm": int(df_hist["rain_mm"].mean()),
            "temp_c": round(df_hist["temp_c"].mean(), 1),
            "soil_pH": round(df_hist["soil_pH"].mean(), 1),
            "nitrogen": round(df_hist["nitrogen"].mean(), 1)
        }
    except Exception:
        pass

# ============================
# MAIN APP
# ============================
st.title("🌾 AI-powered Crop Yield Predictor")
tabs = st.tabs(["🌱 Input Data", "📊 Results", "🗂 My Dashboard"])

# ========== INPUT TAB ==========
with tabs[0]:
    st.header("🌱 Enter Crop & Soil Details / କ୍ଷେତ୍ର ତଥ୍ୟ")

    # Mobile-friendly columns
    col1, col2 = st.columns([2, 1])

    # Pre-filled demo scenarios
    demo_scenarios = {
        "Normal Rainfall": {"rain": historical_defaults["rain_mm"], "temp": historical_defaults["temp_c"],
                            "ph": historical_defaults["soil_pH"], "nitrogen": historical_defaults["nitrogen"]},
        "Low Rainfall": {"rain": int(historical_defaults["rain_mm"]*0.6), "temp": historical_defaults["temp_c"]+2,
                         "ph": historical_defaults["soil_pH"]-0.5, "nitrogen": int(historical_defaults["nitrogen"]*0.8)},
        "High Rainfall": {"rain": int(historical_defaults["rain_mm"]*1.5), "temp": historical_defaults["temp_c"]-2,
                          "ph": historical_defaults["soil_pH"]+0.2, "nitrogen": int(historical_defaults["nitrogen"]*1.2)}
    }

    scenario_choice = col1.selectbox("Choose Demo Scenario / ପ୍ରତ୍ୟାହାର ପରିସ୍ଥିତି", list(demo_scenarios.keys()))
    scenario_inputs = demo_scenarios[scenario_choice]

    # Input fields
    crops = ["Rice", "Maize", "Wheat"]
    crop = col1.selectbox("Crop / ଫସଲ", crops)

    districts = df_hist['district'].unique().tolist() if os.path.exists(HIST_PATH) else ["District1"]
    district = col1.selectbox("District / ଜିଲ୍ଲା", districts)

    seasons = df_hist['season'].unique().tolist() if os.path.exists(HIST_PATH) else ["Kharif", "Rabi"]
    season = col1.selectbox("Season / ଋତୁ", seasons)

    current_year = pd.Timestamp.now().year
    year = col1.number_input("Year", min_value=2000, max_value=2100, value=current_year)

    rain = col1.number_input("Rainfall (mm)", 0, 5000, value=scenario_inputs["rain"])
    temp = col1.number_input("Avg Temp (°C)", -10.0, 50.0, value=scenario_inputs["temp"])
    ph = col1.number_input("Soil pH", 3.0, 9.0, value=scenario_inputs["ph"])
    nitrogen = col1.number_input("Nitrogen (kg/ha)", 0.0, 1000.0, value=scenario_inputs["nitrogen"])

    if col1.button("🔍 See Results"):
        # Encode district & season
        try:
            district_enc = encoders['district'].transform([district])[0]
            season_enc = encoders['season'].transform([season])[0]
        except Exception as e:
            st.error(f"Encoding failed: {e}")
            st.stop()

        features = pd.DataFrame([[year, district_enc, season_enc, rain, temp, ph, nitrogen]],
                                columns=['year','district_enc','season_enc','rain_mm','temp_c','soil_pH','nitrogen'])
        try:
            pred = model.predict(features)[0]
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        st.session_state["latest_result"] = {
            "year": year, "crop": crop, "pred": pred,
            "rain": rain, "temp": temp, "ph": ph, "nitrogen": nitrogen,
            "district": district, "season": season
        }
        st.success("✅ Prediction complete! Check the Results tab.")

# ========== RESULTS TAB ==========
with tabs[1]:
    st.header("📊 Prediction Results / ପ୍ରତିଫଳ")
    if "latest_result" not in st.session_state:
        st.info("Run a prediction first in the Input tab.")
    else:
        r = st.session_state["latest_result"]

        # Metric
        col1, col2 = st.columns([1, 2])
        col1.metric(label=f"{r['crop']} Yield ({r['year']})", value=f"{r['pred']:.2f} t/ha 🌾")

        # Feature Importance Chart
        try:
            features = ["rain_mm", "temp_c", "soil_pH", "nitrogen"]
            importance = model.feature_importances_
            df_imp = pd.DataFrame({"Feature": features, "Importance": importance})
            chart = alt.Chart(df_imp).mark_bar().encode(
                x='Feature', y='Importance', color='Importance',
                tooltip=['Feature','Importance']
            ).properties(height=250)
            col2.altair_chart(chart, use_container_width=True)
        except Exception:
            col2.info("Feature importance not available for this model.")

        # Color-coded recommendations
        st.subheader("💡 Recommendations / ସୁପାରିଶ")
        if r["rain"] < 800:
            st.warning("Rainfall is low → consider irrigation 💧")
        else:
            st.success("Rainfall is adequate ✅")

        if r["nitrogen"] < 100:
            st.warning("Nitrogen is low → apply fertilizer 🌱")
        else:
            st.success("Nitrogen is sufficient ✅")

        # Summary
        st.subheader("📖 Summary / ସାରାଂଶ")
        summary_en = f"Predicted {r['crop']} yield in {r['year']}: {r['pred']:.2f} t/ha. Rainfall {r['rain']} mm, Temp {r['temp']}°C, pH {r['ph']}, Nitrogen {r['nitrogen']}."
        summary_od = f"ଅନୁମାନିତ {r['crop']} ଉପଜ {r['year']}ରେ: {r['pred']:.2f} t/ha । ବର୍ଷାପାତ {r['rain']} mm, ତାପମାତ୍ରା {r['temp']}°C, pH {r['ph']}, ନାଇଟ୍ରୋଜେନ୍ {r['nitrogen']} ।"
        st.write(summary_en)
        st.write(summary_od)

        # Save to dashboard
        if st.button("💾 Save to Dashboard"):
            st.session_state.dashboard.append(r)
            st.success("Saved to dashboard!")

# ========== DASHBOARD TAB ==========
with tabs[2]:
    st.header("🗂 My Dashboard / ମୋର ଡ୍ୟାଶବୋର୍ଡ")
    if not st.session_state.dashboard:
        st.info("No saved results yet.")
    else:
        df_dash = pd.DataFrame(st.session_state.dashboard)
        st.dataframe(df_dash)
