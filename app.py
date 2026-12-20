import subprocess
"""Rice inference lab. Every result comes from the committed fitted model."""
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from inference import predict
from train import FEATURES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Odisha Rice · Inference lab', page_icon='🌾', layout='wide')
st.title('🌾 Compare rice yield examples')
st.caption('Live application · sample data · real random-forest inference')
st.info('Educational demonstration: only 12 dataset rows, unverified provenance and no field validation. Results are not agronomic advice.')
try:
    model = joblib.load(ROOT / 'models/yield_model.pkl')
    encoders = joblib.load(ROOT / 'models/encoders.joblib')
    data = pd.read_csv(ROOT / 'odisha_rice.csv')
except Exception:
    st.error('The bundled inference artifacts could not be loaded. Check the deployment dependencies; do not upload replacement model files.')
    st.stop()

if st.button('Reset session'):
    for key in list(st.session_state):
        del st.session_state[key]
    st.rerun()
st.session_state.setdefault('results', [])
st.session_state.setdefault('dashboard', [])

left, right = st.columns([1, 1.2])
with left:
    preset = st.selectbox('Start from a dataset row', [f"{i + 1}: {r.district}, {r.year}" for i, r in data.iterrows()])
    row = data.iloc[int(preset.split(':')[0]) - 1]
    st.caption('Rice · Kharif only. Change rainfall alone to compare two predictions.')
    district = st.selectbox('District', encoders['district'].classes_.tolist(), index=encoders['district'].classes_.tolist().index(row.district))
    season = st.selectbox('Season', encoders['season'].classes_.tolist())
    year = st.number_input('Year', 2000, 2100, int(row.year))
    rain = st.number_input('Rainfall (mm)', 0, 5000, int(row.rain_mm))
    temp = st.number_input('Average temperature (°C)', -10.0, 50.0, float(row.temp_c))
    ph = st.number_input('Soil pH', 3.0, 9.0, float(row.soil_pH))
    nitrogen = st.number_input('Nitrogen (source unit unverified)', 0.0, 1000.0, float(row.nitrogen))
    if st.button('Predict yield', type='primary'):
        values = dict(year=year, district=district, season=season, rain_mm=rain, temp_c=temp, soil_pH=ph, nitrogen=nitrogen)
        try:
            result = {**values, 'yield_t_ha': predict(model, encoders, values)}
            st.session_state.results = (st.session_state.results + [result])[-2:]
        except ValueError as error:
            st.error(str(error))
with right:
    st.subheader('Your result')
    results = st.session_state.results
    if results:
        latest = results[-1]
        st.metric('Rice yield (t/ha)', f"{latest['yield_t_ha']:.3f}")
        st.warning('This model fits a tiny example dataset. A numerical result does not establish accuracy or suitability for a farm.')
        if len(results) == 2:
            delta = results[-1]['yield_t_ha'] - results[0]['yield_t_ha']
            st.write(f'Change from previous prediction: {delta:+.3f} t/ha')
            if delta == 0:
                st.caption('The forest can return the same prediction when both inputs follow the same tree partitions. No change is forced.')
            st.dataframe(pd.DataFrame(results), hide_index=True)
        if st.button('Save to dashboard'):
            st.session_state.dashboard.append(latest.copy())
    else:
        st.write('Choose a row and predict. Then change one input and predict again.')
    st.subheader('Seven fitted feature importances')
    importance = pd.DataFrame({'Feature': FEATURES, 'Importance': model.feature_importances_})
    st.altair_chart(alt.Chart(importance).mark_bar(color='#268454').encode(
        y=alt.Y('Feature:N', sort=FEATURES), x='Importance:Q', tooltip=['Feature', 'Importance']), width='stretch')
    st.caption('Global fitted-model importance; not a causal explanation of this prediction.')
with st.expander('How it works · source, decisions and limits'):
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        if revision.returncode == 0:
            st.caption('Source revision: ' + revision.stdout.strip())
    except OSError:
        st.caption('Source revision is unavailable in this runtime.')
    st.write('Training: 12 CSV rows → district/season label encoders → seven ordered features → 200-tree random forest. Runtime: validated inputs → saved encoders → saved model → yield. Training is explicit and never runs on page load.')
    st.write('The fit uses a deterministic 75% split. Year and district encoding do not establish future or geographic generalization. Nitrogen units are not documented in the CSV. Yield units follow its yield_t_ha column.')
    st.markdown('[Inference contract](https://github.com/sphoorthi340-bit/odisha-rice-predictor/blob/main/inference.py) · [Training](https://github.com/sphoorthi340-bit/odisha-rice-predictor/blob/main/train.py) · [Tests](https://github.com/sphoorthi340-bit/odisha-rice-predictor/tree/main/tests)')
with st.expander('Session dashboard'):
    st.caption('Results stay in this Streamlit session. Reset clears them; there is no persistent account.')
    st.dataframe(pd.DataFrame(st.session_state.dashboard), hide_index=True)
