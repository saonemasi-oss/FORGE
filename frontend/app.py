import streamlit as st
import requests
import os

API_URL = os.environ.get("FORGE_API_URL", "http://localhost:8000")

st.set_page_config(page_title="FORGE", page_icon="🏋️", layout="centered")
st.title("🏋️ FORGE")
st.caption("Which school of training does your program belong to?")

st.markdown("Set your program's parameters and FORGE will classify its training "
            "philosophy — the same four schools discovered across 80 years of "
            "bodybuilding history.")

col1, col2 = st.columns(2)
with col1:
    sessions = st.slider("Sessions per week", 1.0, 7.0, 4.0, 0.5)
    sets_week = st.slider("Sets per muscle / week", 1.0, 40.0, 12.0, 1.0)
    ex_session = st.slider("Exercises per session", 1.0, 30.0, 6.0, 1.0)
    intensity = st.slider("Avg load (% 1RM)", 30.0, 100.0, 72.0, 1.0)
    prox = st.slider("Proximity to failure (0=to failure)", 0.0, 4.0, 1.0, 1.0)
    techniques = st.slider("Intensity techniques used", 0.0, 6.0, 1.0, 1.0)
with col2:
    duration = st.slider("Session duration (min)", 10.0, 180.0, 70.0, 5.0)
    rest = st.slider("Rest between sets (s)", 15.0, 360.0, 120.0, 15.0)
    rep_low = st.slider("Rep range low", 1.0, 30.0, 6.0, 1.0)
    rep_high = st.slider("Rep range high", 1.0, 30.0, 12.0, 1.0)
    sets_ex = st.slider("Working sets per exercise", 1.0, 12.0, 3.0, 0.5)

if st.button("Classify my program", type="primary"):
    payload = {
        "sessions_per_week": sessions, "sets_per_muscle_week": sets_week,
        "exercises_per_session": ex_session, "intensity_pct_1rm": intensity,
        "proximity_to_failure": prox, "intensity_techniques": techniques,
        "session_duration_min": duration, "rest_between_sets_s": rest,
        "rep_range_low": rep_low, "rep_range_high": rep_high,
        "typical_sets_per_ex": sets_ex,
    }
    try:
        r = requests.post(f"{API_URL}/classify", json=payload, timeout=10)
        r.raise_for_status()
        data = r.json()
        st.success(f"**{data['philosophy']}** — {data['confidence']*100:.1f}% confidence")
        st.subheader("Full ranking")
        for item in data["ranking"]:
            st.write(f"{item['philosophy']}")
            st.progress(item["probability"])
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach FORGE API at {API_URL}. Is the backend running? ({e})")

st.divider()
st.caption("FORGE · MSc Data Science project · models trained on 30 historical "
           "programs spanning 1946–2022")