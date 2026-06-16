from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib, json, numpy as np
from pathlib import Path

app = FastAPI(title="FORGE API",
              description="Training philosophy classification & performance forecasting")

# CORS so the Streamlit frontend (different Cloud Run URL) can call this
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

BASE = Path(__file__).parent
clf = joblib.load(BASE / "philosophy_clf.joblib")
forecaster = joblib.load(BASE / "forecaster.joblib")
norm = json.load(open(BASE / "forecast_norm.json"))
MU, SD = np.array(norm["mu"]), np.array(norm["sd"])
FEATURES, WINDOW = norm["features"], norm["window"]

# ---------- Schemas ----------
class ProgramParams(BaseModel):
    sessions_per_week: float = Field(..., ge=1, le=7)
    sets_per_muscle_week: float = Field(..., ge=1, le=40)
    exercises_per_session: float = Field(..., ge=1, le=30)
    intensity_pct_1rm: float = Field(..., ge=30, le=100)
    proximity_to_failure: float = Field(..., ge=0, le=4)
    intensity_techniques: float = Field(..., ge=0, le=6)
    session_duration_min: float = Field(..., ge=10, le=180)
    rest_between_sets_s: float = Field(..., ge=15, le=360)
    rep_range_low: float = Field(..., ge=1, le=30)
    rep_range_high: float = Field(..., ge=1, le=30)
    typical_sets_per_ex: float = Field(..., ge=1, le=12)

class Session(BaseModel):
    day_gap: float; total_sets: float; total_reps: float; avg_load_pct: float
    prox_failure: float; used_techniques: float; duration_min: float
    performance_index: float

class SessionWindow(BaseModel):
    sessions: list[Session] = Field(..., min_length=WINDOW, max_length=WINDOW)

# ---------- Endpoints ----------
ORDER = ['sessions_per_week', 'sets_per_muscle_week', 'exercises_per_session',
         'intensity_pct_1rm', 'proximity_to_failure', 'intensity_techniques',
         'session_duration_min', 'rest_between_sets_s',
         'rep_range_low', 'rep_range_high', 'typical_sets_per_ex']

@app.get("/")
def health():
    return {"status": "ok", "service": "FORGE", "classes": list(clf.classes_)}

@app.post("/classify")
def classify(p: ProgramParams):
    x = np.array([[getattr(p, c) for c in ORDER]])
    probs = clf.predict_proba(x)[0]
    ranked = sorted(zip(clf.classes_, probs), key=lambda t: -t[1])
    return {"philosophy": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 3),
            "ranking": [{"philosophy": c, "probability": round(float(pr), 3)}
                        for c, pr in ranked]}

@app.post("/forecast")
def forecast(w: SessionWindow):
    arr = np.array([[getattr(s, f) for f in FEATURES] for s in w.sessions])
    if arr.shape != (WINDOW, len(FEATURES)):
        raise HTTPException(400, f"expected {WINDOW}x{len(FEATURES)} window")
    z = (arr - MU) / SD
    bag = np.concatenate([z.mean(axis=0), z.std(axis=0)]).reshape(1, -1)
    pred = float(forecaster.predict(bag)[0])
    last = float(arr[-1, FEATURES.index("performance_index")])
    return {"predicted_next_performance": round(pred, 4),
            "last_session_performance": round(last, 4),
            "projected_change_pct": round((pred - last) / last * 100, 1)}