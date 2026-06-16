# FORGE — Fitness-Oriented Regression & Generalization Engine

**An end-to-end machine learning study of 80 years of resistance training.** FORGE encodes the famous training programs of bodybuilding history as data, then mines, classifies, simulates, and forecasts them across four ML disciplines — data mining, supervised learning, neural sequence modelling, and cloud deployment.

> **Live demo:** [FORGE classifier](https://forge-frontend-150551383910.europe-west2.run.app) · [API docs](https://forge-backend-150551383910.europe-west2.run.app/docs)
>
> Enter a training program's parameters and FORGE tells you which of the four historical *schools of thought* it belongs to.

MSc Data Science project · models trained on 30 historical programs spanning 1946–2022.

---

## The idea

For 80 years, lifters have argued about *how* to train: the high-volume golden era of Arnold and Zane, the low-volume "high intensity" (HIT) rebellion of Arthur Jones and Mike Mentzer, the strength tradition from Reg Park to modern 5×5, and today's evidence-based synthesis. These "schools of thought" are usually described qualitatively — in books, magazines, and gym folklore.

FORGE asks a data question: **are these schools real, quantifiable structures — and what, statistically, defines each one?** Every program is encoded as numeric parameters (sets, reps, frequency, intensity, rest, techniques), and a sequence of ML methods interrogates that data.

A central methodological principle throughout is **earned complexity**: every model is benchmarked against a simpler baseline before adoption, so each step up in sophistication has to justify itself.

---

## Project structure

```
FORGE/
├── notebooks/
│   ├── phase1_data_mining.ipynb          # program clustering, hierarchy, association rules
│   ├── phase1b_member_segmentation.ipynb # real gym-member behavioural clustering
│   ├── phase2_philosophy_classifier.ipynb# supervised philosophy classification + era bonus
│   ├── phase3a_simulation.ipynb          # synthetic training-log generator
│   └── phase3b_sequence_models.ipynb     # LSTM vs Transformer
├── data/
│   ├── raw/
│   │   ├── training_programs.csv         # 30 programs × 18 features (hand-encoded)
│   │   ├── exercises.csv                 # 42-exercise master table
│   │   ├── program_exercises.csv         # 346 program–exercise pairs
│   │   └── gym_members_exercise_tracking.csv  # Kaggle (V. Khorasani)
│   └── processed/                        # generated figures + synthetic logs
├── backend/                              # FastAPI service (Cloud Run)
├── frontend/                             # Streamlit app (Cloud Run)
├── encoding_rules.md                     # data dictionary & provenance
└── README.md
```

---

## Phase 1 — Data Mining

**Question:** can an unsupervised algorithm rediscover the schools of training from numbers alone?

Two complementary datasets:

**1a — Historical programs.** K-Means on 30 programs recovered four clusters that map almost perfectly onto *training philosophy* but only loosely onto *era*. The headline: **how you train is more informative than when you trained.** Reg Park's 1951 5×5 clusters with modern StrongLifts and Starting Strength; the complete HIT lineage (Jones → Mentzer → Yates → 2022 revival) forms one branch. Hierarchical clustering (Ward) cross-validated the result (ARI 0.565), with three sharp algorithm-independent schools — strength, HIT, volume — surrounding a softer "generalist" middle.

Association rule mining quantified *exercise fashion*: the **Pullover is bodybuilding's extinct exercise** (−0.41 support shift from old-school to modern), while Romanian Deadlift, Seated Cable Row, and Face Pull are modern inventions.

**1b — Real gym members.** Clustering 973 real members (Kaggle) found that the assigned *workout-type* label carries essentially zero behavioural signal (~25% of every type in every cluster), while **commitment, not workout type, is the true structure**. A striking secondary finding: among casual members, the algorithm splits by gender (anatomy dominates), but among committed members, male and female "athletes" merge into one cluster — *commitment erases gender*.

## Phase 2 — Machine Learning

**Question:** what statistically defines a school of thought?

An earned-complexity ladder under Leave-One-Out CV (n = 30):

| Model | Accuracy |
|---|---|
| Majority class | 0.300 |
| Decision stump | 0.463 |
| Decision tree (d=3) | 0.700 |
| Random forest | 0.800 |
| **Logistic regression** | **0.867** |

The *simplest genuine model wins* — the schools are roughly linearly separable, and 30 points estimate linear boundaries more reliably than they feed 300 trees. Coefficient analysis gives each school a one-line statistical definition (HIT = intensity techniques in short sessions; strength = heavy loads, long rests, low reps; volume = high rep floor, short rests; evidence-based = wide rep ranges). All four misclassifications are genuine hybrid programs.

**Bonus experiment:** training the same model on *era* instead of philosophy extracts far less signal (lift +0.367 vs +0.567), and every era error is *philosophy-preserving* — a 2022 Mentzer-revival program is dated to the 1979 HIT era because parametrically it is indistinguishable. **Era is only learnable insofar as it proxies philosophy.**

## Phase 3 — Neural Sequence Models

**Question (architectural):** does a Transformer extract sequential structure better than an LSTM?

Since no public dataset offers labelled session-level workout logs at scale, Phase 3a builds a **simulator**: each of the 30 programs becomes a generator producing realistic training diaries (progression with diminishing returns, volume-driven fatigue, deloads, adherence noise) for 1,000 lifters over 26 weeks → ~81,000 sessions. *This is a controlled architectural study, not a physiological model; all dynamics are declared assumptions.*

Phase 3b runs LSTM vs Transformer at matched ~19k-parameter budgets, split by lifter:

- **Classification** (which philosophy?): order-blind baseline 0.969 → LSTM 0.997 → Transformer 1.000. A ceiling — philosophy is a static prescription.
- **Forecasting** (next-session performance): last-value 0.1086 → linear trend 0.0870 → **ridge baseline 0.0786** → LSTM 0.0797 → Transformer 0.0791.

**The honest headline: the deep models never earned their complexity.** A ridge regression with thoughtful features matched both sequence architectures, and the two architectures tied with each other within run-to-run noise. At this scale and context length, *feature representation beat architecture* — a finding that mirrors most real-world short-sequence problems.

## Phase 4 — Cloud Deployment

Two independent **Google Cloud Run** microservices, built with Cloud Native Buildpacks (no Dockerfiles):

- **`backend/`** — FastAPI serving `/classify` (philosophy from program parameters) and `/forecast` (next-session performance). Ships the Phase 2 logistic-regression classifier and — true to the Phase 3 finding — the **ridge** forecaster, *deployed because it beat the deep models.* scikit-learn only, so the image is small and cold-starts fast (no PyTorch in production).
- **`frontend/`** — Streamlit app reading the backend URL from an environment variable, so the same code runs locally and in the cloud unchanged.

---

## Running it

**Notebooks** (Colab or local): each notebook's first config cell auto-detects the environment and resolves data paths; run top to bottom. Phase 3b benefits from a GPU runtime. Order: 1 → 1b → 2 → 3a → 3b (3b consumes the logs generated by 3a).

**Backend locally:**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --port 8000      # docs at http://localhost:8000/docs
```

**Frontend locally** (backend running first):
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

**Deploy to Cloud Run** (requires gcloud + a GCP project; pin Python 3.13 via `.python-version`):
```bash
# backend
cd backend && gcloud run deploy forge-backend --source . --region europe-west2 \
  --allow-unauthenticated --memory 1Gi --port 8080
# frontend (inject backend URL)
cd frontend && gcloud run deploy forge-frontend --source . --region europe-west2 \
  --allow-unauthenticated --memory 512Mi --port 8080 \
  --set-env-vars "FORGE_API_URL=<[backend-url](https://forge-backend-150551383910.europe-west2.run.app/docs)>"
```

---

## Data & provenance

Program parameters are factual training prescriptions documented in publicly available books, articles, and interviews — encoded numerically by the author (see `encoding_rules.md` for the full data dictionary and every judgment call). They are **not** reproduced text. The gym-members dataset is from Kaggle (V. Khorasani). All Phase 3 sequence data is synthetic, generated under the declared simulator assumptions.

## Limitations

- The program dataset is small (n = 30) and hand-encoded; conclusions concern the encoded prescriptions and are validated with cross-method agreement (K-Means / hierarchical / supervised) rather than large-sample statistics.
- Phase 3 conclusions concern *model architecture and methodology*, not exercise physiology — the simulator encodes a Mentzer-sympathetic progression model by design, so it cannot be used to claim any training philosophy is empirically superior.
- The Kaggle member dataset's perfectly clean experience-level separation suggests partly rule-generated labels, treated as a documented caveat.

## Key techniques

PySpark-style data mining · K-Means / DBSCAN · agglomerative clustering (Ward) · Apriori association rules · LOOCV & repeated stratified CV · logistic regression, random forest, XGBoost-style ensembling · PyTorch LSTM & Transformer encoders · split-by-group evaluation · FastAPI · Streamlit · Google Cloud Run · Cloud Native Buildpacks.
