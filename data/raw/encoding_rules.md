# Training Programs Dataset — Encoding Rules & Data Dictionary

Dataset: `training_programs.csv` — 30 historical and modern resistance training programs encoded as comparable numeric features for clustering, association mining, and era classification.

## Provenance

Program parameters (sets, reps, frequency, splits) are factual training prescriptions documented in publicly available books, articles, and interviews by/about each creator. Values are NOT copied text — they are numeric encodings made by the dataset authors. Where a program prescribes a range or varies by trainee level, we encode the **typical intermediate prescription** as a single representative value. All judgment calls are documented below.

## Columns

| Column | Type | Description |
|---|---|---|
| program_name | str | Common name of the program |
| creator | str | Originator or main popularizer |
| era_year | int | Approximate year the program was popularized |
| era_label | str | silver (1940s–50s) / golden (1960s–70s) / HIT (HIT lineage, 1970s–90s) / modern (2005+) |
| philosophy | str | high-volume / HIT / strength-based / evidence-based |
| sessions_per_week | float | Training sessions per week (typical) |
| sets_per_muscle_week | float | Average weekly working sets per major muscle group |
| exercises_per_session | float | Average exercises per session |
| training_split | str | full-body, upper-lower, PPL, bro-split, double-split, etc. |
| intensity_pct_1rm | float | Typical working load as % of 1RM (averaged across the program) |
| proximity_to_failure | int | 0 = to/beyond failure; 1 = ~1 RIR; 2 = ~2–3 RIR; 3 = far from failure (pump style) |
| intensity_techniques | int | Count of prescribed techniques: forced reps, negatives, rest-pause, drop sets, pre-exhaust, supersets-as-intensifier |
| session_duration_min | int | Typical session length in minutes |
| rest_between_sets_s | int | Average prescribed rest between working sets (seconds) |
| rest_days_per_week | float | 7 − sessions_per_week (full rest days) |
| rep_range_low / rep_range_high | int | Typical prescribed working rep range |
| typical_sets_per_ex | float | Working sets per exercise (warm-ups excluded) |

## Key judgment calls

1. **HIT is both an era_label and a philosophy.** The era_label "HIT" marks the Jones→Mentzer→Yates lineage (1970–1995). "Modern HIT Revival" gets era_label = modern but philosophy = HIT — this deliberate overlap is interesting for the classifier (can it separate era from philosophy?).
2. **Working sets only.** Warm-up sets are excluded everywhere. Dorian Yates' Blood & Guts is encoded as ~1.5 sets/exercise reflecting occasional back-off or second working sets.
3. **proximity_to_failure = 0 includes beyond-failure work** (forced reps/negatives), which is separately captured by intensity_techniques. Heavy Duty scores 0 + 4 techniques; Nubret scores 3 + 0 — opposite corners of the effort space.
4. **Averaging across heterogeneous days.** Programs mixing heavy/light days (PHAT, 5/3/1 BBB) are encoded with the across-week average for intensity and reps; the wide rep_range columns preserve the spread.
5. **sets_per_muscle_week for full-body programs** counts direct + ~0.5× indirect work (e.g., rows also hitting biceps), rounded to keep the encoding simple.
6. **era_year is "popularized," not "invented"** (e.g., GVT existed earlier in German weightlifting; 1996 reflects Poliquin's popularization).

## Known limitations

- n = 30 is small; suitable for unsupervised exploration and careful cross-validated classification (LOOCV recommended), not for deep models.
- Single-row-per-program loses within-program periodization detail.
- Encodings are author judgments; an inter-rater check (re-encoding 5 programs independently) is a recommended robustness step.
