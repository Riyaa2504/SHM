# Explainable AI-Based Structural Health Monitoring System

B.Tech major project demo. It classifies the condition of the LANL three-story frame structure as
**Healthy** or **Damaged** from accelerometer data, gives a confidence score, explains every
prediction with **SHAP**, and shows the result on a Flask dashboard.

> Decision-support output only — must be validated by a qualified structural engineer.

## 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ (built and tested with 3.11).

## 2. Dataset

LANL three-story frame structure data (Figueiredo et al., 2009), from the Los Alamos National
Laboratory Engineering Institute SHMTools data sets.

> E. Figueiredo, G. Park, J. Figueiras, C. Farrar, K. Worden, *Structural Health Monitoring Algorithm
> Comparisons Using Standard Data Sets*, LANL Report LA-14393, 2009.

Download the `.mat` file (`data3SS.mat` / `data3SS2009.mat`) and copy it into `data/raw/`.
The raw data is gitignored. The code never downloads or invents data.

**What the file actually contains** (from `python src/inspect_data.py`):

| Variable | Shape | dtype | Meaning |
|---|---|---|---|
| `dataset` | (8192, 5, 170) | float32 | 8192 samples × 5 channels × 170 tests |
| `states` | (1, 170) | float32 | state 1–17 of each test, 10 tests per state, in order (tests 1–10 = state 1, …) |

This is the SHMTools version of the data: **170 tests (10 per state), not 850**, so valid test IDs are 1–170.
Channel 1 is the force transducer (RMS ≈ 19.6 vs ≈ 0.5 for the others) and is dropped; channels 2–5 are
the base, floor 1, floor 2 and floor 3 accelerometers. Sampling rate 320 Hz. No NaN/inf values or duplicate tests were found.
States 1–9 → Healthy (90 tests), states 10–17 → Damaged (80 tests).

## 3. Run

```bash
python src/inspect_data.py     # step 0: print keys, shapes, dtypes, label counts
python run_pipeline.py         # steps 1-7: load, clean, features, train, evaluate, explain
python demo.py --random        # viva demo for one random held-out test (or --test-id 111; IDs 1-170)
python app/app.py              # dashboard at http://127.0.0.1:5000
pytest                         # unit checks
```

Then open `notebooks/01_exploration_and_results.ipynb` for EDA, per-state signal plots, features,
model comparison and SHAP plots.

`--synthetic` (on `run_pipeline.py`, `demo.py` and `app/app.py`) runs the code on generated fake
signals to check that it works without the real file. Its outputs go to `synthetic_outputs/` and are
labelled SYNTHETIC everywhere. **Never report synthetic numbers.**

## 4. Project structure

```
data/raw/              LANL .mat file (gitignored)
data/processed/        features.csv (one row per test, 60 features)
models/                model.joblib (pipeline + feature names + metadata)
reports/               metrics.json, model_comparison.csv, global_shap_importance.csv, shap_summary.json
reports/figures/       confusion matrix, model comparison, SHAP beeswarm/bar/per-floor, waterfalls
notebooks/             01_exploration_and_results.ipynb
src/config.py          paths, fs = 320 Hz, channel names, state -> label map, seed
src/inspect_data.py    step 0: inspect the .mat file
src/data_loader.py     step 1: the only dataset-specific module
src/preprocessing.py   step 2: missing values, duplicates, DC offset
src/features.py        step 3: time + frequency features
src/train.py           steps 4-5: split, 5-fold CV of 6 models, selection, save
src/evaluate.py        step 6: metrics, confusion matrix, leakage and unseen-state checks
src/explain.py         step 7: SHAP global + local explanations, engineering validation
app/                   step 8: Flask dashboard + /api/predict
demo.py                command-line viva demo
run_pipeline.py        runs steps 1-7 in order
tests/                 pytest checks
```

## 5. How this maps to the report

| Step (Section) | Module | Requirements |
|---|---|---|
| 5.4.1 Sensor data acquisition | `src/data_loader.py`, `src/inspect_data.py` | — |
| 5.4.2 Data preprocessing | `src/preprocessing.py` (+ `StandardScaler` in the pipeline) | REQ-6 |
| 5.4.3 Feature extraction (Eqs. 5.1–5.3) | `src/features.py` | REQ-7 |
| 5.4.4 Dataset preparation | `src/train.py` → `split_by_test` | — |
| 5.4.5 Model training | `src/train.py` | REQ-1 |
| 5.4.6 Model evaluation (Eqs. 5.4–5.7) | `src/evaluate.py` | REQ-2 |
| 5.4.7 SHAP explainability (Eq. 5.8) | `src/explain.py` | REQ-3, REQ-4, REQ-5 |
| 5.4.8 Visualization and UI | `app/`, `demo.py` | REQ-1, REQ-2, REQ-8 |

* **REQ-1** — the model input is the 60-feature vector; `/api/predict` also accepts `{"features": {...}}` directly.
* **REQ-2** — `Healthy`/`Damaged` + confidence (probability of the predicted class).
* **REQ-3** — `explain_one()` returns φ₀, P(Damaged) and every feature's SHAP value and direction.
* **REQ-4** — mean |SHAP| over the test set (`global_shap_importance.csv`, bar + beeswarm plots).
* **REQ-5** — bar chart, beeswarm summary plot, waterfall plot.
* **REQ-6** — NaN/inf interpolation, drop of mostly-invalid and duplicate tests, logged.
* **REQ-7** — mean, RMS, std (Eqs. 5.1–5.3), peak, peak-to-peak, crest factor, skewness, kurtosis,
  dominant frequency, spectral centroid, spectral energy and 4 band energies per channel.
* **REQ-8** — dashboard shows condition badge, confidence, top-5 features, waterfall, raw signals, disclaimer.

Design decisions worth knowing for the viva:

* **One sample per test, no leakage.** The 70/30 split is done on test IDs, stratified by state, with seed 42.
  `evaluate.py` re-checks that no test ID or identical feature row is shared between the two sets.
* **Scaler inside the pipeline**, so it is fitted on training data only.
* **Model selection** by 5-fold CV F1 on the training set; a tree model (Random Forest / Gradient Boosting)
  is preferred if within 0.01 of the best, because SHAP `TreeExplainer` is exact and fast.
* **SHAP output space.** All SHAP values are probabilities for the Damaged class, so
  φ₀ + Σφᵢ = P(Damaged) (Eq. 5.8) and the check is printed for every explanation.
* **Harder test.** Training on states 1–14 and predicting the never-seen damaged states 15–17.

## 6. Why SHAP

SHAP (SHapley Additive exPlanations) is **model-agnostic**: `KernelExplainer` can explain any
classifier, so the same explanation method works for all six candidate models. For tree ensembles,
`TreeExplainer` computes SHAP values **exactly and fast**, which is why a tree model is preferred when
its accuracy is comparable. SHAP gives both **local** explanations (why *this* test was flagged) and
**global** explanations (which features matter across the whole test set) from one consistent quantity.
Each value has a **sign and a magnitude**: it says whether a feature pushes the prediction towards
Damaged or Healthy, and by how much. The values are grounded in cooperative game theory: they are the
**Shapley values** of the prediction, the only attribution satisfying efficiency, symmetry, dummy
and additivity, so the contributions **add up exactly** to the model output (φ₀ + Σφᵢ = f(x)).
SHAP has been applied to structural health monitoring by Movsessian et al. (2022) to interpret
damage-detection models, which is the approach followed here.

## 7. Final results

All numbers below come from `python run_pipeline.py` on `data3SS.mat` (log: `reports/pipeline_log.txt`; files: `reports/metrics.json`, `reports/model_comparison.csv`, `reports/global_shap_importance.csv`, `reports/shap_summary.json`).

Split: 119 training tests / 51 held-out tests (stratified by state, seed 42).

**Model comparison** (5-fold stratified CV F1 on the training set):

| Model | CV F1 (mean ± std) |
|---|---|
| ANN (MLP) | 0.9151 ± 0.0474 |
| Random Forest **(selected)** | 0.9054 ± 0.0500 |
| Logistic Regression | 0.9011 ± 0.0760 |
| Gradient Boosting | 0.8835 ± 0.0850 |
| Decision Tree | 0.8450 ± 0.0891 |
| SVM | 0.8338 ± 0.0964 |

**Selected model: Random Forest.** ANN (MLP) has the highest CV F1 (0.9151), but Random Forest is only 0.0097 behind (<= 0.01). Choosing Random Forest because SHAP TreeExplainer gives exact, fast explanations for tree models.

**Held-out test set** (Damaged = positive class):

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Confusion matrix: TN = 27, FP = 0, FN = 0, TP = 24. Leakage check: 0 shared test IDs, 0 shared feature rows.

**Harder check: unseen damage states.** Trained on states 1–14 and tested on states 15–17: detection rate 0.333 overall (state 15: 0.00, state 16: 0.00, state 17: 1.00). The perfect score on the random split does **not** carry over to damage states the model has never seen.

**Top 10 global features** (mean |SHAP|, probability units, 51 test samples, TreeExplainer):

| # | Feature | mean \|SHAP\| |
|---|---|---|
| 1 | `floor2_skewness` | 0.0787 |
| 2 | `floor3_skewness` | 0.0707 |
| 3 | `floor3_crest_factor` | 0.0366 |
| 4 | `floor1_energy_25_50Hz` | 0.0312 |
| 5 | `floor3_energy_75_160Hz` | 0.0308 |
| 6 | `floor3_peak` | 0.0305 |
| 7 | `floor2_energy_75_160Hz` | 0.0276 |
| 8 | `floor3_kurtosis` | 0.0124 |
| 9 | `floor3_energy_0_25Hz` | 0.0112 |
| 10 | `floor1_spectral_energy` | 0.0088 |

**Engineering validation (M6).** Sum of mean |SHAP| per sensor: base 0.0369, floor1 0.0912, floor2 0.1474, floor3 0.2180. Most important channel is floor3. This AGREES with the bumper location between floors 2 and 3. Impact-sensitive floor2/floor3 features in the global top 10: ['floor3_crest_factor', 'floor3_peak', 'floor3_kurtosis'].

**Additivity (Eq. 5.8)** on test 4: φ₀ + Σφ = 0.4516 + (-0.2416) = 0.2100; model P(Damaged) = 0.2100.
