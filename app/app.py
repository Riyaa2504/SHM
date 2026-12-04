"""Step 8 - Visualization and user interface (report Section 5.4.8, REQ-8).

    python app/app.py              # real results, http://127.0.0.1:5000
    python app/app.py --synthetic  # smoke-test results

Page 1 (/)         : pick a held-out test or upload a CSV -> condition, confidence,
                     top-5 SHAP features, waterfall plot, raw signals, disclaimer.
Page 2 (/insights) : model comparison, metrics, confusion matrix, global SHAP, per-floor chart.
API  POST /api/predict : JSON {test_id} or {features: {...}}, or multipart CSV upload.
"""
import argparse
import base64
import io
import json
import sys
import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw plots without a screen
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from flask import Flask, jsonify, render_template, request  # noqa: E402
from scipy.stats import beta  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.explain import build_explainer, explain_one, waterfall_figure  # noqa: E402
from src.features import extract_test_features  # noqa: E402
from src.narrative import build_narrative  # noqa: E402
from src.preprocessing import fill_missing  # noqa: E402
from src.train import get_xy  # noqa: E402

MIN_SAMPLES = 256          # shortest uploaded signal we accept
plot_lock = threading.Lock()  # matplotlib is not thread-safe

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit
STATE: dict = {}  # filled once at startup by load_state()


# ---------------------------------------------------------------- startup
def load_state(synthetic: bool) -> None:
    """Load model, features, explainer and the raw signals of the held-out tests once."""
    paths = config.output_paths(synthetic)
    if not paths.model.exists():
        sys.exit(f"No trained model at {paths.model}. Run: python run_pipeline.py" + (" --synthetic" if synthetic else ""))
    bundle = joblib.load(paths.model)
    features = pd.read_csv(paths.features_csv).set_index("test_id")
    X_train, _ = get_xy(features.reset_index(), bundle["train_ids"])
    ds = load_dataset(synthetic=synthetic)
    test_set = set(bundle["test_ids"])
    STATE.update(
        paths=paths,
        bundle=bundle,
        features=features,
        explainer=build_explainer(bundle, X_train),
        signals={int(t): ds.signals[i] for i, t in enumerate(ds.test_ids) if int(t) in test_set},
        synthetic=synthetic,
    )


# ---------------------------------------------------------------- plotting helpers
def fig_to_base64(fig: plt.Figure) -> str:
    """Encode a Matplotlib figure as a base64 PNG string for an <img> tag."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def signal_plot(signals: np.ndarray) -> str:
    """Plot the 4 accelerometer channels stacked vertically; return base64 PNG."""
    t = np.arange(signals.shape[0]) / config.FS
    fig, axes = plt.subplots(4, 1, figsize=(8, 5.5), sharex=True)
    for ch, ax in enumerate(axes):
        ax.plot(t, signals[:, ch], lw=0.5)
        ax.set_ylabel(config.CHANNEL_NAMES[ch], fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Raw accelerometer signals")
    fig.tight_layout()
    return fig_to_base64(fig)


def image_file_base64(path: Path) -> str | None:
    """Read a PNG produced by the pipeline and return it as base64 (None if missing)."""
    return base64.b64encode(path.read_bytes()).decode() if path.exists() else None


# ---------------------------------------------------------------- prediction
def predict_features(row: pd.Series, title: str, signals: np.ndarray | None, truth: dict | None = None) -> dict:
    """Predict + explain one feature row and build the JSON response.

    truth: {"state": int, "condition": str} when the real condition is known (held-out tests), else None.
    """
    bundle = STATE["bundle"]
    local = explain_one(bundle, STATE["explainer"], row)
    top = local["table"].head(5)
    with plot_lock:
        waterfall = fig_to_base64(waterfall_figure(local, bundle["feature_names"], title))
        signal_png = signal_plot(signals) if signals is not None else None
    return {
        "condition": local["condition"],
        "confidence": round(local["confidence"], 4),
        "base_value": round(local["base_value"], 4),
        "top_features": [
            {"name": r.feature, "value": float(r.value), "shap": float(r.shap), "direction": r.direction}
            for r in top.itertuples()
        ],
        "explanation": build_narrative(local, truth=truth, lanl_context=not STATE["synthetic"]),
        "waterfall_png": waterfall,
        "signal_png": signal_png,
        "title": title,
        "synthetic": STATE["synthetic"],
    }


def signals_from_csv(file) -> np.ndarray:
    """Read an uploaded CSV of raw signals into an (n_samples, 4) array.

    Uses columns named base, floor1, floor2, floor3 if present, otherwise the
    first four numeric columns in that order. NaN/inf gaps are interpolated (REQ-6).
    """
    df = pd.read_csv(file)
    if set(config.CHANNEL_NAMES) <= set(df.columns):
        df = df[config.CHANNEL_NAMES]
    else:
        df = df.select_dtypes("number").iloc[:, :4]
    if df.shape[1] != 4 or len(df) < MIN_SAMPLES:
        raise ValueError(f"CSV needs 4 numeric columns ({', '.join(config.CHANNEL_NAMES)}) "
                         f"and at least {MIN_SAMPLES} rows; got {df.shape[1]} columns, {len(df)} rows.")
    signals = df.to_numpy(dtype=float)
    if (~np.isfinite(signals)).mean() > 0.05:
        raise ValueError("More than 5% of the uploaded samples are missing or invalid.")
    return np.column_stack([fill_missing(signals[:, ch]) for ch in range(4)])


@app.post("/api/predict")
def api_predict():
    """Predict from a test ID, a ready-made feature dict (REQ-1) or an uploaded CSV."""
    try:
        if "file" in request.files:
            signals = signals_from_csv(request.files["file"])
            row = pd.Series(extract_test_features(signals))
            return jsonify(predict_features(row, f"Uploaded: {request.files['file'].filename}", signals))

        body = request.get_json(silent=True) or {}
        if "features" in body:
            row = pd.Series(body["features"], dtype=float)
            missing = set(STATE["bundle"]["feature_names"]) - set(row.index)
            if missing:
                return jsonify(error=f"missing features: {sorted(missing)[:5]}..."), 400
            return jsonify(predict_features(row, "Submitted feature vector", None))

        test_id = int(body.get("test_id", -1))
        if test_id not in STATE["signals"]:
            return jsonify(error="test_id must be one of the held-out test-set tests"), 400
        row = STATE["features"].loc[test_id]
        state = int(row["state"])
        actual = config.CLASS_NAMES[config.state_to_label(state)]
        title = f"Test {test_id}, true state {state} ({actual})"
        truth = {"state": state, "condition": actual}
        return jsonify(predict_features(row, title, STATE["signals"][test_id], truth))
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        return jsonify(error=str(exc)), 400


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    """Dashboard page."""
    feats = STATE["features"]
    tests = [(t, int(feats.loc[t, "state"]), config.CLASS_NAMES[config.state_to_label(int(feats.loc[t, "state"]))])
             for t in STATE["bundle"]["test_ids"]]
    return render_template("index.html", tests=tests, disclaimer=config.DISCLAIMER,
                           synthetic=STATE["synthetic"], model=STATE["bundle"]["model_name"])


def honest_numbers(metrics: dict | None, comparison: list[dict]) -> dict | None:
    """Numbers that put the held-out scores in context, all read from the saved result files.

    * cv          : cross-validation F1 (mean, std) of the selected model, from model_comparison.csv
    * ci_low/high : 95% Clopper-Pearson interval for the true accuracy given the small test set
    * unseen      : detection rate on damage states the model never saw, overall and per state
    """
    if not metrics:
        return None
    (tn, fp), (fn, tp) = metrics["test_metrics"]["confusion_matrix"]
    n, correct = tn + fp + fn + tp, tn + tp
    ci_low = float(beta.ppf(0.025, correct, n - correct + 1)) if correct > 0 else 0.0
    ci_high = float(beta.ppf(0.975, correct + 1, n - correct)) if correct < n else 1.0

    row = next((r for r in comparison if r["model"] == metrics["model"]), None)
    cv = {"mean": float(row["cv_f1_mean"]), "std": float(row["cv_f1_std"])} if row else None

    check = metrics.get("unseen_damage_check")
    unseen = None
    if check:
        unseen = {
            "overall": float(check["detection_rate_overall"]),
            "trained_on": check["trained_on_states"],
            "tested_on": check["tested_on_states"],
            "per_state": [(int(s), float(r)) for s, r in check["detection_rate_per_state"].items()],
        }
    return {"n_test": n, "ci_low": ci_low, "ci_high": ci_high, "cv": cv, "unseen": unseen}


@app.get("/insights")
def insights():
    """Model insights page built from the files the pipeline saved."""
    paths = STATE["paths"]
    metrics = json.loads(paths.metrics_json.read_text()) if paths.metrics_json.exists() else None
    shap_summary_path = paths.reports / "shap_summary.json"
    shap_summary = json.loads(shap_summary_path.read_text()) if shap_summary_path.exists() else None
    comparison = pd.read_csv(paths.comparison_csv).to_dict(orient="records") if paths.comparison_csv.exists() else []
    images = {name: image_file_base64(paths.figures / f"{name}.png")
              for name in ("model_comparison", "confusion_matrix", "shap_summary_beeswarm",
                           "shap_global_bar", "shap_per_floor")}
    return render_template("insights.html", metrics=metrics, shap_summary=shap_summary, comparison=comparison,
                           honest=honest_numbers(metrics, comparison), images=images,
                           disclaimer=config.DISCLAIMER, synthetic=STATE["synthetic"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="serve synthetic smoke-test results")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    load_state(args.synthetic)
    # 127.0.0.1 = this computer only; the dashboard is never exposed to the network.
    app.run(host="127.0.0.1", port=args.port, debug=False)