"""Step 7 - SHAP explainability (report Sections 5.4.7 and 6.1, REQ-3/4/5, Eq. 5.8).

All SHAP values are in PROBABILITY units for the Damaged class (class 1):
    f(x) = P(Damaged | x) = phi_0 + sum_i phi_i          (Eq. 5.8, additivity)
so a SHAP value of +0.10 means "this feature pushed the damage probability up by 10 points".
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src import config  # noqa: E402
from src.train import get_xy  # noqa: E402

TREE_TYPES = (RandomForestClassifier, GradientBoostingClassifier, DecisionTreeClassifier)
IMPACT_FEATURES = ("kurtosis", "crest_factor", "peak")  # sensitive to bumper impacts
KERNEL_GLOBAL_SAMPLES = 60  # KernelExplainer is slow, so global plots use a subsample


# ---------------------------------------------------------------- building the explainer
def build_explainer(bundle: dict, X_train: pd.DataFrame):
    """Create the SHAP explainer for the saved model.

    Tree models  -> shap.TreeExplainer (exact, fast), 100 training samples as background.
    Other models -> shap.KernelExplainer (model-agnostic), k-means background of 50 points.
    The explainer works on the *scaled* features that the classifier actually sees.
    """
    scaler = bundle["pipeline"].named_steps["scaler"]
    clf = bundle["pipeline"].named_steps["clf"]
    background = scaler.transform(X_train)
    if isinstance(clf, TREE_TYPES):
        return shap.TreeExplainer(
            clf,
            data=shap.sample(background, 100, random_state=config.SEED),
            model_output="probability",
            feature_perturbation="interventional",
        )
    return shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], shap.kmeans(background, 50))


def damaged_class_shap(explainer, X_scaled: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values (n_samples, n_features) and base value phi_0 for the Damaged class.

    Different SHAP versions/models return a list per class, a 3-D array
    (samples, features, classes) or a plain 2-D array; this normalises all three.
    """
    values = explainer.shap_values(X_scaled)
    if isinstance(values, list):      # older SHAP: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:              # newer SHAP: classes on the last axis
        values = values[..., 1]
    base = np.atleast_1d(explainer.expected_value)
    base_value = float(base[1] if len(base) == 2 else base[0])
    return values, base_value


# ---------------------------------------------------------------- local explanation (REQ-3)
def explain_one(bundle: dict, explainer, x_raw: pd.Series) -> dict:
    """Explain one prediction.

    Input : one row of raw (unscaled) features, indexed by feature name.
    Output: dict with prediction, confidence, base value, probability, additivity check
            and a table of features sorted by |SHAP| with their direction.
    """
    names = bundle["feature_names"]
    x_frame = x_raw[names].to_frame().T.astype(float)
    prob = float(bundle["pipeline"].predict_proba(x_frame)[0, 1])
    x_scaled = bundle["pipeline"].named_steps["scaler"].transform(x_frame)
    values, base = damaged_class_shap(explainer, x_scaled)
    values = values[0]

    table = pd.DataFrame({"feature": names, "value": x_frame.values[0], "shap": values})
    table["direction"] = np.where(table["shap"] >= 0, "↑ towards Damaged", "↓ towards Healthy")
    table = table.reindex(table["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    prediction = int(prob >= 0.5)
    reconstructed = base + values.sum()
    return {
        "prediction": prediction,
        "condition": config.CLASS_NAMES[prediction],
        "confidence": prob if prediction == 1 else 1 - prob,
        "probability_damaged": prob,
        "base_value": base,
        "shap_sum": float(values.sum()),
        "additivity_ok": bool(abs(reconstructed - prob) < 1e-3),
        "reconstructed": float(reconstructed),
        "table": table,
        "shap_values": values,
        "feature_values": x_frame.values[0],
    }


def waterfall_figure(local: dict, names: list[str], title: str = "", max_display: int = 12) -> plt.Figure:
    """Build a SHAP waterfall plot for one explained prediction (REQ-5)."""
    explanation = shap.Explanation(
        values=local["shap_values"], base_values=local["base_value"],
        data=np.round(local["feature_values"], 3), feature_names=names,
    )
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.5)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- global explanation (REQ-4)
def per_channel_importance(mean_abs: pd.Series) -> pd.Series:
    """Sum mean |SHAP| over all features of each channel (base, floor1, floor2, floor3)."""
    channel = mean_abs.index.str.split("_").str[0]
    return mean_abs.groupby(channel).sum().reindex(config.CHANNEL_NAMES)


def engineering_validation(mean_abs: pd.Series) -> dict:
    """Milestone M6: does the explanation point to the bumper location (floors 2-3)?

    The result is computed, not assumed; the verdict can be either way.
    """
    channels = per_channel_importance(mean_abs)
    top10 = list(mean_abs.sort_values(ascending=False).index[:10])
    impact_top10 = [f for f in top10 if f.split("_")[0] in ("floor2", "floor3")
                    and f.split("_", 1)[1] in IMPACT_FEATURES]
    top_channel = channels.idxmax()
    agrees = top_channel in ("floor2", "floor3")
    return {
        "per_channel_mean_abs_shap": channels.round(5).to_dict(),
        "top_channel": top_channel,
        "top_channel_is_floor2_or_floor3": bool(agrees),
        "impact_features_floor2_3_in_top10": impact_top10,
        "verdict": (
            f"Most important channel is {top_channel}. "
            + ("This AGREES with the bumper location between floors 2 and 3."
               if agrees else "This does NOT match the bumper location between floors 2 and 3 - discuss why.")
            + f" Impact-sensitive floor2/floor3 features in the global top 10: {impact_top10 or 'none'}."
        ),
    }


def save_global_plots(values: np.ndarray, X_raw: pd.DataFrame, mean_abs: pd.Series,
                      channels: pd.Series, paths, suffix: str) -> None:
    """Beeswarm summary, mean |SHAP| bar chart and per-floor bar chart (REQ-4/5)."""
    shap.summary_plot(values, X_raw, max_display=15, show=False)
    plt.title("SHAP summary (Damaged class)" + suffix)
    plt.tight_layout()
    plt.savefig(paths.figures / "shap_summary_beeswarm.png", dpi=120)
    plt.close("all")

    top = mean_abs.sort_values(ascending=False).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#DD8452")
    ax.set_xlabel("mean |SHAP value| (probability units)")
    ax.set_title("Global feature importance" + suffix)
    fig.tight_layout()
    fig.savefig(paths.figures / "shap_global_bar.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(channels.index, channels.values, color=["#8C8C8C", "#4C72B0", "#C44E52", "#C44E52"])
    ax.set_ylabel("sum of mean |SHAP|")
    ax.set_title("Contribution per sensor location" + suffix)
    fig.tight_layout()
    fig.savefig(paths.figures / "shap_per_floor.png", dpi=120)
    plt.close(fig)


def explain(df: pd.DataFrame, bundle: dict, paths) -> dict:
    """Run step 7 end to end: global plots, engineering check, one local example."""
    suffix = " [SYNTHETIC]" if bundle["synthetic"] else ""
    X_train, _ = get_xy(df, bundle["train_ids"])
    X_test, _ = get_xy(df, bundle["test_ids"])
    explainer = build_explainer(bundle, X_train)
    is_tree = isinstance(explainer, shap.TreeExplainer)
    print(f"Explainer: {type(explainer).__name__} ({'exact' if is_tree else 'approximate'})")

    X_global = X_test if is_tree else X_test.sample(KERNEL_GLOBAL_SAMPLES, random_state=config.SEED)
    scaled = bundle["pipeline"].named_steps["scaler"].transform(X_global)
    values, base = damaged_class_shap(explainer, scaled)
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=bundle["feature_names"])
    mean_abs.sort_values(ascending=False).rename("mean_abs_shap").to_csv(paths.global_shap_csv)

    validation = engineering_validation(mean_abs)
    save_global_plots(values, X_global, mean_abs, per_channel_importance(mean_abs), paths, suffix)
    print("Top 10 global features (mean |SHAP|):")
    for name, v in mean_abs.sort_values(ascending=False).head(10).items():
        print(f"  {name:<28} {v:.4f}")
    print("Per-channel contribution:", validation["per_channel_mean_abs_shap"])
    print("Engineering validation:", validation["verdict"])

    # Additivity check (Eq. 5.8) on the first test sample.
    first_id = bundle["test_ids"][0]
    local = explain_one(bundle, explainer, df.set_index("test_id").loc[first_id])
    print(f"Additivity check on test {first_id}: phi_0 + sum(phi) = {local['base_value']:.4f} + "
          f"{local['shap_sum']:.4f} = {local['reconstructed']:.4f}; model P(Damaged) = "
          f"{local['probability_damaged']:.4f} -> {'OK' if local['additivity_ok'] else 'MISMATCH'}")
    fig = waterfall_figure(local, bundle["feature_names"], f"Test {first_id}{suffix}")
    fig.savefig(paths.figures / f"test_{first_id}_waterfall.png", dpi=120)
    plt.close(fig)

    summary = {
        "synthetic": bundle["synthetic"],
        "explainer": type(explainer).__name__,
        "base_value": base,
        "n_explained": len(X_global),
        "top10_features": mean_abs.sort_values(ascending=False).head(10).round(5).to_dict(),
        "engineering_validation": validation,
        "additivity_check": {"test_id": first_id, "base": local["base_value"], "sum_shap": local["shap_sum"],
                             "model_probability": local["probability_damaged"], "ok": local["additivity_ok"]},
    }
    (paths.reports / "shap_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
