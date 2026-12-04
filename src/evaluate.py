"""Step 6 - Model evaluation (report Section 5.4.6, Eqs. 5.4-5.7).

Accuracy  (Eq. 5.4) = (TP + TN) / (TP + TN + FP + FN)
Precision (Eq. 5.5) = TP / (TP + FP)
Recall    (Eq. 5.6) = TP / (TP + FN)
F1-score  (Eq. 5.7) = 2 * Precision * Recall / (Precision + Recall)
"Positive" = Damaged (label 1).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score  # noqa: E402

from src import config  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.train import get_xy  # noqa: E402


def classification_metrics(y_true, y_pred) -> dict:
    """Eqs. 5.4-5.7 plus the confusion matrix [[TN, FP], [FN, TP]]."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def leakage_check(df: pd.DataFrame, bundle: dict) -> dict:
    """Confirm no test ID and no identical feature row is shared between train and test."""
    train_ids, test_ids = set(bundle["train_ids"]), set(bundle["test_ids"])
    cols = feature_columns(df)
    train_rows = set(map(tuple, df[df.test_id.isin(train_ids)][cols].round(10).values))
    test_rows = set(map(tuple, df[df.test_id.isin(test_ids)][cols].round(10).values))
    return {
        "shared_test_ids": len(train_ids & test_ids),
        "shared_feature_rows": len(train_rows & test_rows),
    }


def unseen_damage_check(df: pd.DataFrame, bundle: dict) -> dict:
    """Harder test: train on states 1-14, then predict the never-seen damaged states 15-17.

    All test samples are Damaged, so the detection rate (= recall) is the meaningful number.
    """
    train_part = df[df.state <= 14]
    test_part = df[df.state >= 15]
    cols = bundle["feature_names"]
    model = clone(bundle["pipeline"]).fit(train_part[cols], train_part["label"])
    pred = model.predict(test_part[cols])
    per_state = {
        int(s): float((pred[test_part.state.values == s] == 1).mean()) for s in sorted(test_part.state.unique())
    }
    return {"trained_on_states": "1-14", "tested_on_states": "15-17",
            "detection_rate_overall": float((pred == 1).mean()), "detection_rate_per_state": per_state}


def plot_confusion_matrix(cm: list, path, title_suffix: str = "") -> None:
    """Save a labelled confusion-matrix heatmap."""
    labels = [config.CLASS_NAMES[0], config.CLASS_NAMES[1]]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)" + title_suffix)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame, path, title_suffix: str = "") -> None:
    """Save a horizontal bar chart of CV F1 (mean +/- std) for every model."""
    data = comparison.sort_values("cv_f1_mean")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(data["model"], data["cv_f1_mean"], xerr=data["cv_f1_std"], color="#4C72B0", capsize=3)
    ax.set_xlabel("5-fold CV F1-score (train set)")
    ax.set_xlim(max(0, data["cv_f1_mean"].min() - 0.1), 1.0)
    ax.set_title("Model comparison" + title_suffix)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(df: pd.DataFrame, bundle: dict, paths) -> dict:
    """Run step 6 end to end and save metrics.json, model_comparison.csv and figures."""
    suffix = " [SYNTHETIC]" if bundle["synthetic"] else ""
    X_test, y_test = get_xy(df, bundle["test_ids"])
    metrics = classification_metrics(y_test, bundle["pipeline"].predict(X_test))

    print(f"Test-set metrics for {bundle['model_name']}{suffix}:")
    for k in ("accuracy", "precision", "recall", "f1"):
        print(f"  {k:<9} = {metrics[k]:.4f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}")

    leaks = leakage_check(df, bundle)
    print(f"Leakage check: {leaks}")
    if metrics["accuracy"] == 1.0:
        print("  WARNING: 100% test accuracy. Re-verified above: "
              + ("no shared tests or feature rows, so the split is clean; the classes are simply well "
                 "separated by these features." if not any(leaks.values()) else "LEAKAGE FOUND - investigate!"))

    unseen = unseen_damage_check(df, bundle)
    print(f"Unseen-damage check (train states 1-14, test 15-17): detection rate "
          f"{unseen['detection_rate_overall']:.3f}, per state {unseen['detection_rate_per_state']}")

    comparison = pd.DataFrame(bundle["cv_results"])
    comparison.to_csv(paths.comparison_csv, index=False)
    plot_confusion_matrix(metrics["confusion_matrix"], paths.figures / "confusion_matrix.png", suffix)
    plot_model_comparison(comparison, paths.figures / "model_comparison.png", suffix)

    result = {
        "synthetic": bundle["synthetic"],
        "model": bundle["model_name"],
        "selection_reason": bundle["selection_reason"],
        "n_train": len(bundle["train_ids"]),
        "n_test": len(bundle["test_ids"]),
        "test_metrics": metrics,
        "leakage_check": leaks,
        "unseen_damage_check": unseen,
    }
    paths.metrics_json.write_text(json.dumps(result, indent=2))
    print(f"Saved {paths.metrics_json}, {paths.comparison_csv} and figures in {paths.figures}")
    return result
