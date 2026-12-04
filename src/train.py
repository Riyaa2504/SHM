"""Steps 4-5 - Dataset preparation and model training (report Sections 5.4.4-5.4.5).

* 70/30 train/test split, stratified by state, one sample per test (no leakage).
* 5-fold stratified CV F1 for six candidate models (report Section 5.2).
* Selects the final model and saves it with joblib.
"""
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import feature_columns

TREE_MODELS = ("Random Forest", "Gradient Boosting")


def candidate_models() -> dict[str, Pipeline]:
    """The six algorithms from report Section 5.2, each behind a StandardScaler."""
    s = config.SEED
    classifiers = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1),
        "SVM": SVC(kernel="rbf", probability=True, random_state=s),
        "Decision Tree": DecisionTreeClassifier(random_state=s),
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=s),
        "Gradient Boosting": GradientBoostingClassifier(random_state=s),
        "ANN (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=s),
    }
    return {name: Pipeline([("scaler", StandardScaler()), ("clf", clf)]) for name, clf in classifiers.items()}


def split_by_test(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """70/30 split of test IDs, stratified by state so every state appears in both sets.

    Each test is exactly one row, so no test can appear in both sets.
    Returns (train_ids, test_ids).
    """
    train_ids, test_ids = train_test_split(
        df["test_id"].values, test_size=config.TEST_SIZE, stratify=df["state"], random_state=config.SEED
    )
    return np.sort(train_ids), np.sort(test_ids)


def get_xy(df: pd.DataFrame, ids: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
    """Feature matrix X and binary label y for the given test IDs."""
    part = df[df["test_id"].isin(ids)]
    return part[feature_columns(df)], part["label"]


def print_class_balance(name: str, y: pd.Series) -> None:
    """Print how many Healthy and Damaged samples a split contains."""
    counts = y.value_counts().sort_index()
    text = ", ".join(f"{config.CLASS_NAMES[k]}={v}" for k, v in counts.items())
    print(f"  {name:<5} n={len(y):<4} {text}")


def cross_validate_all(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """5-fold stratified CV F1 (mean, std) for every candidate model."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
        rows.append({"model": name, "cv_f1_mean": scores.mean(), "cv_f1_std": scores.std()})
        print(f"  {name:<20} F1 = {scores.mean():.4f} ± {scores.std():.4f}")
    return pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)


def select_model(cv_results: pd.DataFrame) -> tuple[str, str]:
    """Pick the best CV-F1 model, preferring a tree model if it is within 1% of the best.

    Returns (model name, printed reasoning).
    """
    best = cv_results.iloc[0]
    trees = cv_results[cv_results["model"].isin(TREE_MODELS)]
    best_tree = trees.iloc[0]
    if best["model"] in TREE_MODELS:
        reason = f"{best['model']} has the highest CV F1 ({best['cv_f1_mean']:.4f}) and is tree-based."
        return best["model"], reason
    gap = best["cv_f1_mean"] - best_tree["cv_f1_mean"]
    if gap <= config.TREE_PREFERENCE_MARGIN:
        reason = (
            f"{best['model']} has the highest CV F1 ({best['cv_f1_mean']:.4f}), but {best_tree['model']} "
            f"is only {gap:.4f} behind (<= {config.TREE_PREFERENCE_MARGIN}). Choosing {best_tree['model']} "
            "because SHAP TreeExplainer gives exact, fast explanations for tree models."
        )
        return best_tree["model"], reason
    reason = (
        f"{best['model']} has the highest CV F1 ({best['cv_f1_mean']:.4f}); the best tree model "
        f"({best_tree['model']}) is {gap:.4f} behind, more than the {config.TREE_PREFERENCE_MARGIN} margin. "
        "Keeping the best model; SHAP will use the slower, approximate KernelExplainer."
    )
    return best["model"], reason


def train(df: pd.DataFrame, paths) -> dict:
    """Run steps 4-5 end to end and save the model bundle. Returns the bundle dict."""
    train_ids, test_ids = split_by_test(df)
    X_train, y_train = get_xy(df, train_ids)
    X_test, y_test = get_xy(df, test_ids)
    assert not set(train_ids) & set(test_ids), "a test appears in both train and test sets"
    print("Class balance:")
    print_class_balance("all", df["label"])
    print_class_balance("train", y_train)
    print_class_balance("test", y_test)

    print(f"\n{config.CV_FOLDS}-fold stratified cross-validation on the training set:")
    cv_results = cross_validate_all(X_train, y_train)
    name, reason = select_model(cv_results)
    print(f"\nSelected model: {name}\n  Reason: {reason}")

    pipeline = candidate_models()[name].fit(X_train, y_train)
    bundle = {
        "pipeline": pipeline,
        "model_name": name,
        "selection_reason": reason,
        "feature_names": list(X_train.columns),
        "cv_results": cv_results.to_dict(orient="records"),
        "train_ids": train_ids.tolist(),
        "test_ids": test_ids.tolist(),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "synthetic": paths.synthetic,
    }
    joblib.dump(bundle, paths.model)
    print(f"Saved model bundle: {paths.model}")
    return bundle
