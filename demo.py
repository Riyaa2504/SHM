"""Viva demo: explain one test end to end in the terminal.

    python demo.py --test-id 111
    python demo.py --random
    python demo.py --random --synthetic   # smoke test only

Loads the test's raw signals -> preprocesses -> extracts features ->
loads the trained model -> predicts -> computes SHAP -> prints the explanation.
"""
import argparse
import random
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_dataset
from src.explain import build_explainer, explain_one, waterfall_figure
from src.features import build_feature_table
from src.narrative import build_narrative
from src.preprocessing import clean_dataset
from src.train import get_xy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--test-id", type=int, help="1-based test number in the LANL file")
    group.add_argument("--random", action="store_true", help="pick a random test from the held-out test set")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic smoke-test outputs")
    args = parser.parse_args()
    paths = config.output_paths(args.synthetic)

    if not paths.model.exists():
        sys.exit(f"No trained model at {paths.model}. Run: python run_pipeline.py"
                 + (" --synthetic" if args.synthetic else ""))
    bundle = joblib.load(paths.model)
    test_id = random.choice(bundle["test_ids"]) if args.random else args.test_id

    # 1-3: raw signals of this one test -> cleaned -> features
    ds = load_dataset(synthetic=args.synthetic)
    if test_id not in ds.test_ids:
        sys.exit(f"Test {test_id} does not exist (valid: 1-{ds.test_ids.max()}).")
    one = np.flatnonzero(ds.test_ids == test_id)
    ds.signals, ds.states, ds.labels, ds.test_ids = ds.signals[one], ds.states[one], ds.labels[one], ds.test_ids[one]
    ds, _ = clean_dataset(ds)
    row = build_feature_table(ds).iloc[0]

    # 4-7: model + SHAP (background = the training features saved by the pipeline)
    X_train, _ = get_xy(pd.read_csv(paths.features_csv), bundle["train_ids"])
    local = explain_one(bundle, build_explainer(bundle, X_train), row)

    state = int(row["state"])
    split = "held-out test set" if test_id in bundle["test_ids"] else "TRAINING set (model has seen it)"
    tag = "  [SYNTHETIC DATA]" if args.synthetic else ""
    print(f"\nTest {test_id} | True state: {state} ({config.CLASS_NAMES[config.state_to_label(state)]}) | {split}{tag}")
    print(f"Prediction: {local['condition'].upper()} (confidence {local['confidence']:.1%})")
    print(f"Base value: {local['base_value']:.2f}")
    print("Top contributing features:")
    for _, r in local["table"].head(5).iterrows():
        print(f"  {r['feature']:<26} = {r['value']:<10.4g} SHAP {r['shap']:+.3f}  {r['direction']}")
    actual = config.CLASS_NAMES[config.state_to_label(state)]
    why = build_narrative(local, truth={"state": state, "condition": actual}, lanl_context=not args.synthetic)
    print(f"\nThe engineer asks: {why['question']}")
    print(f"{why['drivers_title']}:")
    for d in why["drivers"]:
        print(f"  {d['feature']:<26} {d['shap']:+.3f}  ({d['meaning']})")
    print("What does this tell us?")
    for line in why["summary"]:
        print(f"  {line}")
    if why["counter"]:
        print(f"  {why['counter']}")
    print(f"  {why['certainty']}\n")
    mark = "✓" if local["additivity_ok"] else "✗ (mismatch!)"
    print(f"Additivity check: base + Σφ = {local['reconstructed']:.3f} "
          f"vs model P(Damaged) = {local['probability_damaged']:.3f} {mark}")

    out = paths.figures / f"test_{test_id}_waterfall.png"
    fig = waterfall_figure(local, bundle["feature_names"], f"Test {test_id}, true state {state}{tag}")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Waterfall plot saved: {out.relative_to(config.ROOT)}")
    print(f"\n{config.DISCLAIMER}")


if __name__ == "__main__":
    main()