"""Run steps 1-7 of the methodology (report Section 5.5) in order.

    python run_pipeline.py              # real LANL data in data/raw/
    python run_pipeline.py --synthetic  # smoke test only, outputs go to synthetic_outputs/
"""
import argparse
import time

from src import config
from src.data_loader import load_dataset
from src.evaluate import evaluate
from src.explain import explain
from src.features import build_feature_table
from src.preprocessing import clean_dataset
from src.train import train


def banner(text: str) -> None:
    """Print a visible section header."""
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use fake data (smoke test only)")
    args = parser.parse_args()
    paths = config.output_paths(args.synthetic)
    start = time.time()
    if args.synthetic:
        print("*** SYNTHETIC DATA: for testing the code only. Do NOT report these numbers. ***")

    banner("Step 1 - Sensor data acquisition")
    ds = load_dataset(synthetic=args.synthetic)
    print(f"signals {ds.signals.shape} (tests, samples, channels {config.CHANNEL_NAMES}); "
          f"{len(set(ds.states))} states; Healthy={int((ds.labels == 0).sum())}, Damaged={int(ds.labels.sum())}")

    banner("Step 2 - Preprocessing (REQ-6)")
    ds, log = clean_dataset(ds)
    print("\n".join(log))

    banner("Step 3 - Feature extraction (REQ-7)")
    df = build_feature_table(ds)
    df.to_csv(paths.features_csv, index=False)
    print(f"{len(df)} tests x {df.shape[1] - 3} features -> {paths.features_csv}")

    banner("Steps 4-5 - Dataset preparation and model training")
    bundle = train(df, paths)

    banner("Step 6 - Evaluation")
    evaluate(df, bundle, paths)

    banner("Step 7 - SHAP explainability")
    explain(df, bundle, paths)

    print(f"\nDone in {time.time() - start:.0f} s.")
    if args.synthetic:
        print("*** Reminder: SYNTHETIC results. Not for the report. ***")


if __name__ == "__main__":
    main()
