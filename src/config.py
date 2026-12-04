"""Central configuration: paths, sampling rate, channel names, labels, random seed.

Everything dataset-specific that other modules need lives here or in
`data_loader.py`, so the rest of the pipeline can be reused for another dataset.
"""
from pathlib import Path
from types import SimpleNamespace

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

# ---------------------------------------------------------------- dataset facts (LANL 3-story frame)
FS = 320.0  # sampling frequency in Hz
# Column order inside the .mat array: 0 = force transducer, 1..4 = accelerometers.
ACCEL_CHANNEL_INDICES = [1, 2, 3, 4]
CHANNEL_NAMES = ["base", "floor1", "floor2", "floor3"]

HEALTHY_STATES = list(range(1, 10))   # states 1-9: undamaged (incl. mass/stiffness variability)
DAMAGED_STATES = list(range(10, 18))  # states 10-17: bumper between floors 2 and 3
CLASS_NAMES = {0: "Healthy", 1: "Damaged"}

# Frequency bands (Hz) for band-energy features. Nyquist = FS / 2 = 160 Hz.
FREQ_BANDS = [(0, 25), (25, 50), (50, 75), (75, 160)]
WELCH_NPERSEG = 1024  # Welch segment length -> 0.3125 Hz resolution

# ---------------------------------------------------------------- reproducibility
SEED = 42
TEST_SIZE = 0.30
CV_FOLDS = 5
TREE_PREFERENCE_MARGIN = 0.01  # prefer a tree model if within 1% CV-F1 of the best

DISCLAIMER = "Decision-support output only — must be validated by a qualified structural engineer."


def state_to_label(state: int) -> int:
    """Map an original LANL state number (1-17) to the binary label 0=Healthy, 1=Damaged."""
    return 0 if state in HEALTHY_STATES else 1


def output_paths(synthetic: bool = False) -> SimpleNamespace:
    """Return all output file locations.

    Synthetic smoke-test runs write to a separate `synthetic_outputs/` folder so
    their numbers can never be mixed up with real results.
    """
    base = ROOT / "synthetic_outputs" if synthetic else ROOT
    processed = base / "data" / "processed"
    models = base / "models"
    reports = base / "reports"
    figures = reports / "figures"
    for folder in (processed, models, figures):
        folder.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        synthetic=synthetic,
        processed=processed,
        features_csv=processed / "features.csv",
        model=models / "model.joblib",
        reports=reports,
        figures=figures,
        metrics_json=reports / "metrics.json",
        comparison_csv=reports / "model_comparison.csv",
        global_shap_csv=reports / "global_shap_importance.csv",
    )
