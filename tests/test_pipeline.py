"""Small checks that fail if the core logic breaks. Run: pytest"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import load_dataset, make_synthetic_dataset
from src.explain import build_explainer, explain_one
from src.features import extract_test_features, frequency_domain_features, mean_value, rms_value, std_value
from src.preprocessing import clean_dataset, fill_missing
from src.train import candidate_models

FS = config.FS
T = np.arange(8192) / FS


def test_rms_of_sine_is_amplitude_over_root2():
    x = 3.0 * np.sin(2 * np.pi * 20 * T)
    assert rms_value(x) == pytest.approx(3.0 / np.sqrt(2), rel=1e-3)


def test_mean_and_std_match_numpy():
    x = np.random.default_rng(0).normal(5, 2, 5000)
    assert mean_value(x) == pytest.approx(np.mean(x))
    assert std_value(x) == pytest.approx(np.std(x))


def test_dominant_frequency_of_sine():
    feats = frequency_domain_features(np.sin(2 * np.pi * 30 * T))
    assert feats["dominant_freq"] == pytest.approx(30, abs=0.5)
    assert feats["energy_25_50Hz"] > 0.95 * feats["spectral_energy"]


def test_feature_names_and_count():
    feats = extract_test_features(np.random.default_rng(0).normal(size=(2048, 4)))
    assert len(feats) == 4 * 15
    assert "floor3_kurtosis" in feats and "base_rms" in feats


def test_fill_missing_interpolates():
    assert fill_missing(np.array([0.0, np.nan, 2.0])).tolist() == [0.0, 1.0, 2.0]


def test_clean_dataset_drops_duplicates():
    ds = make_synthetic_dataset(tests_per_state=2, n_samples=512)
    ds.signals[1] = ds.signals[0]
    cleaned, log = clean_dataset(ds)
    assert len(cleaned.test_ids) == len(ds.test_ids) - 1
    assert any("duplicate" in line for line in log)


def test_synthetic_loader_shapes_and_labels():
    ds = make_synthetic_dataset(tests_per_state=2, n_samples=512)
    assert ds.signals.shape == (34, 512, 4)
    assert set(ds.labels[ds.states <= 9]) == {0} and set(ds.labels[ds.states >= 10]) == {1}


def test_real_loader_shapes():
    if not list(config.RAW_DIR.glob("*.mat")):
        pytest.skip("real LANL .mat file not in data/raw/")
    ds = load_dataset()
    assert ds.signals.ndim == 3 and ds.signals.shape[2] == 4
    assert len(ds.states) == ds.signals.shape[0]
    assert set(np.unique(ds.states)) <= set(range(1, 18))


@pytest.mark.parametrize("model_name", ["Random Forest", "Logistic Regression"])
def test_shap_additivity(model_name):
    """phi_0 + sum(phi) must equal the model's P(Damaged) (report Eq. 5.8)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] + 0.5 * X["f1"] > 0).astype(int)
    bundle = {"pipeline": candidate_models()[model_name].fit(X, y), "feature_names": list(X.columns)}
    local = explain_one(bundle, build_explainer(bundle, X), X.iloc[0])
    assert local["additivity_ok"], (local["reconstructed"], local["probability_damaged"])
