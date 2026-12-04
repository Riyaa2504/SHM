"""Step 3 - Feature extraction (report Section 5.4.3, REQ-7, Eqs. 5.1-5.3).

For each accelerometer channel we compute 15 features, named
`<channel>_<feature>` (e.g. `floor3_kurtosis`), giving 60 features per test.

Eqs. 5.1-5.3 (mean, RMS, standard deviation) are computed on the cleaned raw
signal, exactly as written in the report. All other features are computed on
the DC-removed signal.
"""
import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy import stats

from src import config
from src.data_loader import SHMDataset
from src.preprocessing import remove_dc_offset


# ---------------------------------------------------------------- report equations
def mean_value(x: np.ndarray) -> float:
    """Eq. 5.1: mean  x_bar = (1/N) * sum(x_i)."""
    return float(np.sum(x) / len(x))


def rms_value(x: np.ndarray) -> float:
    """Eq. 5.2: RMS = sqrt( (1/N) * sum(x_i^2) )."""
    return float(np.sqrt(np.sum(x**2) / len(x)))


def std_value(x: np.ndarray) -> float:
    """Eq. 5.3: standard deviation  sigma = sqrt( (1/N) * sum((x_i - x_bar)^2) )."""
    x_bar = mean_value(x)
    return float(np.sqrt(np.sum((x - x_bar) ** 2) / len(x)))


# ---------------------------------------------------------------- feature groups
def time_domain_features(x: np.ndarray) -> dict[str, float]:
    """Statistical features of one raw channel signal x (1-D)."""
    xc = remove_dc_offset(x)
    peak = float(np.max(np.abs(xc)))
    sigma = std_value(x)
    return {
        "mean": mean_value(x),
        "rms": rms_value(x),
        "std": sigma,
        "peak": peak,
        "peak_to_peak": float(np.max(xc) - np.min(xc)),
        # Crest factor = peak / RMS of the zero-mean signal; high values mean spiky (impact) signals.
        "crest_factor": peak / sigma if sigma > 0 else 0.0,
        "skewness": float(stats.skew(xc)),
        # Pearson kurtosis (normal distribution = 3); impacts make the tails heavy -> large kurtosis.
        "kurtosis": float(stats.kurtosis(xc, fisher=False)),
    }


def frequency_domain_features(x: np.ndarray, fs: float = config.FS) -> dict[str, float]:
    """Spectral features from the Welch power spectral density of one channel."""
    freqs, psd = sps.welch(remove_dc_offset(x), fs=fs, nperseg=min(config.WELCH_NPERSEG, len(x)))
    total = float(np.trapezoid(psd, freqs))
    feats = {
        "dominant_freq": float(freqs[np.argmax(psd)]),
        "spectral_centroid": float(np.sum(freqs * psd) / np.sum(psd)) if psd.sum() > 0 else 0.0,
        "spectral_energy": total,
    }
    for lo, hi in config.FREQ_BANDS:
        in_band = (freqs >= lo) & (freqs <= hi)
        feats[f"energy_{lo}_{hi}Hz"] = float(np.trapezoid(psd[in_band], freqs[in_band]))
    return feats


def extract_test_features(test_signals: np.ndarray) -> dict[str, float]:
    """All features for one test.

    Input : array (n_samples, 4) with columns base, floor1, floor2, floor3.
    Output: dict {"<channel>_<feature>": value}.
    """
    row: dict[str, float] = {}
    for ch, name in enumerate(config.CHANNEL_NAMES):
        x = test_signals[:, ch]
        for feat, value in {**time_domain_features(x), **frequency_domain_features(x)}.items():
            row[f"{name}_{feat}"] = value
    return row


def build_feature_table(ds: SHMDataset) -> pd.DataFrame:
    """One row per test: test_id, state, label, then all 60 features."""
    rows = []
    for i in range(len(ds.test_ids)):
        meta = {"test_id": int(ds.test_ids[i]), "state": int(ds.states[i]), "label": int(ds.labels[i])}
        rows.append({**meta, **extract_test_features(ds.signals[i])})
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Names of the feature columns (everything except the id/label columns)."""
    return [c for c in df.columns if c not in ("test_id", "state", "label")]
