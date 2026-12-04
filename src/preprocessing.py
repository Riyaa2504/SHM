"""Step 2 - Data preprocessing (report Section 5.4.2, REQ-6).

* fills short gaps of NaN/inf by linear interpolation,
* drops tests that are mostly invalid or exact duplicates of an earlier test,
* removes the DC offset (mean) from a signal.

Feature standardisation (StandardScaler) happens later inside the sklearn
Pipeline so it is fitted on the training data only.
"""
import hashlib

import numpy as np

from src.data_loader import SHMDataset

MAX_BAD_FRACTION = 0.05  # drop a test if more than 5% of any channel is NaN/inf


def fill_missing(x: np.ndarray) -> np.ndarray:
    """Replace NaN/inf samples in a 1-D signal by linear interpolation of their neighbours."""
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.any() and not bad.all():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def remove_dc_offset(x: np.ndarray) -> np.ndarray:
    """Subtract the mean of a 1-D signal so it oscillates around zero."""
    return x - np.mean(x)


def clean_dataset(ds: SHMDataset) -> tuple[SHMDataset, list[str]]:
    """Apply REQ-6 to every test.

    Input : SHMDataset straight from the loader.
    Output: (cleaned SHMDataset, list of human-readable log messages).
    """
    log: list[str] = []
    keep: list[int] = []
    seen_hashes: dict[str, int] = {}
    signals = ds.signals.astype(np.float64).copy()

    for i, test_id in enumerate(ds.test_ids):
        bad_fraction = (~np.isfinite(signals[i])).mean(axis=0).max()
        if bad_fraction > MAX_BAD_FRACTION:
            log.append(f"test {test_id}: dropped, {bad_fraction:.1%} invalid samples")
            continue
        if bad_fraction > 0:
            for ch in range(signals.shape[2]):
                signals[i, :, ch] = fill_missing(signals[i, :, ch])
            log.append(f"test {test_id}: interpolated {bad_fraction:.2%} invalid samples")

        digest = hashlib.md5(signals[i].tobytes()).hexdigest()
        if digest in seen_hashes:
            log.append(f"test {test_id}: dropped, duplicate of test {seen_hashes[digest]}")
            continue
        seen_hashes[digest] = int(test_id)
        keep.append(i)

    cleaned = SHMDataset(
        signals=signals[keep],
        states=ds.states[keep],
        labels=ds.labels[keep],
        test_ids=ds.test_ids[keep],
        synthetic=ds.synthetic,
    )
    log.append(f"kept {len(keep)} of {len(ds.test_ids)} tests")
    return cleaned, log
