"""Step 1 - Sensor data acquisition (report Section 5.4.1).

This is the ONLY module that knows how the LANL .mat file is laid out.
To reuse the pipeline on another dataset, write a new `load_dataset()` that
returns the same `SHMDataset` object.
"""
from dataclasses import dataclass

import numpy as np

from src import config
from src.inspect_data import find_mat_file, read_mat


@dataclass
class SHMDataset:
    """Raw sensor data, one entry per test.

    signals  : float array (n_tests, n_samples, n_channels) of accelerations
    states   : int array (n_tests,) original LANL state number 1-17
    labels   : int array (n_tests,) binary label, 0 = Healthy, 1 = Damaged
    test_ids : int array (n_tests,) 1-based test number in the original file
    synthetic: True if the data was generated for smoke-testing only
    """

    signals: np.ndarray
    states: np.ndarray
    labels: np.ndarray
    test_ids: np.ndarray
    synthetic: bool = False


def _find_signal_array(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Return the 3-D (time x channel x test) array from the .mat contents."""
    three_d = [a for a in arrays.values() if a.ndim == 3]
    if len(three_d) != 1:
        raise ValueError(f"Expected exactly one 3-D array in the .mat file, found {len(three_d)}")
    return three_d[0]


def _find_state_vector(arrays: dict[str, np.ndarray], n_tests: int) -> np.ndarray:
    """Return the per-test state vector: n_tests integer values between 1 and 17."""
    for arr in arrays.values():
        flat = np.asarray(arr).ravel()
        if flat.size == n_tests and np.issubdtype(flat.dtype, np.number):
            if flat.min() >= 1 and flat.max() <= 17 and len(np.unique(flat)) > 2:
                return flat.astype(int)
    raise ValueError("Could not find a state vector with values 1-17 for every test")


def load_dataset(synthetic: bool = False) -> SHMDataset:
    """Load the LANL three-story frame data (or synthetic smoke-test data).

    Returns an SHMDataset with only the 4 accelerometer channels
    (base, floor1, floor2, floor3); the force transducer is dropped.
    """
    if synthetic:
        return make_synthetic_dataset()

    arrays = read_mat(find_mat_file())
    data = _find_signal_array(arrays)              # (8192 samples, 5 channels, 850 tests)
    data = data[:, config.ACCEL_CHANNEL_INDICES, :]  # keep accelerometers only
    signals = np.transpose(data, (2, 0, 1)).astype(np.float64)  # -> (tests, samples, channels)

    states = _find_state_vector(arrays, signals.shape[0])
    labels = np.array([config.state_to_label(s) for s in states])
    test_ids = np.arange(1, len(states) + 1)
    return SHMDataset(signals, states, labels, test_ids, synthetic=False)


def make_synthetic_dataset(tests_per_state: int = 20, n_samples: int = 8192) -> SHMDataset:
    """Generate fake vibration data with the same layout as the LANL file.

    FOR SMOKE-TESTING THE CODE ONLY. Never report results from this data.
    Healthy signals: three structural modes plus noise, with small frequency
    shifts per state. Damaged signals: the same plus random impact spikes on
    floor2/floor3 (a crude imitation of the bumper).
    """
    rng = np.random.default_rng(config.SEED)
    t = np.arange(n_samples) / config.FS
    signals, states = [], []
    for state in range(1, 18):
        shift = 1.0 - 0.01 * (state % 9)  # mass/stiffness changes shift the modes slightly
        for _ in range(tests_per_state):
            test = np.empty((n_samples, 4), dtype=np.float32)
            for ch in range(4):
                x = sum(
                    (ch + 1) * 0.2 * np.sin(2 * np.pi * f * shift * t + rng.uniform(0, 2 * np.pi))
                    for f in (30.7, 54.2, 70.7)
                )
                x = x + rng.normal(0, 0.3, n_samples)
                if state >= 10 and ch >= 2:  # impacts between floors 2 and 3
                    hits = rng.choice(n_samples, size=40, replace=False)
                    x[hits] += rng.normal(0, 3.0, size=40)
                test[:, ch] = x
            signals.append(test)
            states.append(state)
    states = np.array(states)
    return SHMDataset(
        signals=np.stack(signals),
        states=states,
        labels=np.array([config.state_to_label(s) for s in states]),
        test_ids=np.arange(1, len(states) + 1),
        synthetic=True,
    )
