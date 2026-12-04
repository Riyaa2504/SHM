"""Step 0: look inside the raw LANL .mat file before writing any loader code.

Prints every variable's name, shape and dtype, and the unique values (with counts)
of any small integer-like vector, which is where the state labels usually live.

Run:  python src/inspect_data.py
"""
import sys
from pathlib import Path

import numpy as np

# Allow `python src/inspect_data.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


def find_mat_file() -> Path:
    """Return the first .mat file in data/raw/, or exit with instructions if none exists."""
    files = sorted(config.RAW_DIR.glob("*.mat"))
    if not files:
        sys.exit(
            f"\nNo .mat file found in {config.RAW_DIR}\n"
            "Download the LANL three-story frame data (e.g. data3SS.mat / data3SS2009.mat)\n"
            "from the LANL Engineering Institute SHMTools page and copy it into that folder.\n"
        )
    return files[0]


def read_mat(path: Path) -> dict[str, np.ndarray]:
    """Read a MATLAB file into {name: array}. Uses scipy, falls back to h5py for v7.3 files."""
    try:
        from scipy.io import loadmat

        raw = loadmat(path)
        return {k: v for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:  # scipy raises this for MATLAB v7.3 (HDF5) files
        import h5py

        with h5py.File(path, "r") as f:
            # h5py stores MATLAB arrays with the axis order reversed.
            return {k: np.array(f[k]).T for k in f.keys() if isinstance(f[k], h5py.Dataset)}


def describe(arrays: dict[str, np.ndarray]) -> None:
    """Print name, shape, dtype and (for small label-like vectors) unique values + counts."""
    for name, arr in arrays.items():
        print(f"  {name:<20} shape={arr.shape}  dtype={arr.dtype}")
        if arr.size <= 10_000 and np.issubdtype(arr.dtype, np.number):
            values, counts = np.unique(arr, return_counts=True)
            if len(values) <= 30:
                print("    unique values -> counts:")
                for v, c in zip(values, counts):
                    print(f"      {v}: {c}")


def main() -> None:
    path = find_mat_file()
    print(f"File: {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    describe(read_mat(path))


if __name__ == "__main__":
    main()
