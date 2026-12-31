"""Rebuild data/digits.npz from scikit-learn's copy of the UCI digits (not needed to run)."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
d = load_digits()
np.savez_compressed(Path(__file__).parent.parent / "data" / "digits.npz", X=d.data.astype(np.uint8), y=d.target.astype(np.uint8))
