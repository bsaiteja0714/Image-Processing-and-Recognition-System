"""Modules 1, 5, 10 - digit recognition by subspaces."""
from pathlib import Path
import numpy as np
from .eigen import eigh, svd
from .transforms import sample

DATA = Path(__file__).resolve().parent.parent / "data" / "digits.npz"
N_TRAIN = 1197          # first 1197 train, last 600 test: the split follows writer order


def load_digits():
    d = np.load(DATA)
    X, y = d["X"].astype(float), d["y"].astype(int)
    return (X[:N_TRAIN], y[:N_TRAIN]), (X[N_TRAIN:], y[N_TRAIN:])


class EigenDigits:
    """PCA basis from the 64x64 covariance matrix, then cosine-weighted k-NN."""
    name = "Eigen-digits + nearest neighbours"

    def __init__(self, X, y, k=30, neighbours=3):
        self.mean = X.mean(axis=0)
        Z = X - self.mean
        self.values, V = eigh(Z.T @ Z / (len(X) - 1))
        self.basis, self.y, self.neighbours = V[:, :k], y, neighbours
        self.all_vectors = V
        T = Z @ self.basis
        self.T = T / np.sqrt(np.sum(T ** 2, axis=1, keepdims=True))

    def features(self, X):
        return (np.atleast_2d(X) - self.mean) @ self.basis

    def scores(self, X):
        F = self.features(X)
        F = F / np.maximum(np.sqrt(np.sum(F ** 2, axis=1, keepdims=True)), 1e-12)
        S = F @ self.T.T                                  # cosines, Module 1
        near = np.argsort(-S, axis=1)[:, :self.neighbours]
        out = np.zeros((len(F), 10))
        for j in range(self.neighbours):
            out[np.arange(len(F)), self.y[near[:, j]]] += np.maximum(S[np.arange(len(F)), near[:, j]], 0)
        return out / self.neighbours

    def predict(self, X):
        return np.argmax(self.scores(X), axis=1)


class SvdSubspaces:
    """One orthonormal basis per digit; the smallest distance to a subspace wins.
    residual_c = |x - U_c U_c^T x| / |x|"""
    name = "SVD class subspaces"

    def __init__(self, X, y, k=12):
        self.U = [svd(X[y == c].T)[0][:, :k] for c in range(10)]

    def residuals(self, X):
        X = np.atleast_2d(X)
        n2 = np.maximum(np.sum(X ** 2, axis=1), 1e-12)
        return np.column_stack([np.sqrt(np.maximum(1 - np.sum((X @ U) ** 2, axis=1) / n2, 0)) for U in self.U])

    def scores(self, X):
        return 1 - self.residuals(X)

    def predict(self, X):
        return np.argmin(self.residuals(X), axis=1)


def normalise(ink):
    """Ink mask/greyscale (ink high) -> the data set's 8x8 vector with values 0..16.

    Follows the data set's own recipe: fit the digit to a 32x32 bitmap, then count
    ink in every 4x4 block.
    """
    ink = np.asarray(ink, float)
    top = ink.max(initial=0)
    if top <= 0:
        raise ValueError("No ink was found in this image.")
    on = ink > top / 2
    r, c = np.flatnonzero(on.any(axis=1)), np.flatnonzero(on.any(axis=0))
    crop = ink[r[0]:r[-1] + 1, c[0]:c[-1] + 1] / top
    h, w = crop.shape
    scale = 32 / h
    nw = int(np.clip(round(w * scale), 1, 32))
    # area sampling: average a dense grid of points in each target cell
    S = 4
    yy = np.minimum(((np.arange(32 * S) + .5) * h / (32 * S)).astype(int), h - 1)
    xx = np.minimum(((np.arange(nw * S) + .5) * w / (nw * S)).astype(int), w - 1)
    big = crop[np.ix_(yy, xx)].reshape(32, S, nw, S).mean(axis=(1, 3)) > 0.5
    canvas = np.zeros((32, 32))
    o = (32 - nw) // 2
    canvas[:, o:o + nw] = big
    return canvas.reshape(8, 4, 8, 4).sum(axis=(1, 3)).ravel()


def draw_digit(v, size=96):
    """Enlarge an 8x8 data-set digit to a smooth ink mask."""
    a = np.pad(np.asarray(v, float).reshape(8, 8) / 16, 1)
    c = (np.arange(size) + .5) * 10 / size - .5
    x, y = np.meshgrid(c, c)
    big = sample(a, x, y)
    return np.clip((big - 0.38) * 6, 0, 1)


def training_set(X, y):
    """Original vectors plus the same digits drawn large and read back, so the
    model has seen vectors prepared exactly as the scanner prepares them."""
    return np.vstack([X, [normalise(draw_digit(v)) for v in X]]), np.concatenate([y, y])
