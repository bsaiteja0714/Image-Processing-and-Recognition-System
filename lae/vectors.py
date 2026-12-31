"""Module 1 - vectors."""
import numpy as np


def dot(a, b):
    """a.b = sum a_i b_i"""
    a, b = np.ravel(a).astype(float), np.ravel(b).astype(float)
    if a.size != b.size:
        raise ValueError(f"Vectors must have equal length, got {a.size} and {b.size}.")
    return float(np.sum(a * b))


def norm(a):
    """Euclidean length, scaled so that squaring cannot overflow."""
    a = np.ravel(a).astype(float)
    m = np.max(np.abs(a)) if a.size else 0.0
    return 0.0 if m == 0 else float(m * np.sqrt(np.sum((a / m) ** 2)))


def cosine(a, b):
    """cos(theta) = a.b / (|a||b|); defined as 0 when either vector is zero."""
    na, nb = norm(a), norm(b)
    return 0.0 if na == 0 or nb == 0 else dot(a, b) / (na * nb)


def distance(a, b):
    return norm(np.ravel(a).astype(float) - np.ravel(b).astype(float))
