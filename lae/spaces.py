"""Module 5 - basis, rank, orthogonality, projection."""
import numpy as np


def rref(A, tol=1e-10):
    """Reduced row-echelon form and pivot columns."""
    R = np.array(A, dtype=float)
    pivots, r = [], 0
    tol = tol * max(float(np.max(np.abs(R))), 1e-300)
    for c in range(R.shape[1]):
        if r == R.shape[0]:
            break
        p = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[p, c]) <= tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r] /= R[r, c]
        others = np.arange(R.shape[0]) != r
        R[others] -= np.outer(R[others, c], R[r])
        pivots.append(c)
        r += 1
    return R, pivots


def rank(A, tol=1e-10):
    return len(rref(A, tol)[1])


def gram_schmidt(V, tol=1e-10):
    """Orthonormal basis (columns) for span of the columns of V.
    Modified Gram-Schmidt, applied twice for numerical orthogonality."""
    Q = []
    for v in np.array(V, float).T:
        size = np.sqrt(v @ v)
        w = v.copy()
        for _ in range(2):
            for q in Q:
                w -= (q @ w) * q
        n = np.sqrt(w @ w)
        if n > tol * max(size, 1e-300):      # dependent vectors add nothing to the span
            Q.append(w / n)
    return np.array(Q).T if Q else np.zeros((np.shape(V)[0], 0))


def project(Q, x):
    """Coordinates in the orthonormal basis Q, and the projection Q Q^T x."""
    c = Q.T @ x
    return c, Q @ c
