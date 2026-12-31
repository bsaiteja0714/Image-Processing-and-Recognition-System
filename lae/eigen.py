"""Module 10 - eigenvalues, eigenvectors and SVD, by Jacobi rotations."""
import numpy as np


def power_iteration(A, tol=1e-12, max_iter=5000):
    """Dominant eigenpair of a symmetric matrix, with the eigenvalue history."""
    A = np.asarray(A, float)
    x = np.ones(len(A)) + np.arange(len(A)) * 1e-3
    x /= np.sqrt(x @ x)
    hist = []
    for _ in range(max_iter):
        y = A @ x
        n = np.sqrt(y @ y)
        if n == 0:
            return 0.0, x, [0.0]
        x = y / n
        hist.append(float(x @ A @ x))
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) <= tol * abs(hist[-1]):
            break
    return hist[-1], x, hist


def eigh(A, tol=1e-12, max_sweeps=30):
    """All eigenpairs of a symmetric matrix by cyclic Jacobi rotations.
    Returns eigenvalues in descending order and eigenvectors as columns."""
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Eigen-decomposition needs a square matrix.")
    if np.max(np.abs(A - A.T)) > 1e-8 * max(np.max(np.abs(A)), 1e-300):
        raise ValueError("Jacobi's method needs a symmetric matrix.")
    n, V = len(A), np.eye(len(A))
    total = np.sqrt(np.sum(A ** 2))
    for _ in range(max_sweeps):
        # summed directly: |A|^2 - |diag|^2 would lose half the digits to cancellation
        off = np.sqrt(np.sum((A - np.diag(np.diag(A))) ** 2))
        if off <= tol * total:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(A[p, q]) <= 1e-17 * total:
                    continue
                th = (A[q, q] - A[p, p]) / (2 * A[p, q])     # angle that zeroes a_pq
                t = (1.0 if th >= 0 else -1.0) / (abs(th) + np.sqrt(th * th + 1))
                c = 1 / np.sqrt(t * t + 1)
                s = t * c
                ap, aq = A[:, p].copy(), A[:, q].copy()
                A[:, p], A[:, q] = c * ap - s * aq, s * ap + c * aq
                ap, aq = A[p].copy(), A[q].copy()
                A[p], A[q] = c * ap - s * aq, s * ap + c * aq
                vp, vq = V[:, p].copy(), V[:, q].copy()
                V[:, p], V[:, q] = c * vp - s * vq, s * vp + c * vq
    w = np.diag(A).copy()
    order = np.argsort(-w)
    return w[order], V[:, order]


def _round_robin(n):
    """n-1 rounds of n/2 disjoint column pairs (a tournament schedule)."""
    idx = list(range(n))
    for _ in range(n - 1):
        yield np.array(idx[:n // 2]), np.array(idx[n // 2:][::-1])
        idx = [idx[0], idx[-1]] + idx[1:-1]


def svd(A, tol=1e-10, max_sweeps=30):
    """A = U diag(s) V^T by one-sided Jacobi (Hestenes).

    Pairs of columns of A are rotated until all are mutually orthogonal; the
    column lengths are then the singular values. Disjoint pairs are rotated
    together, so a 256 x 256 image takes seconds rather than minutes.
    """
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.size == 0:
        raise ValueError("SVD needs a non-empty 2-D matrix.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains NaN or infinity.")
    if A.shape[0] < A.shape[1]:
        U, s, Vt = svd(A.T, tol, max_sweeps)
        return Vt.T, s, U.T
    n = A.shape[1]
    # work on rows of the transpose: contiguous memory, much faster
    W, V = A.T.copy(), np.eye(n)
    if n % 2:                                       # a zero column pads n to even
        W, V = np.vstack([W, np.zeros(W.shape[1])]), np.eye(n + 1)
    floor = 1e-30 * max(np.sum(A ** 2), 1e-300)
    for _ in range(max_sweeps):
        worst = 0.0
        for p, q in _round_robin(len(W)):
            P, Q = W[p], W[q]
            a, b, g = np.sum(P * P, 1), np.sum(Q * Q, 1), np.sum(P * Q, 1)
            size = np.sqrt(a * b)
            act = (np.abs(g) > tol * size) & (size > floor)
            if not act.any():
                continue
            worst = max(worst, float(np.max(np.abs(g[act]) / size[act])))
            p, q, P, Q, a, b, g = p[act], q[act], P[act], Q[act], a[act], b[act], g[act]
            z = (b - a) / (2 * g)
            t = np.where(z >= 0, 1.0, -1.0) / (np.abs(z) + np.sqrt(1 + z * z))
            c = (1 / np.sqrt(1 + t * t))[:, None]
            s = t[:, None] * c
            W[p], W[q] = c * P - s * Q, s * P + c * Q
            P, Q = V[p], V[q]
            V[p], V[q] = c * P - s * Q, s * P + c * Q
        if worst == 0.0:
            break
    s = np.sqrt(np.sum(W * W, 1))
    order = np.argsort(-s)[:n]
    s, W, V = s[order], W[order], V[order][:, :n]
    big = s > 1e-13 * max(s[0], 1e-300)
    U = np.zeros((A.shape[0], n))
    U[:, big] = (W[big] / s[big, None]).T
    if not big.all():                               # complete U to orthonormal columns
        s = np.where(big, s, 0.0)
        j, e = int(big.sum()), 0
        while j < n:
            v = np.zeros(A.shape[0]); v[e] = 1; e += 1
            for _ in range(2):
                v -= U[:, :j] @ (U[:, :j].T @ v)
            m = np.sqrt(v @ v)
            if m > 1e-6:
                U[:, j] = v / m
                j += 1
    return U, s, V


def low_rank(U, s, Vt, k):
    """Best rank-k approximation (Eckart-Young)."""
    return (U[:, :k] * s[:k]) @ Vt[:k]
