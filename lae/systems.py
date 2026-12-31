"""Modules 3 and 4 - determinant, inverse, direct and iterative solvers."""
import numpy as np

EPS = 1e-12


class SingularMatrixError(ValueError):
    pass


def _square(A):
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A square matrix is required, got shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains NaN or infinity.")
    return A


def lu(A):
    """PA = LU with partial pivoting. Returns (perm, L, U, sign, singular)."""
    U = _square(A)
    n = len(U)
    L, perm, sign, singular = np.eye(n), np.arange(n), 1, False
    tol = EPS * max(np.max(np.abs(U)), 1e-300) * n
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[p, k]) <= tol:
            singular = True
            continue
        if p != k:
            U[[k, p]] = U[[p, k]]
            perm[[k, p]] = perm[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            sign = -sign
        m = U[k + 1:, k] / U[k, k]
        L[k + 1:, k] = m
        U[k + 1:, k:] -= np.outer(m, U[k, k:])
        U[k + 1:, k] = 0
    return perm, L, U, sign, singular


def det(A):
    """det A = (-1)^swaps * product of pivots."""
    _, _, U, sign, _ = lu(A)
    return float(sign * np.prod(np.diag(U)))


def det_cofactor(A):
    """Laplace expansion along row 1: O(n!), kept as the by-hand check."""
    A = _square(A)
    if len(A) == 1:
        return float(A[0, 0])
    return float(sum((-1) ** j * A[0, j] * det_cofactor(np.delete(A[1:], j, axis=1))
                     for j in range(len(A)) if A[0, j] != 0))


def _rhs(b, n):
    b = np.array(b, dtype=float)
    if b.shape[0] != n:
        raise ValueError(f"Right-hand side has {b.shape[0]} rows, expected {n}.")
    return b


def solve_lu(A, b):
    """Ly = Pb (forward), Ux = y (backward)."""
    perm, L, U, _, singular = lu(A)
    if singular:
        raise SingularMatrixError("The system has no unique solution (determinant is 0).")
    n = len(L)
    y = _rhs(b, n)[perm].copy()
    for i in range(n):
        y[i] -= L[i, :i] @ y[:i]
    x = y
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def solve_gauss(A, b):
    """Gaussian elimination with partial pivoting on the augmented matrix [A|b]."""
    A = _square(A)
    n = len(A)
    M = np.hstack([A, _rhs(b, n).reshape(n, -1)])
    tol = EPS * max(np.max(np.abs(A)), 1e-300) * n
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[p, k]) <= tol:
            raise SingularMatrixError("The system has no unique solution (zero pivot).")
        M[[k, p]] = M[[p, k]]
        for i in range(k + 1, n):
            M[i, k:] -= M[i, k] / M[k, k] * M[k, k:]
    X = np.zeros((n, M.shape[1] - n))
    for i in range(n - 1, -1, -1):
        X[i] = (M[i, n:] - M[i, i + 1:n] @ X[i + 1:]) / M[i, i]
    return X.reshape(np.shape(b))


def inverse(A):
    """Gauss-Jordan: reduce [A|I] to [I|A^-1]."""
    A = _square(A)
    n = len(A)
    M = np.hstack([A, np.eye(n)])
    tol = EPS * max(np.max(np.abs(A)), 1e-300) * n
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[p, k]) <= tol:
            raise SingularMatrixError("Matrix is singular (determinant 0), so it has no inverse.")
        M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]
        for i in range(n):
            if i != k:
                M[i] -= M[i, k] * M[k]
    return M[:, n:]


def least_squares(A, b):
    """Normal equations (A^T A) x = A^T b, solved by our LU."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    return solve_lu(A.T @ A, A.T @ b)


def is_diagonally_dominant(A):
    A = np.abs(_square(A))
    d = np.diag(A)
    return bool(np.all(d > A.sum(axis=1) - d))


def jacobi(A, b, tol=1e-10, max_iter=1000):
    A = _square(A)
    b, d = _rhs(b, len(A)), np.diag(A)
    if np.any(d == 0):
        raise ValueError("Jacobi iteration needs a non-zero diagonal.")
    x, hist = np.zeros_like(b), []
    for _ in range(max_iter):
        x = (b - A @ x + d * x) / d
        hist.append(float(np.sqrt(np.sum((b - A @ x) ** 2))))
        if hist[-1] < tol:
            break
    return x, hist


def gauss_seidel(A, b, tol=1e-10, max_iter=1000):
    A = _square(A)
    b, d = _rhs(b, len(A)), np.diag(A)
    if np.any(d == 0):
        raise ValueError("Gauss-Seidel iteration needs a non-zero diagonal.")
    x, hist = np.zeros_like(b), []
    for _ in range(max_iter):
        for i in range(len(b)):
            x[i] = (b[i] - A[i] @ x + d[i] * x[i]) / d[i]
        hist.append(float(np.sqrt(np.sum((b - A @ x) ** 2))))
        if hist[-1] < tol:
            break
    return x, hist


# ---- the same two iterations, matrix-free, for (I + lam*L) x = b on an image ----
def _neighbours(x):
    s = np.zeros_like(x)
    s[1:] += x[:-1]; s[:-1] += x[1:]
    s[:, 1:] += x[:, :-1]; s[:, :-1] += x[:, 1:]
    return s


def _degree(shape):
    return _neighbours(np.ones(shape))


def smoothing_matrix(h, w, lam):
    """Dense I + lam*L (L = grid-graph Laplacian). Small h, w only: it is hw x hw."""
    n = h * w
    A = np.zeros((n, n))
    for i in range(h):
        for j in range(w):
            k = i * w + j
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                if 0 <= i + di < h and 0 <= j + dj < w:
                    A[k, (i + di) * w + j + dj] = -lam
                    A[k, k] += lam
            A[k, k] += 1
    return A


def denoise(img, lam=1.0, method="gauss-seidel", tol=1e-4, max_iter=200):
    """Solve (I + lam L) x = b, one unknown per pixel. Returns (x, relative residuals).

    The matrix is strictly diagonally dominant (1 + lam*deg > lam*deg), so both
    iterations converge. Gauss-Seidel uses red-black ordering: all 'red' pixels
    have only 'black' neighbours, so each half-sweep is one array operation.
    """
    if lam < 0:
        raise ValueError("Smoothing strength must be non-negative.")
    if method not in ("jacobi", "gauss-seidel"):
        raise ValueError(f"Unknown method {method!r}.")
    b = np.asarray(img, float)
    d = 1 + lam * _degree(b.shape)
    red = (np.add.outer(np.arange(b.shape[0]), np.arange(b.shape[1])) % 2) == 0
    x, hist = b.copy(), []
    scale = max(float(np.sqrt(np.sum(b ** 2))), 1e-300)
    for _ in range(max_iter):
        if method == "jacobi":
            x = (b + lam * _neighbours(x)) / d
        else:
            x = np.where(red, (b + lam * _neighbours(x)) / d, x)
            x = np.where(red, x, (b + lam * _neighbours(x)) / d)
        r = b - (d * x - lam * _neighbours(x))
        hist.append(float(np.sqrt(np.sum(r ** 2))) / scale)
        if hist[-1] < tol:
            break
    return x, hist
