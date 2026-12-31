"""Numerical engine: hand-worked examples, identities, NumPy comparison, bad input."""
import numpy as np
import pytest
from lae import eigen, polynomials as P, spaces, systems as S, transforms as tf, vectors as V
from lae.verification import run


@pytest.mark.parametrize("seed", range(5))
def test_all_live_checks(seed):
    bad = [r for r in run(seed) if r[3] > r[4]]
    assert not bad


# --- worked by hand ---
def test_vectors_by_hand():
    assert V.dot([1, 2, 2], [2, 0, 1]) == 4
    assert V.norm([3, 4]) == 5
    assert V.cosine([1, 0], [1, 1]) == pytest.approx(1 / np.sqrt(2))
    assert V.cosine([0, 0], [1, 1]) == 0


def test_det_inverse_by_hand():
    A = [[2, 1], [5, 3]]
    assert S.det(A) == pytest.approx(1)
    assert np.allclose(S.inverse(A), [[3, -1], [-5, 2]])


def test_system_by_hand():                       # x+y+z=6, 2y+5z=-4, 2x+5y-z=27 -> 5,3,-2
    A, b = [[1, 1, 1], [0, 2, 5], [2, 5, -1]], [6, -4, 27]
    for f in (S.solve_lu, S.solve_gauss):
        assert np.allclose(f(A, b), [5, 3, -2])


def test_iterations_by_hand():                   # 4x+y=9, x+3y=5 -> 2, 1
    for f in (S.jacobi, S.gauss_seidel):
        x, _ = f([[4, 1], [1, 3]], [9, 5])
        assert np.allclose(x, [2, 1])
    assert len(S.gauss_seidel([[4, 1], [1, 3]], [9, 5])[1]) < len(S.jacobi([[4, 1], [1, 3]], [9, 5])[1])


def test_eigen_by_hand():
    w, Q = eigen.eigh([[2, 1], [1, 2]])
    assert np.allclose(w, [3, 1]) and np.allclose(abs(Q[:, 0]), 1 / np.sqrt(2))


def test_svd_by_hand():                          # A^T A = [[25,20],[20,25]] -> 45, 5
    assert np.allclose(eigen.svd([[3, 0], [4, 5]])[1] ** 2, [45, 5])


def test_polynomials_by_hand():
    assert P.synthetic_division([1, -6, 11, -6], 1) == ([1, -5, 6], 0)
    assert np.allclose(sorted(z.real for z in P.solve_cubic(1, -6, 11, -6)), [1, 2, 3])
    assert np.allclose(sorted(z.real for z in P.solve_quartic(1, -10, 35, -50, 24)), [1, 2, 3, 4])
    assert P.vieta([1, -6, 11, -6]) == [6, 11, 6]
    assert P.descartes([1, -6, 11, -6]) == (3, 0)
    assert P.sturm_count([1, -6, 11, -6], 0, 2.5) == 2
    assert P.shift_roots([1, -6, 11, -6], 1) == [1, -3, 2, 0]         # roots 0, 1, 2
    assert P.scale_roots([1, -3, 2], 10) == [1, -30, 200]             # roots 10, 20
    assert P.characteristic_polynomial([[2, 1], [1, 2]]) == [1, -4, 3]


# --- special and difficult cases ---
@pytest.mark.parametrize("c", [(1, 0, 0, 0), (1, -3, 3, -1), (1, 0, 0, -8), (1, 0, -3, 2), (2, 0, 1e-6, -1), (1, 0, 1, 0)])
def test_cubic_cases(c):
    for z in P.solve_cubic(*c):
        assert abs(P.horner(c, z)) < 1e-8


@pytest.mark.parametrize("c", [(1, 0, 0, 0, -1), (1, 0, -5, 0, 4), (1, 0, 2, 0, 1), (1, 2, 3, 4, 5), (1, -4, 6, -4, 1), (1, 0, 0, 1, 0)])
def test_quartic_cases(c):
    for z in P.solve_quartic(*c):
        assert abs(P.horner(c, z)) < 1e-7


def test_random_cubics_and_quartics():
    rng = np.random.default_rng(1)
    for n, f in ((4, P.solve_cubic), (5, P.solve_quartic)):
        for _ in range(300):
            c = rng.uniform(-3, 3, n); c[0] = c[0] or 1
            ref = np.roots(c)
            for z in f(*c):
                assert min(abs(ref - z)) < 1e-5 * (1 + abs(z))


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (7, 7), (8, 5), (5, 8)])
def test_svd_shapes(shape):
    A = np.random.default_rng(2).normal(size=shape)
    U, s, Vt = eigen.svd(A)
    assert np.allclose((U * s) @ Vt, A) and np.all(np.diff(s) <= 1e-12)
    assert np.allclose(U.T @ U, np.eye(len(s))) and np.allclose(Vt @ Vt.T, np.eye(len(s)))


@pytest.mark.parametrize("A", [np.zeros((5, 4)), np.ones((6, 6)), np.outer(np.arange(7.), np.ones(5))])
def test_svd_rank_deficient(A):
    U, s, Vt = eigen.svd(A)
    assert np.allclose((U * s) @ Vt, A)
    assert np.allclose(U.T @ U, np.eye(len(s)), atol=1e-8) and np.allclose(Vt @ Vt.T, np.eye(len(s)), atol=1e-8)


def test_pivoting_needed():
    assert np.allclose(S.solve_lu([[0, 1], [1, 0]], [2, 3]), [3, 2])
    assert np.allclose(S.inverse([[0, 2], [1, 0]]), [[0, 1], [.5, 0]])


def test_gram_schmidt_drops_dependent():
    assert spaces.gram_schmidt(np.array([[1, 2, 0], [1, 2, 1], [0, 0, 1.]])).shape[1] == 2


# --- error handling ---
def test_singular_is_reported():
    A = [[1, 2], [2, 4]]
    assert S.det(A) == 0
    for f in (lambda: S.inverse(A), lambda: S.solve_lu(A, [1, 2]), lambda: S.solve_gauss(A, [1, 2])):
        with pytest.raises(S.SingularMatrixError):
            f()


@pytest.mark.parametrize("call", [
    lambda: S.det([[1, 2, 3], [4, 5, 6]]), lambda: S.inverse([[1, np.nan], [0, 1]]), lambda: S.solve_lu(np.eye(2), [1, 2, 3]),
    lambda: V.dot([1, 2], [1, 2, 3]), lambda: eigen.eigh([[1, 2], [3, 4]]), lambda: eigen.svd([[np.inf, 1], [1, 1]]),
    lambda: P.bisection([1, 0, 1], 0, 1), lambda: P.solve_cubic(0, 1, 2, 3), lambda: S.denoise(np.eye(3), -1),
    lambda: tf.Lens(-0.5), lambda: tf.homography([[0, 0], [1, 1], [2, 2], [0, 5]], [[0, 0], [1, 0], [1, 1], [0, 1]]),
    lambda: tf.warp(np.eye(4), tf.scaling(0, 1)), lambda: tf.calibrate([.1], [.2, .3])])
def test_bad_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()
