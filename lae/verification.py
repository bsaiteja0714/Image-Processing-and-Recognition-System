"""Independent checks. This is the only file in lae/ that calls numpy.linalg."""
import numpy as np
from . import eigen, imaging, polynomials as P, spaces, systems, transforms as tf, vectors


def run(seed=0):
    """Return rows (module, what is checked, how, error, tolerance)."""
    rng = np.random.default_rng(seed)
    rows = []
    def add(module, what, how, err, tol):
        rows.append((module, what, how, float(err), tol))
    top = lambda a: np.max(np.abs(a))

    a, b = rng.normal(size=64), rng.normal(size=64)
    add(1, "Cosine similarity", "cosine rule |a-b|² = |a|²+|b|²-2|a||b|cos θ",
        abs(vectors.distance(a, b) ** 2 - vectors.norm(a) ** 2 - vectors.norm(b) ** 2
            + 2 * vectors.norm(a) * vectors.norm(b) * vectors.cosine(a, b)), 1e-10)
    I = rng.uniform(0, 255, (20, 24)); K, L = imaging.KERNELS["Gaussian blur"], imaging.KERNELS["Sharpen"]
    add(2, "Convolution", "order does not matter: (I*K)*L = (I*L)*K, inner pixels",
        top((imaging.convolve(imaging.convolve(I, K), L) - imaging.convolve(imaging.convolve(I, L), K))[2:-2, 2:-2]), 1e-9)
    A, B = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    add(3, "Determinant (LU pivots)", "cofactor expansion", abs(systems.det(A) - systems.det_cofactor(A)), 1e-9)
    add(3, "Determinant product rule", "det(AB) = det A · det B", abs(systems.det(A @ B) - systems.det(A) * systems.det(B)), 1e-8)
    add(3, "Inverse (Gauss-Jordan)", "A·A⁻¹ = I", top(A @ systems.inverse(A) - np.eye(6)), 1e-9)
    src = np.array([[130, 120], [520, 135], [530, 270], [120, 300]], float)
    dst = np.array([[0, 0], [559, 0], [559, 199], [0, 199]], float)
    M, r = tf.homography_system(src, dst)
    add(4, "Page corners: LU", "Gaussian elimination", top(systems.solve_lu(M, r) - systems.solve_gauss(M, r)), 1e-9)
    add(4, "Page corners: LU", "numpy.linalg.solve", top(systems.solve_lu(M, r) - np.linalg.solve(M, r)), 1e-9)
    add(6, "Homography", "the four corners land on their targets", top(tf.apply(tf.homography(src, dst), src) - dst), 1e-8)
    p = rng.uniform(0, 255, (9, 9)); S = systems.smoothing_matrix(9, 9, 1.5); x = systems.solve_lu(S, p.ravel())
    for m in ("jacobi", "gauss-seidel"):
        add(4, f"Noise removal: {m.title()}", "LU on the dense 81×81 matrix", top(systems.denoise(p, 1.5, m, 1e-13, 5000)[0].ravel() - x), 1e-8)
    X = rng.normal(size=(40, 6)); X = np.hstack([X, X[:, :2] @ rng.normal(size=(2, 3))])
    Q = spaces.gram_schmidt(X)
    add(5, "Gram-Schmidt basis", "QᵀQ = I", top(Q.T @ Q - np.eye(Q.shape[1])), 1e-10)
    add(5, "Rank (row reduction)", "numpy matrix_rank", abs(spaces.rank(X) - np.linalg.matrix_rank(X)), 0)
    R = tf.rotation(33)
    add(6, "Rotation matrix", "RᵀR = I and det R = 1", max(top(R.T @ R - np.eye(3)), abs(systems.det(R) - 1)), 1e-12)
    cub = [0.25, 0, 1, -0.7]; quart = [0.08, 0.2, -0.1, 1, -0.7]
    rc, rq = P.solve_cubic(*cub), P.solve_quartic(*quart)
    add(7, "Roots and coefficients (cubic)", "Vieta's relations", top(np.array(P.symmetric_functions(rc)) - P.vieta(cub)), 1e-9)
    add(7, "Roots and coefficients (quartic)", "Vieta's relations", top(np.array(P.symmetric_functions(rq)) - P.vieta(quart)), 1e-8)
    add(7, "Sturm root count", "count of real roots from numpy.roots",
        abs(P.sturm_count(quart, -50, 50) - sum(abs(np.roots(quart).imag) < 1e-9)), 0)
    match = lambda u, v: max(min(abs(z - w) for w in v) for z in u)
    add(8, "Cardano", "numpy.roots", match(rc, np.roots(cub)), 1e-9)
    add(8, "Ferrari", "numpy.roots", match(rq, np.roots(quart)), 1e-8)
    for lens, name in ((tf.Lens(0.25), "Cardano"), (tf.Lens(0.2, -0.1, 0.08), "Ferrari")):
        t = np.linspace(0.01, 1, 40)
        add(9, "Newton-Raphson, 40 pixel radii", name, top(lens.seen_radius(t) - [lens.seen_radius_exact(v)[0] for v in t]), 1e-9)
    add(9, "Bisection", "Newton-Raphson", abs(P.bisection(cub, 0, 1)[0] - P.newton(cub, .7)[0]), 1e-10)
    Y = rng.normal(size=(60, 12)); C = Y.T @ Y / 59; w, V = eigen.eigh(C)
    add(10, "Eigenvalues (Jacobi)", "numpy.linalg.eigvalsh", top(w - np.linalg.eigvalsh(C)[::-1]), 1e-10)
    add(10, "Eigenvectors", "C·V = V·Λ", top(C @ V - V * w), 1e-10)
    add(10, "Largest eigenvalue", "power iteration", abs(eigen.power_iteration(C)[0] - w[0]), 1e-6)
    G = rng.uniform(0, 255, (40, 50)); U, s, Vt = eigen.svd(G)
    add(10, "SVD rebuilds the image", "U·Σ·Vᵀ = A", top((U * s) @ Vt - G), 1e-9)
    add(10, "Singular values", "numpy.linalg.svd", top(s - np.linalg.svd(G, compute_uv=False)), 1e-9)
    add(10, "Rank-10 error", "Eckart-Young formula",
        abs(np.sqrt(np.sum((G - eigen.low_rank(U, s, Vt, 10)) ** 2)) - np.sqrt(np.sum(s[10:] ** 2))), 1e-8)
    Z = rng.normal(size=(50, 3)); Z = Z.T @ Z
    add(10, "3×3 eigenvalues", "roots of the characteristic cubic (Cardano)",
        top(np.sort([z.real for z in P.solve_cubic(*P.characteristic_polynomial(Z))])[::-1] - eigen.eigh(Z)[0]), 1e-8)
    return sorted(rows, key=lambda r: r[0])
