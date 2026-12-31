"""Modules 7, 8, 9 - Theory of Equations.

A polynomial is a list of coefficients, highest power first.
"""
import cmath
import math
import numpy as np


def clean(p):
    p = [float(c) for c in p]
    if not p or not all(math.isfinite(c) for c in p):
        raise ValueError("Polynomial coefficients must be finite numbers.")
    big = max(abs(c) for c in p)
    while len(p) > 1 and abs(p[0]) <= 1e-14 * big:
        p = p[1:]
    return p


# ---------- Module 7: structure of an equation ----------
def horner(p, x):
    """p(x) by nested multiplication; x may be a number or an array."""
    v = 0.0 * x
    for c in p:
        v = v * x + c
    return v


def derivative(p):
    n = len(p) - 1
    return [c * (n - i) for i, c in enumerate(p[:-1])] or [0.0]


def synthetic_division(p, r):
    """Divide by (x - r): returns (quotient, remainder) and remainder = p(r)."""
    q = [p[0]]
    for c in p[1:]:
        q.append(c + r * q[-1])
    return q[:-1], q[-1]


def descartes(p):
    """Descartes' rule: sign changes = upper bound on positive / negative roots."""
    def changes(c):
        s = [x > 0 for x in c if x != 0]
        return sum(a != b for a, b in zip(s, s[1:]))
    n = len(p) - 1
    return changes(p), changes([c * (-1) ** (n - i) for i, c in enumerate(p)])


def vieta(p):
    """Elementary symmetric functions of the roots, read off the coefficients."""
    return [(-1) ** k * p[k] / p[0] for k in range(1, len(p))]


def symmetric_functions(roots):
    """The same quantities computed from the roots, to compare with vieta()."""
    e = [1.0]
    for r in roots:
        e = [a + r * b for a, b in zip(e + [0], [0] + e)]
    return e[1:]


def _remainder(a, b):
    a = list(a)
    scale = max(abs(c) for c in a)
    while len(a) >= len(b):
        f = a[0] / b[0]
        for i in range(len(b)):
            a[i] -= f * b[i]
        a = a[1:]
    while a and abs(a[0]) <= 1e-12 * scale:
        a = a[1:]
    return a


def sturm_count(p, lo, hi):
    """Exact number of distinct real roots in (lo, hi] by Sturm's theorem."""
    p = clean(p)
    if len(p) == 1:
        return 0
    chain = [p, derivative(p)]
    while len(chain[-1]) > 1:
        r = _remainder(chain[-2], chain[-1])
        if not r:
            break
        big = max(abs(c) for c in r)
        chain.append([-c / big for c in r])

    def variations(x):
        s = [v > 0 for v in (horner(q, x) for q in chain) if v != 0]
        return sum(a != b for a, b in zip(s, s[1:]))
    return variations(lo) - variations(hi)


# ---------- Module 8: transformation of equations, cubic, quartic ----------
def scale_roots(p, k):
    """Equation whose roots are k times the roots of p (normalised radius -> pixels)."""
    return [c * k ** i for i, c in enumerate(p)]


def shift_roots(p, h):
    """Equation whose roots are (roots of p) - h, by repeated synthetic division."""
    p, out = list(p), []
    while p:
        p, r = synthetic_division(p, h) if len(p) > 1 else ([], p[0])
        out.append(r)
    return out[::-1]


def solve_quadratic(a, b, c):
    s = cmath.sqrt(b * b - 4 * a * c)
    q = -(b + s) / 2 if (b.conjugate() * s).real >= 0 else -(b - s) / 2   # avoids cancellation
    if q == 0:
        return [0j, 0j]
    return [q / a, c / q]


def solve_cubic(a, b, c, d):
    """Cardano's method (trigonometric form when all three roots are real)."""
    if a == 0:
        raise ValueError("Leading coefficient must be non-zero for a cubic.")
    h = -b / (3 * a)                                  # x = y + h removes the y^2 term
    _, _, p, q = (t / a for t in shift_roots([a, b, c, d], h))
    disc = (q / 2) ** 2 + (p / 3) ** 3
    if p == 0 and q == 0:
        y = [0j, 0j, 0j]
    elif disc <= 0:                                   # three real roots
        m = 2 * math.sqrt(-p / 3)
        t = math.acos(max(-1.0, min(1.0, 3 * q / (p * m)))) / 3
        y = [complex(m * math.cos(t - 2 * math.pi * k / 3)) for k in range(3)]
    else:                                             # one real root, two complex
        s = math.sqrt(disc)
        t = -q / 2 - s if q >= 0 else -q / 2 + s      # the larger one: no cancellation
        u = math.copysign(abs(t) ** (1 / 3), t)
        v = -p / (3 * u)
        w = complex(-0.5, math.sqrt(3) / 2)
        y = [complex(u + v), w * u + w.conjugate() * v, w.conjugate() * u + w * v]
    return [r + h for r in y]


def solve_quartic(a, b, c, d, e):
    """Ferrari's method: a resolvent cubic splits the quartic into two quadratics."""
    if a == 0:
        raise ValueError("Leading coefficient must be non-zero for a quartic.")
    h = -b / (4 * a)                                  # x = y + h removes the y^3 term
    _, _, p, q, r = (t / a for t in shift_roots([a, b, c, d, e], h))
    if abs(q) < 1e-14 * max(1.0, abs(p), abs(r)):     # biquadratic y^4 + p y^2 + r
        y = [s * cmath.sqrt(z) for z in solve_quadratic(1, complex(p), complex(r)) for s in (1, -1)]
    else:
        # 8m^3 + 8pm^2 + (2p^2 - 8r)m - q^2 = 0 always has a positive real root
        m = max(z.real for z in solve_cubic(8, 8 * p, 2 * p * p - 8 * r, -q * q) if abs(z.imag) < 1e-7 * (1 + abs(z)))
        s = math.sqrt(2 * m)
        y = (solve_quadratic(1, complex(-s), complex(p / 2 + m + q / (2 * s)))
             + solve_quadratic(1, complex(s), complex(p / 2 + m - q / (2 * s))))
    return [polish([a, b, c, d, e], z + h) for z in y]


def polish(p, z):
    """Two complex Newton steps to remove rounding error from a closed-form root."""
    dp = derivative(p)
    for _ in range(2):
        s = horner(dp, z)
        if abs(s) < 1e-9:
            break
        step = horner(p, z) / s
        if abs(horner(p, z - step)) >= abs(horner(p, z)):
            break
        z -= step
    return z


# ---------- Module 9: numerical solution ----------
def bisection(p, lo, hi, tol=1e-12, max_iter=200):
    flo, fhi = horner(p, lo), horner(p, hi)
    if flo == 0:
        return lo, [lo]
    if fhi == 0:
        return hi, [hi]
    if flo * fhi > 0:
        raise ValueError("Bisection needs p(lo) and p(hi) to have opposite signs.")
    hist = []
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        fm = horner(p, mid)
        hist.append(mid)
        if fm == 0 or hi - lo < tol:
            break
        if flo * fm < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return hist[-1], hist


def newton(p, x0, tol=1e-12, max_iter=50):
    """x <- x - p(x)/p'(x). Returns (root, iterates)."""
    dp, x, hist = derivative(p), float(x0), [float(x0)]
    for _ in range(max_iter):
        s = horner(dp, x)
        if s == 0:
            raise ValueError("Newton-Raphson stopped: derivative is zero.")
        step = horner(p, x) / s
        x -= step
        hist.append(x)
        if abs(step) < tol * max(1.0, abs(x)):
            return x, hist
    raise ValueError("Newton-Raphson did not converge.")


def invert_monotone(p, y, hi, iters=60, tol=1e-12):
    """Solve p(r) = y for every element of y at once, p increasing on [0, hi].

    Newton-Raphson, safeguarded: a bracket [a, b] is kept for each element and a
    step that leaves its bracket is replaced by a bisection step.
    """
    y = np.asarray(y, float)
    a, b, dp = np.zeros_like(y), np.full_like(y, float(hi)), derivative(p)
    x = np.clip(y, 0, hi)
    for _ in range(iters):
        f = horner(p, x) - y
        a, b = np.where(f <= 0, x, a), np.where(f >= 0, x, b)
        s = horner(dp, x)
        new = x - f / np.where(s == 0, 1.0, s)
        new = np.where((new < a) | (new > b) | (s == 0), (a + b) / 2, new)
        done = np.max(np.abs(new - x), initial=0) < tol
        x = new
        if done:
            break
    return x


def characteristic_polynomial(A):
    """Coefficients of det(xI - A) by Faddeev-LeVerrier (traces only)."""
    A = np.asarray(A, float)
    n, M, c = len(A), np.zeros_like(A, dtype=float), [1.0]
    for k in range(1, n + 1):
        M = A @ M + c[-1] * np.eye(n)
        c.append(-float(np.trace(A @ M)) / k)
    return c
