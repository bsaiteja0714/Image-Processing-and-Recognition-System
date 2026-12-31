"""Modules 3, 6, 7-9 - geometric transformations of the pixel plane."""
import math
import numpy as np
from . import polynomials as poly
from .systems import SingularMatrixError, det, inverse, least_squares, solve_gauss, solve_lu


# homogeneous 3x3 matrices acting on column vectors (x, y, 1), y pointing down
def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


def rotation(deg):
    """Counter-clockwise on screen (y axis points down)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], float)


def scaling(sx, sy):
    return np.diag([float(sx), float(sy), 1.0])


def shear(kx, ky):
    return np.array([[1, kx, 0], [ky, 1, 0], [0, 0, 1]], float)


def about_centre(M, w, h):
    """T(c) M T(-c): apply M about the image centre."""
    cx, cy = (w - 1) / 2, (h - 1) / 2
    return translation(cx, cy) @ M @ translation(-cx, -cy)


def apply(H, pts):
    pts = np.asarray(pts, float)
    q = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(H, float).T
    return q[:, :2] / q[:, 2:]


def sample(img, x, y, fill=0.0):
    """Bilinear interpolation of img at real-valued positions."""
    img = np.asarray(img, float)
    h, w = img.shape[:2]
    ok = (x >= -1e-9) & (x <= w - 1 + 1e-9) & (y >= -1e-9) & (y <= h - 1 + 1e-9)
    x, y = np.clip(np.where(ok, x, 0), 0, w - 1), np.clip(np.where(ok, y, 0), 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    a, b = x - x0, y - y0
    if img.ndim == 3:
        a, b, ok = a[..., None], b[..., None], ok[..., None]
    v = ((1 - a) * (1 - b) * img[y0, x0] + a * (1 - b) * img[y0, x1]
         + (1 - a) * b * img[y1, x0] + a * b * img[y1, x1])
    return np.where(ok, v, fill)


def warp(img, H, out_shape=None, fill=0.0):
    """Inverse mapping: each output pixel asks H^-1 where it came from."""
    h, w = out_shape or np.shape(img)[:2]
    if abs(det(np.asarray(H, float))) < 1e-10:
        raise SingularMatrixError("det = 0: this transformation flattens the image and cannot be inverted.")
    G = inverse(H)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    d = G[2, 0] * x + G[2, 1] * y + G[2, 2]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    return sample(img, (G[0, 0] * x + G[0, 1] * y + G[0, 2]) / d,
                  (G[1, 0] * x + G[1, 1] * y + G[1, 2]) / d, fill)


def homography_system(src, dst):
    """Four point pairs -> the 8x8 system A h = b (h33 = 1)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Exactly four (x, y) points are needed on each side.")
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.array(A), np.array(b)


def homography(src, dst, method="lu"):
    A, b = homography_system(src, dst)
    try:
        h = (solve_gauss if method == "gauss" else solve_lu)(A, b)
    except SingularMatrixError:
        raise SingularMatrixError("Three of the four corners lie on one line, so the page cannot be recovered.") from None
    return np.append(h, 1).reshape(3, 3)


# ---- radial lens model: r_true = P(r_seen), P(r) = c4 r^4 + c3 r^3 + c2 r^2 + r ----
# radii are divided by R = half the image diagonal, so 0 <= r <= 1 inside the photo
class Lens:
    """c3 alone gives Brown's one-parameter model (cubic); c4, c2 make it quartic."""

    def __init__(self, c3=0.0, c2=0.0, c4=0.0):
        self.p = poly.clean([c4, c3, c2, 1.0, 0.0]) if (c4 or c3 or c2) else [1.0, 0.0]
        self.coefficients = dict(c4=c4, c3=c3, c2=c2)
        dp = poly.derivative(self.p)
        self.turning_points = poly.sturm_count(dp, 0.0, 1.0) if len(dp) > 1 else 0
        if self.turning_points or poly.horner(dp, 1.0) <= 0:
            raise ValueError("This lens polynomial is not increasing on 0 ≤ r ≤ 1, so one true "
                             "radius would match several photo radii. Use smaller coefficients.")

    def seen_radius(self, r_true):
        """Root r of P(r) - r_true = 0 in [0, 1], per element (numerical)."""
        return poly.invert_monotone(self.p, r_true, 1.0)

    def equation(self, r_true):
        """The polynomial equation for one pixel radius."""
        return self.p[:-1] + [self.p[-1] - r_true]

    def seen_radius_exact(self, r_true):
        """Same root in closed form: Cardano for a cubic, Ferrari for a quartic."""
        q = self.equation(r_true)
        roots = {2: lambda: [complex(-q[1] / q[0])],
                 3: lambda: poly.solve_quadratic(*map(complex, q)),
                 4: lambda: poly.solve_cubic(*q),
                 5: lambda: poly.solve_quartic(*q)}[len(q)]()
        real = [z.real for z in roots if abs(z.imag) < 1e-7 and -1e-9 <= z.real <= 1 + 1e-9]
        if not real:
            raise ValueError("That radius lies outside the photo.")
        return min(real), roots


def _radial(img, radius_map, fill):
    h, w = img.shape[:2]
    cx, cy, R = (w - 1) / 2, (h - 1) / 2, math.hypot(w - 1, h - 1) / 2
    y, x = np.mgrid[0:h, 0:w].astype(float)
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy) / R
    k = radius_map(r) / np.where(r == 0, 1, r)
    return sample(img, cx + dx * k, cy + dy * k, fill)


def undistort(img, lens, fill=0.0):
    """Corrected pixel at r_true takes its value from the photo at the root r_seen."""
    top = poly.horner(lens.p, 1.0)
    def back(r):
        out = np.full(r.shape, 1e6)                 # beyond the photo -> fill colour
        ok = r <= top
        out[ok] = lens.seen_radius(r[ok])
        return out
    return _radial(np.asarray(img, float), back, fill)


def distort(img, lens, fill=0.0):
    """Simulate the lens: photo pixel at r_seen shows the scene at P(r_seen)."""
    return _radial(np.asarray(img, float), lambda r: poly.horner(lens.p, r), fill)


def calibrate(r_seen, r_true, quartic=False):
    """Fit lens coefficients to measured radius pairs by least squares."""
    s, t = np.asarray(r_seen, float), np.asarray(r_true, float)
    powers = (4, 3, 2) if quartic else (3,)
    if len(s) != len(t) or len(s) < len(powers):
        raise ValueError(f"At least {len(powers)} matching radius pairs are needed.")
    c = least_squares(np.column_stack([s ** k for k in powers]), t - s)
    return dict(zip([f"c{k}" for k in powers], map(float, c)))
