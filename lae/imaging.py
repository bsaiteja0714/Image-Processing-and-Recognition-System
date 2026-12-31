"""Module 2 - an image is a matrix; plus feature extraction (Module 10)."""
import io
import math
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from . import polynomials as poly
from .eigen import eigh

MAX_BYTES = 15 * 1024 * 1024
LUMA = np.array([0.299, 0.587, 0.114])


def load(data, max_side=640):
    """Bytes -> float RGB matrix in 0..255, validated and reduced to max_side."""
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("The file is larger than 15 MB.")
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 60_000_000:
            raise ValueError("The image has more than 60 megapixels.")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("This file is not a readable image. Use PNG, JPG or BMP.") from None
    if min(im.size) < 8:
        raise ValueError("The image must be at least 8 × 8 pixels.")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(im, float)


def to_uint8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def grey(rgb, weights=LUMA):
    """Weighted sum of the channel matrices: G = wr R + wg G + wb B."""
    rgb = np.asarray(rgb, float)
    return rgb if rgb.ndim == 2 else rgb @ np.asarray(weights, float)


def point_op(a, contrast=1.0, brightness=0.0):
    """alpha A + beta J, about mid-grey so contrast does not change brightness."""
    return np.clip(contrast * (np.asarray(a, float) - 128) + 128 + brightness, 0, 255)


KERNELS = {
    "Box blur": np.ones((3, 3)) / 9,
    "Gaussian blur": np.outer([1, 2, 1], [1, 2, 1]) / 16,
    "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "Laplacian (edges)": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
    "Emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], float),
}
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)


def convolve(a, K):
    """(A*K)_ij = sum K_mn A_(i-m, j-n), edges replicated."""
    a, K = np.asarray(a, float), np.asarray(K, float)
    if K.ndim != 2 or K.shape[0] % 2 == 0 or K.shape[1] % 2 == 0:
        raise ValueError("The kernel must be 2-D with odd side lengths.")
    r, c = K.shape[0] // 2, K.shape[1] // 2
    P = np.pad(a, ((r, r), (c, c)), mode="edge")
    out, F = np.zeros_like(a), K[::-1, ::-1]
    for i in range(K.shape[0]):
        for j in range(K.shape[1]):
            if F[i, j]:
                out += F[i, j] * P[i:i + a.shape[0], j:j + a.shape[1]]
    return out


def gradients(a):
    return convolve(a, SOBEL_X[:, ::-1]) / 8, convolve(a, SOBEL_X.T[::-1]) / 8


def edge_strength(a):
    gx, gy = gradients(a)
    return np.sqrt(gx ** 2 + gy ** 2)


def otsu(a):
    """Threshold that maximises the between-class variance."""
    h = np.bincount(to_uint8(a).ravel(), minlength=256).astype(float)
    p, g = h / h.sum(), np.arange(256)
    w, m = np.cumsum(p), np.cumsum(p * g)
    den = w * (1 - w)
    v = np.where(den > 1e-12, (m[-1] * w - m) ** 2 / np.where(den > 1e-12, den, 1), 0)
    best = np.flatnonzero(v >= v.max() - 1e-12)
    return float(best.mean()) + 0.5


def colour_pca(rgb):
    """Eigenvalues of the 3x3 colour covariance as roots of its characteristic cubic.
    Returns covariance, cubic, roots (Cardano), and eigenvectors (Jacobi)."""
    X = np.asarray(rgb, float).reshape(-1, 3)
    X = X - X.mean(axis=0)
    C = X.T @ X / max(len(X) - 1, 1)
    p = poly.characteristic_polynomial(C)
    roots = sorted((z.real for z in poly.solve_cubic(*p)), reverse=True)
    return C, p, roots, eigh(C)[1]


def corners(a, count=60, k=0.05):
    """Harris corners. M = [[Sxx,Sxy],[Sxy,Syy]] per pixel; a corner has two large
    eigenvalues, i.e. det M - k (trace M)^2 is large. Returns (points, eigenvalues)."""
    gx, gy = gradients(a)
    def smooth(z):
        for _ in range(3):
            z = convolve(z, KERNELS["Gaussian blur"])
        return z
    xx, yy, xy = smooth(gx * gx), smooth(gy * gy), smooth(gx * gy)
    tr, dt = xx + yy, xx * yy - xy * xy
    R = dt - k * tr ** 2
    P = np.pad(R, 2, mode="constant", constant_values=-np.inf)
    local = np.max([P[i:i + R.shape[0], j:j + R.shape[1]] for i in range(5) for j in range(5)], axis=0)
    keep = (R == local) & (R > 0.01 * max(R.max(), 1e-9))
    keep[:3] = keep[-3:] = False
    keep[:, :3] = keep[:, -3:] = False
    y, x = np.nonzero(keep)
    o = np.argsort(-R[y, x])[:count]
    y, x = y[o], x[o]
    s = np.sqrt(np.maximum(tr[y, x] ** 2 - 4 * dt[y, x], 0))     # roots of l^2 - tr l + det
    return np.column_stack([x, y]), np.column_stack([(tr[y, x] + s) / 2, (tr[y, x] - s) / 2])


def principal_axes(mask):
    """Centre, eigenvalues and eigenvectors of the spread of the marked pixels."""
    y, x = np.nonzero(mask)
    if len(x) < 3:
        raise ValueError("There are not enough marked pixels to measure an orientation.")
    X = np.column_stack([x, y]).astype(float)
    c = X.mean(axis=0)
    w, V = eigh((X - c).T @ (X - c) / len(X))
    return c, w, V


def psnr(a, b):
    m = float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))
    return math.inf if m == 0 else 10 * math.log10(255 ** 2 / m)
