"""The application: photo of a handwritten code -> digits. Uses every module."""
import numpy as np
from . import imaging as im, transforms as tf, systems
from .recognition import draw_digit, normalise

PAGE_H, PAGE_W = 200, 560


def make_page(digits):
    """Clean page (dark ink on paper) with evenly spaced digits."""
    page = np.full((PAGE_H, PAGE_W), 235.0)
    step = (PAGE_W - 40) / len(digits)
    size = int(min(96, step))
    for i, v in enumerate(digits):
        x, y = int(20 + step * i + (step - size) / 2), (PAGE_H - size) // 2
        page[y:y + size, x:x + size] -= 195 * draw_digit(v, size)
    return page


def photograph(page, rng, c3=0.18, noise=18.0, tilt=1.0, shape=(420, 640)):
    """Simulate a bad photo: perspective, lens distortion, sensor noise.
    Returns (photo, true corners in the undistorted frame)."""
    h, w = shape
    jx, jy = rng.uniform(-28, 28, 4) * tilt, rng.uniform(-28, 28, 4) * tilt
    base = np.array([[95, 125], [545, 125], [545, 295], [95, 295]], float)
    a = np.radians(rng.uniform(-9, 9) * tilt)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (base - [w / 2, h / 2]) @ R.T + [w / 2, h / 2] + np.column_stack([jx, jy])
    H = tf.homography(page_corners(page.shape), pts)
    scene = tf.warp(page, H, shape, fill=45.0)
    shot = tf.distort(scene, tf.Lens(c3), fill=45.0) if c3 else scene
    return np.clip(shot + rng.normal(0, noise, shape), 0, 255), pts


def page_corners(shape=(PAGE_H, PAGE_W)):
    h, w = shape
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def largest_blob(mask):
    """Largest 4-connected region, by propagating row runs with union-find."""
    parent, runs, prev = [], [], []
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for y, row in enumerate(mask):
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        cur = []
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            i = len(parent)
            parent.append(i)
            for ps, pe, pi in prev:
                if ps < e and s < pe:
                    parent[find(i)] = find(pi)
            cur.append((s, e, i)); runs.append((y, s, e, i))
        prev = cur
    area = {}
    for y, s, e, i in runs:
        area[find(i)] = area.get(find(i), 0) + e - s
    out = np.zeros(mask.shape, bool)
    if area:
        best = max(area, key=area.get)
        for y, s, e, i in runs:
            if find(i) == best:
                out[y, s:e] = True
    return out


def find_page(g):
    """Corners (TL, TR, BR, BL) of the bright page: extreme points of x+y and x-y."""
    m = largest_blob(g > im.otsu(g))
    if m.mean() < 0.05:
        raise ValueError("No bright page was found. Photograph white paper on a dark surface, or type the corners.")
    y, x = np.nonzero(m)
    s, d = x + y, x - y
    i = [np.argmin(s), np.argmax(d), np.argmax(s), np.argmin(d)]
    return np.column_stack([x[i], y[i]]).astype(float)


def segment(page, expected=None):
    """Split a flat page into digit masks using column sums of the ink matrix."""
    h, w = page.shape
    m = max(4, int(0.04 * h))
    inner = page[m:h - m, m:w - m]
    # ink must be clearly darker than the paper: guards against thresholding noise
    paper, t = float(np.median(inner)), im.otsu(inner)
    if paper - float(inner[inner <= t].mean() if (inner <= t).any() else paper) < 40:
        raise ValueError("The page looks blank: no dark handwriting was found.")
    ink = inner < t
    noise = im.convolve(ink.astype(float), np.ones((3, 3))) >= 4      # drop specks
    ink &= noise
    d = np.diff(np.concatenate([[0], (ink.sum(axis=0) > 0).astype(int), [0]]))
    spans = [list(p) for p in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
    spans = [p for p in spans if ink[:, p[0]:p[1]].sum() >= 0.0004 * ink.size]
    while len(spans) > 1:
        gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
        i = int(np.argmin(gaps))
        if gaps[i] <= 3 or (expected and len(spans) > expected):
            spans[i:i + 2] = [[spans[i][0], spans[i + 1][1]]]
        else:
            break
    if not spans:
        raise ValueError("No digits were found on the page.")
    if len(spans) > 20:
        raise ValueError("More than 20 separate marks were found; this does not look like a handwritten code.")
    return ink, [(a, b, ink[:, a:b]) for a, b in spans]


def scan(photo, model, lens=None, lam=1.0, corners=None, rectify=True, expected=None, size=(PAGE_H, PAGE_W)):
    """Run the whole chain and keep every intermediate result for display."""
    out = {"grey": im.grey(photo)}
    g = out["grey"]
    if lam:
        g, out["residuals"] = systems.denoise(g, lam)
    out["denoised"] = g
    if lens is not None:
        g = tf.undistort(g, lens, fill=float(np.percentile(g, 5)))
    out["undistorted"] = g
    if rectify:
        out["corners"] = np.asarray(corners, float) if corners is not None else find_page(g)
        out["H"] = tf.homography(out["corners"], page_corners(size))
        g = tf.warp(g, out["H"], size, fill=235.0)
    out["page"] = g
    out["ink"], out["segments"] = segment(g, expected)
    out["vectors"] = np.array([normalise(s) for _, _, s in out["segments"]])
    out["scores"] = model.scores(out["vectors"])
    out["digits"] = np.argmax(out["scores"], axis=1)
    out["text"] = "".join(map(str, out["digits"]))
    return out
