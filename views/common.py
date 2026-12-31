"""Shared pieces of the interface."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from lae import imaging as im, recognition as rec, scanner  # noqa: E402
from lae.modules import tag  # noqa: E402

RED, INK, BLUE, GREY = "#B3261E", "#1B2333", "#2F6DB5", "#8A93A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": "#E4E7EC", "axes.axisbelow": True})


def header(title, text, *modules):
    st.title(title)
    st.write(text)
    if modules:
        st.caption(tag(*modules))


@st.cache_data
def digits():
    return rec.load_digits()


@st.cache_resource(show_spinner="Training on 1,197 handwritten digits…")
def models():
    (X, y), _ = rec.load_digits()
    A, b = rec.training_set(X, y)
    return {m.name: m for m in (rec.SvdSubspaces(A, b), rec.EigenDigits(A, b))}


@st.cache_data
def simulated(code, seed, tilt, c3, noise):
    _, (X, y) = digits()
    rng = np.random.default_rng(seed)
    pick = [X[rng.choice(np.flatnonzero(y == int(c)))] for c in code]
    return scanner.photograph(scanner.make_page(pick), rng, c3=c3, noise=noise, tilt=tilt)[0]


@st.cache_data
def _load(data, side):
    return im.load(data, side)


SAMPLES = {"Temple (photo)": "china.jpg", "Flower (photo)": "flower.jpg", "Handwritten code (simulated photo)": None}


def pick_image(side=480, default=0):
    """Sidebar image chooser. Always returns an RGB float matrix, or stops the page."""
    with st.sidebar:
        st.subheader("Image")
        up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "webp"],
                              help="PNG, JPG, BMP or WebP, up to 15 MB. Large images are reduced for speed.")
        name = st.selectbox("Or use a sample", list(SAMPLES), index=default, disabled=up is not None)
    if up is not None:
        try:
            return _load(up.getvalue(), side)
        except ValueError as e:
            st.error(str(e))
            st.stop()
    if SAMPLES[name]:
        return _load((ROOT / "data" / "samples" / SAMPLES[name]).read_bytes(), side)
    g = simulated("500032", 9, 1.0, 0.18, 18.0)
    return np.repeat(g[:, :, None], 3, axis=2)


def show(col, a, caption):
    col.image(im.to_uint8(a), caption=caption, width="stretch")


def compare(before, after, b="Original", a="Processed"):
    c = st.columns(2)
    show(c[0], before, f"{b} ({before.shape[1]} × {before.shape[0]})")
    show(c[1], after, f"{a} ({after.shape[1]} × {after.shape[0]})")


def latex_matrix(M, d=3):
    def f(v):
        v = 0.0 if abs(v) < 10 ** -d / 2 else v
        return f"{v:.{d}f}".rstrip("0").rstrip(".") if abs(v) < 1e5 else f"{v:.3g}"
    return r"\begin{bmatrix}" + r"\\".join(" & ".join(f(v) for v in r) for r in np.atleast_2d(M)) + r"\end{bmatrix}"


def fig(w=5, h=3):
    return plt.subplots(figsize=(w, h), layout="constrained")


def draw(where, f):
    where.pyplot(f, width="stretch")
    plt.close(f)


def heat(where, M, title, fmt="{:.0f}", cmap="gray", vmin=None, vmax=None):
    f, ax = fig(4.2, 4.2)
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    lo, hi = (np.min(M) if vmin is None else vmin), (np.max(M) if vmax is None else vmax)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                color="black" if ((v - lo) > 0.5 * max(hi - lo, 1e-9)) != cmap.endswith("_r") else "white")
    ax.set_title(title, fontsize=10); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
    draw(where, f)


def poly_latex(p, x="r"):
    n, out = len(p) - 1, []
    for i, c in enumerate(p):
        if abs(c) < 1e-12:
            continue
        k = n - i
        t = "" if k == 0 else x if k == 1 else f"{x}^{{{k}}}"
        m = f"{abs(c):.5g}"
        if "e" in m:
            a, b = m.split("e"); m = rf"{a}\times10^{{{int(b)}}}"
        m = "" if m == "1" and k else m
        out.append(("-" if c < 0 else "+" if out else "") + m + t)
    return "".join(out) or "0"
