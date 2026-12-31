"""Reproduce every number and figure of the report:  python tools/experiments.py"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lae import eigen, imaging as im, polynomials as P, recognition as rec, scanner, systems, transforms as tf
from lae.verification import run

OUT = ROOT / "results"
RED, INK, BLUE, GREY = "#B3261E", "#1B2333", "#2F6DB5", "#8A93A3"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E4E7EC", "axes.axisbelow": True, "savefig.dpi": 170})
SETTINGS = {"Normal": dict(c3=0.18, noise=18.0, tilt=1.0), "Hard": dict(c3=0.35, noise=45.0, tilt=1.4)}
VARIANTS = ["All corrections", "No noise removal", "No lens correction", "No straightening (crop only)", "No corrections (crop only)"]
N = 60


def models():
    (X, y), test = rec.load_digits()
    T = rec.training_set(X, y)
    return rec.SvdSubspaces(*T), rec.EigenDigits(*T), test


def scan_job(job):
    setting, variant = job
    model, _, (X, y) = models()
    rng = np.random.default_rng(2026)
    kw = SETTINGS[setting]; right = codes = failed = 0
    for _ in range(N):
        i = rng.choice(len(X), 6, replace=False)
        photo, _ = scanner.photograph(scanner.make_page(X[i]), rng, **kw)
        lens = tf.Lens(kw["c3"]) if variant in VARIANTS[:2] + VARIANTS[3:4] else None
        lam = 0 if variant in (VARIANTS[1], VARIANTS[4]) else 1.0
        try:
            corners = None
            if "crop" in variant:                 # upright box around the page, no perspective
                g = systems.denoise(photo, 1.0)[0]
                c = scanner.find_page(tf.undistort(g, lens, 45.0) if lens else g)
                a, b = np.sort(c[:, 0]), np.sort(c[:, 1])
                x0, x1, y0, y1 = a[1], a[2], b[1], b[2]
                corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            d = scanner.scan(photo, model, lens, lam, corners, expected=6)["digits"]
        except ValueError:
            failed += 1; continue
        if len(d) == 6:
            right += int(np.sum(d == y[i])); codes += int(np.all(d == y[i]))
        else:
            failed += 1
    return setting, variant, right / (6 * N), codes / N, failed


FONTS = {"Segoe Print": ("segoepr.ttf", 90), "Ink Free": ("Inkfree.ttf", 100), "Comic Sans": ("comic.ttf", 90),
         "Arial": ("arial.ttf", 90), "Lucida Handwriting": ("LHANDW.TTF", 80), "Segoe Script": ("segoesc.ttf", 80)}


def font_job(name):
    """Digits that do not come from the data set: Windows typefaces, photographed."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/" + FONTS[name][0], FONTS[name][1])
    except OSError:
        return name, None
    svd, pca, _ = models(); rng = np.random.default_rng(7); n = 15; good = [0, 0]; per = np.zeros((10, 2), int)
    for _ in range(n):
        code = rng.integers(0, 10, 6); page = Image.new("L", (560, 200), 235); d = ImageDraw.Draw(page)
        for i, c in enumerate(code): d.text((30 + 88 * i, 30), str(c), fill=30, font=font)
        photo, _ = scanner.photograph(np.asarray(page, float), rng, c3=0, noise=10)
        for j, m in enumerate((svd, pca)):
            try: out = scanner.scan(photo, m, expected=6)["digits"]
            except ValueError: out = []
            hit = out == code if len(out) == 6 else np.zeros(6, bool)
            good[j] += int(np.sum(hit))
            if j == 0: np.add.at(per, (code, hit.astype(int)), 1)
    return name, good[0] / (6 * n), good[1] / (6 * n), per.tolist()


def save(f, name):
    f.savefig(OUT / f"{name}.png", bbox_inches="tight"); plt.close(f)


def main():
    OUT.mkdir(exist_ok=True); R = {}
    with ProcessPoolExecutor(4) as ex:
        jobs = [ex.submit(scan_job, (s, v)) for s in SETTINGS for v in VARIANTS]
        fonts = [ex.submit(font_job, k) for k in FONTS]
        svd, pca, (X, y) = models()
        # recognition
        R["accuracy"] = {m.name: float(np.mean(m.predict(X) == y)) for m in (svd, pca)}
        (A, b), _ = rec.load_digits(); T = rec.training_set(A, b)
        Rd = np.array([rec.normalise(rec.draw_digit(v)) for v in X])
        R["accuracy_redrawn"] = {m.name: float(np.mean(m.predict(Rd) == y)) for m in (svd, pca)}
        ks = [2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50]
        full = rec.SvdSubspaces(*T, k=64); U = full.U
        s_acc = []
        for k in ks:
            full.U = [u[:, :k] for u in U]; s_acc.append(float(np.mean(full.predict(X) == y)))
        p_acc = [float(np.mean(rec.EigenDigits(*T, k=k).predict(X) == y)) for k in ks]
        R["k_sweep"] = dict(k=ks, svd=s_acc, pca=p_acc)
        cm = np.zeros((10, 10), int); np.add.at(cm, (y, svd.predict(X)), 1); R["confusion"] = cm.tolist()
        f, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
        ax[0].plot(ks, 100 * np.array(s_acc), "o-", color=RED, label="SVD class subspaces"); ax[0].plot(ks, 100 * np.array(p_acc), "s-", color=BLUE, label="Eigen-digits + 3-NN")
        ax[0].set_xlabel("Basis vectors k"); ax[0].set_ylabel("Accuracy on 600 unseen digits (%)"); ax[0].legend(frameon=False)
        ax[1].imshow(np.where(cm == 0, np.nan, cm), cmap="Blues", vmin=0); ax[1].grid(False)
        for (i, j), v in np.ndenumerate(cm):
            if v: ax[1].text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > 30 else INK)
        ax[1].set_xticks(range(10)); ax[1].set_yticks(range(10)); ax[1].set_xlabel("Predicted (SVD, k = 12)"); ax[1].set_ylabel("True digit"); save(f, "recognition")
        # denoising
        g = im.grey(im.load((ROOT / "data/samples/china.jpg").read_bytes(), 480))
        noisy = np.clip(g + np.random.default_rng(0).normal(0, 25, g.shape), 0, 255)
        lams = [0, .25, .5, 1, 1.5, 2, 3, 4, 6]
        R["denoise"] = dict(lam=lams, psnr=[im.psnr(g, systems.denoise(noisy, l, tol=1e-6)[0]) for l in lams])
        h = {m: systems.denoise(noisy, 1.0, m, 1e-6)[1] for m in ("jacobi", "gauss-seidel")}
        R["sweeps"] = {m: len(v) for m, v in h.items()}
        f, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
        for m, c in (("jacobi", BLUE), ("gauss-seidel", RED)): ax[0].semilogy(range(1, len(h[m]) + 1), h[m], "o-", ms=3, color=c, label=m.title())
        ax[0].set_xlabel("Sweep"); ax[0].set_ylabel("Relative residual"); ax[0].legend(frameon=False)
        ax[1].plot(lams, R["denoise"]["psnr"], "o-", color=RED); ax[1].set_xlabel("λ"); ax[1].set_ylabel("PSNR (dB)"); save(f, "denoise")
        # compression
        a = im.grey(im.load((ROOT / "data/samples/china.jpg").read_bytes(), 256)); u, s, v = eigen.svd(a)
        rows = []
        for k in (5, 10, 20, 40, 60, 80):
            ak = eigen.low_rank(u, s, v, k)
            rows.append(dict(k=k, ratio=a.size / (k * (sum(a.shape) + 1)), energy=float(np.sum(s[:k] ** 2) / np.sum(s ** 2)), psnr=im.psnr(a, ak),
                             error=float(np.sqrt(np.sum((a - ak) ** 2))), formula=float(np.sqrt(np.sum(s[k:] ** 2)))))
        R["svd"] = dict(shape=a.shape, rows=rows)
        f, ax = plt.subplots(1, 4, figsize=(10, 2.2), layout="constrained")
        for x, k in zip(ax, (5, 20, 60, None)):
            x.imshow(a if k is None else eigen.low_rank(u, s, v, k), cmap="gray", vmin=0, vmax=255); x.axis("off"); x.set_title("Original" if k is None else f"k = {k}", fontsize=10)
        save(f, "svd")
        # lens equations
        lens = tf.Lens(0.2, -0.1, 0.08); r = np.linspace(.01, 1, 2000)
        t = time.perf_counter(); n = lens.seen_radius(r); t1 = time.perf_counter() - t
        t = time.perf_counter(); e = np.array([lens.seen_radius_exact(x)[0] for x in r]); t2 = time.perf_counter() - t
        eq = tf.Lens(.25).equation(.6)
        R["lens"] = dict(newton_ms=1e3 * t1, ferrari_ms=1e3 * t2, max_diff=float(np.max(abs(n - e))), newton_steps=len(P.newton(eq, .6)[1]) - 1,
                         bisection_steps=len(P.bisection(eq, 0, 1)[1]), root=tf.Lens(.25).seen_radius_exact(.6)[0])
        f, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained"); x = np.linspace(0, 1, 200); L = tf.Lens(.25)
        ax[0].plot(x, P.horner(L.p, x), color=RED, label="P(r) = 0.25r³ + r"); ax[0].plot(x, x, ":", color=GREY, label="No distortion"); ax[0].axhline(.6, color=INK, lw=.8)
        ax[0].plot(R["lens"]["root"], .6, "o", color=INK); ax[0].set_xlabel("Radius in photo r"); ax[0].set_ylabel("True radius"); ax[0].legend(frameon=False)
        for hist, c, nm in ((P.newton(eq, .6)[1], RED, "Newton-Raphson"), (P.bisection(eq, 0, 1)[1], BLUE, "Bisection")):
            ax[1].semilogy(range(len(hist)), np.maximum(np.abs(np.array(hist) - R["lens"]["root"]), 1e-17), "o-", ms=3, color=c, label=nm)
        ax[1].set_xlabel("Step"); ax[1].set_ylabel("Error"); ax[1].legend(frameon=False); save(f, "lens")
        # colour
        C, p, roots, _ = im.colour_pca(im.load((ROOT / "data/samples/flower.jpg").read_bytes(), 480))
        R["colour"] = dict(C=C.tolist(), p=p, roots=roots, numpy=np.linalg.eigvalsh(C)[::-1].tolist())
        # pipeline picture
        rng = np.random.default_rng(12); i = [int(np.flatnonzero(y == d)[k]) for k, d in enumerate((5, 0, 0, 0, 3, 2))]
        photo, _ = scanner.photograph(scanner.make_page(X[i]), rng, c3=.3, noise=30, tilt=1.2); o = scanner.scan(photo, svd, tf.Lens(.3), expected=6)
        R["pipeline_text"] = o["text"]
        f, ax = plt.subplots(2, 2, figsize=(9.5, 5.2), layout="constrained")
        for x, k, tt in zip(ax.ravel(), ("grey", "denoised", "undistorted", "page"), ("1. Photo", "2. Noise removed", "3. Lens corrected, corners found", f"4. Straightened, read as {o['text']}")):
            x.imshow(o[k], cmap="gray", vmin=0, vmax=255); x.axis("off"); x.set_title(tt, fontsize=10)
        q = np.vstack([o["corners"], o["corners"][:1]]); ax[1, 0].plot(q[:, 0], q[:, 1], "o-", color=RED, lw=1.2, ms=4); save(f, "pipeline")
        f, ax = plt.subplots(2, 6, figsize=(8, 2.8), layout="constrained")
        for j, x in enumerate(ax.ravel()): x.imshow(pca.all_vectors[:, j].reshape(8, 8), cmap="RdBu"); x.axis("off"); x.set_title(f"q{j + 1}", fontsize=9)
        save(f, "eigendigits")
        R["verification"] = [list(r) for r in run(0)]
        R["fonts"] = [r for r in (j.result() for j in fonts) if r[1] is not None]
        R["ablation"] = [j.result() for j in jobs]
    f, ax = plt.subplots(figsize=(8, 3.6), layout="constrained"); Y = np.arange(5)
    for o, (s, c) in zip((-.19, .19), (("Normal", BLUE), ("Hard", RED))):
        v = [100 * a[2] for a in R["ablation"] if a[0] == s]; ax.barh(Y + o, v, .36, color=c, label=s)
        for yy, z in zip(Y + o, v): ax.text(z + 1, yy, f"{z:.1f}", va="center", fontsize=9)
    ax.set_yticks(Y, VARIANTS); ax.invert_yaxis(); ax.set_xlim(0, 108); ax.set_xlabel("Digits read correctly (%)"); ax.legend(frameon=False, title="Photo", loc="upper left", bbox_to_anchor=(1, 1)); save(f, "ablation")
    (OUT / "results.json").write_text(json.dumps(R, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in R.items() if k not in ("verification", "confusion")}, indent=None))


if __name__ == "__main__":
    main()
