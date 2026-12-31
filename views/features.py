from views.common import *
from lae import polynomials as P

header("Features and colours", "Eigenvalues show where an image has corners, which way a shape points and which colours carry its information.", 7, 8, 10)
rgb = pick_image()
g = im.grey(rgb)
t1, t2, t3 = st.tabs(["Corners", "Orientation of a shape", "Main colour axes"])
with t1:
    n = st.slider("Corners to show", 5, 150, 60)
    pts, ev = im.corners(g, n)
    a, b = st.columns([3, 2])
    f, ax = fig(6, 6 * g.shape[0] / g.shape[1])
    ax.imshow(im.to_uint8(rgb)); ax.axis("off")
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], s=26, facecolors="none", edgecolors=RED, linewidths=1.3)
    draw(a, f)
    b.latex(r"M=\begin{bmatrix}\sum G_x^2&\sum G_xG_y\\\sum G_xG_y&\sum G_y^2\end{bmatrix}")
    b.latex(r"\lambda^2-(\operatorname{tr}M)\lambda+\det M=0")
    b.write("Two large eigenvalues mean the brightness changes in every direction: a corner. One large value is an edge, none is a flat area.")
    if len(pts):
        b.dataframe({"x": pts[:8, 0], "y": pts[:8, 1], "λ₁": ev[:8, 0].round(1), "λ₂": ev[:8, 1].round(1)}, hide_index=True, width="stretch")
    else:
        b.info("No corners were found in this image.")
with t2:
    dark = st.radio("The shape is", ["darker than the background", "lighter than the background"], horizontal=True).startswith("d")
    mask = scanner.largest_blob((g < im.otsu(g)) == dark)
    try:
        c0, lam, V = im.principal_axes(mask)
    except ValueError as e:
        st.error(str(e)); st.stop()
    a, b = st.columns([3, 2])
    f, ax = fig(6, 6 * g.shape[0] / g.shape[1])
    ax.imshow(np.where(mask, 60, 235), cmap="gray", vmin=0, vmax=255); ax.axis("off")
    for k, col in ((0, RED), (1, BLUE)):
        v = V[:, k] * 2 * np.sqrt(max(lam[k], 0))
        ax.plot([c0[0] - v[0], c0[0] + v[0]], [c0[1] - v[1], c0[1] + v[1]], color=col, lw=2.5)
    draw(a, f)
    ang = np.degrees(np.arctan2(-V[1, 0], V[0, 0]))
    ang = (ang + 90) % 180 - 90
    b.metric("Direction of the long axis", f"{ang:.1f}°", help="Anticlockwise from horizontal")
    b.metric("Eigenvalues (px²)", f"{lam[0]:,.0f} and {lam[1]:,.0f}")
    b.write("The eigenvectors of the 2 × 2 covariance matrix of the pixel positions are the long (red) and short (blue) axes of the largest connected region.")
with t3:
    C, p, roots, V = im.colour_pca(rgb)
    a, b = st.columns(2)
    with a:
        st.latex("C=" + latex_matrix(C, 1))
        st.latex(r"\det(\lambda I-C)=" + poly_latex(p, r"\lambda") + "=0")
        total = max(sum(roots), 1e-12)
        st.dataframe({"Eigenvalue (Cardano)": [f"{r:,.3f}" for r in roots], "Share of variance": [f"{100 * r / total:.1f} %" for r in roots],
                      "R, G, B direction": [str(V[:, k].round(3).tolist()) for k in range(3)]}, hide_index=True, width="stretch")
        st.write(f"Check by Vieta: sum of roots {sum(roots):,.3f} and trace of C {np.trace(C):,.3f}.")
    v = V[:, 0] * (1 if V[:, 0].sum() >= 0 else -1)
    z = rgb.reshape(-1, 3) @ v
    lo, hi = np.percentile(z, [1, 99])
    show(b, ((z - lo) / max(hi - lo, 1e-9) * 255).reshape(g.shape), "Greyscale along the first colour axis: the single channel that keeps the most variance")
