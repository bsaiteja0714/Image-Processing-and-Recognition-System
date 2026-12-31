from views.common import *
from lae import vectors, spaces

header("Image as a matrix", "Every pixel is a number, so brightness, contrast and filters are matrix operations.", 1, 2, 5)
rgb = pick_image()
g = im.grey(rgb)
op = st.selectbox("Operation", ["Greyscale", "Brightness and contrast", "Negative"] + list(im.KERNELS) + ["Edge strength (Sobel)"])
if op == "Greyscale":
    c = st.columns(3)
    w = np.array([c[i].slider(f"{n} weight", 0.0, 1.0, v, 0.01) for i, (n, v) in enumerate(zip(("Red", "Green", "Blue"), im.LUMA.round(2)))])
    if w.sum() == 0:
        st.error("At least one weight must be above 0."); st.stop()
    w = w / w.sum()
    out, formula = im.grey(rgb, w), rf"G={w[0]:.2f}\,R+{w[1]:.2f}\,G+{w[2]:.2f}\,B"
elif op == "Brightness and contrast":
    c = st.columns(2)
    al, be = c[0].slider("Contrast α", 0.0, 3.0, 1.3, 0.05), c[1].slider("Brightness β", -120, 120, 15)
    out, formula = im.point_op(rgb, al, be), rf"B={al:.2f}\,(A-128J)+({128 + be})\,J"
elif op == "Negative":
    out, formula = 255 - rgb, r"B=255J-A"
elif op in im.KERNELS:
    K = im.KERNELS[op]
    out, formula = im.convolve(g, K), "K=" + latex_matrix(K)
    if op.startswith("Lap"):
        out = np.abs(out) * 3
else:
    e = im.edge_strength(g)
    out, formula = e * 255 / max(e.max(), 1e-9), r"|\nabla G|=\sqrt{G_x^2+G_y^2}"
compare(rgb, out)
st.latex(formula)

st.subheader("Look at the numbers")
h, w = g.shape
c = st.columns(2)
i, j = c[0].slider("Row", 0, h - 8, h // 3), c[1].slider("Column", 0, w - 8, w // 3)
c = st.columns(2)
og = im.grey(out)
heat(c[0], g[i:i + 8, j:j + 8], f"Original, rows {i}–{i + 7}, columns {j}–{j + 7}", vmin=0, vmax=255)
heat(c[1], np.clip(og[i:i + 8, j:j + 8], 0, 255), "Processed, same block", vmin=0, vmax=255)

st.subheader("The two images as vectors")
c = st.columns(4)
c[0].metric("Vector length (pixels)", f"{g.size:,}")
c[1].metric("Norm ‖a‖", f"{vectors.norm(g):,.0f}")
c[2].metric("Cosine similarity", f"{vectors.cosine(g, og):.4f}")
c[3].metric("Rank of the 8 × 8 block", spaces.rank(g[i:i + 8, j:j + 8], 1e-6))
