from views.common import *
from lae import transforms as tf, systems
from lae.eigen import eigh

header("Rotate, scale, transform", "Build one 3 × 3 matrix from simple transformations. Its determinant tells whether the change can be undone.", 3, 6)
rgb = pick_image(360)
h, w = rgb.shape[:2]
c = st.columns(4)
deg = c[0].slider("Rotate (degrees, anticlockwise)", -180, 180, 25)
sx = c[1].slider("Scale x", 0.0, 2.5, 1.0, 0.05)
sy = c[2].slider("Scale y", 0.0, 2.5, 1.0, 0.05)
kx = c[3].slider("Shear x", -1.0, 1.0, 0.0, 0.05)
c = st.columns(4)
ky = c[0].slider("Shear y", -1.0, 1.0, 0.0, 0.05)
tx = c[1].slider("Move x (pixels)", -w // 2, w // 2, 0)
ty = c[2].slider("Move y (pixels)", -h // 2, h // 2, 0)
flip = c[3].selectbox("Reflect", ["None", "Left–right", "Top–bottom"])
F = tf.scaling(-1 if flip[0] == "L" else 1, -1 if flip[0] == "T" else 1)
A = tf.rotation(deg) @ tf.shear(kx, ky) @ tf.scaling(sx, sy) @ F
M = tf.translation(tx, ty) @ tf.about_centre(A, w, h)
d = systems.det(M)
try:
    out = tf.warp(rgb, M, fill=255.0)
except systems.SingularMatrixError as e:
    st.error(f"{e} Change a scale or shear value.")
    st.latex("M=" + latex_matrix(M))
    st.stop()
compare(rgb, out, a="Transformed")

a, b = st.columns([1, 1])
Minv = systems.inverse(M)
with a:
    st.latex("M=T\\,R\\,K\\,S\\,F=" + latex_matrix(M))
    st.latex("M^{-1}=" + latex_matrix(Minv))
    c = st.columns(2)
    c[0].metric("det M", f"{d:.4f}", help="Area scale factor. A negative value means the image is mirrored.")
    c[1].metric("Largest error in M·M⁻¹ = I", f"{np.max(np.abs(M @ Minv - np.eye(3))):.1e}")
    st.write(f"Every region becomes **{abs(d):.2f} times** its original area" + (" and is mirrored." if d < 0 else "."))
f, ax = fig(4.5, 4.5)
sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
B = A[:2, :2]
im2 = sq @ B.T
ax.fill(sq[:, 0], sq[:, 1], color=BLUE, alpha=.18); ax.plot(sq[:, 0], sq[:, 1], color=BLUE, label="Unit square")
ax.fill(im2[:, 0], im2[:, 1], color=RED, alpha=.18); ax.plot(im2[:, 0], im2[:, 1], color=RED, label="After M")
for v, n in ((B[:, 0], "M e₁"), (B[:, 1], "M e₂")):
    ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5)); ax.text(*(v * 1.08), n)
ax.set_aspect("equal"); ax.invert_yaxis(); ax.legend(frameon=False); ax.set_title("Effect on the basis vectors (y points down)", fontsize=10)
draw(b, f)

st.subheader("Undo it with the inverse matrix")
back = tf.warp(out, Minv, fill=255.0)
seen = tf.warp(tf.warp(np.ones((h, w)), M), Minv) > 0.999
c = st.columns(2)
show(c[0], back, "Recovered by M⁻¹")
if seen.any():
    c[1].metric("PSNR inside the recovered area", f"{im.psnr(rgb[seen], back[seen]):.1f} dB")
c[1].write("The matrix is inverted exactly. The small remaining difference comes from interpolating between pixels twice; "
           "parts pushed outside the frame are lost.")
