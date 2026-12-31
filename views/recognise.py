from views.common import *
from lae import vectors

header("Recognise a digit", "A digit is a vector with 64 entries. It is compared with bases learned from 1,197 examples.", 1, 5, 10)
_, (Xt, yt) = digits()
M = models(); E, S = M["Eigen-digits + nearest neighbours"], M["SVD class subspaces"]
with st.sidebar:
    src = st.radio("Digit", ["Unseen sample", "Upload a picture"])
    if src[0] == "U" and src.startswith("Un"):
        i = int(st.number_input("Sample number", 0, len(Xt) - 1, 7)); x, truth = Xt[i], int(yt[i])
    else:
        up = st.file_uploader("One dark digit on light paper", type=["png", "jpg", "jpeg", "bmp", "webp"])
        truth = None
        if up is None:
            st.info("Upload a picture of one digit."); st.stop()
        try:
            _, parts = scanner.segment(im.grey(im.load(up.getvalue(), 400)), 1)
            x = rec.normalise(parts[0][2])
        except ValueError as e:
            st.error(str(e)); st.stop()
pe, ps = int(E.predict(x)[0]), int(S.predict(x)[0])
a, b, c = st.columns(3)
heat(a, x.reshape(8, 8), "The digit as an 8 × 8 matrix", cmap="gray_r", vmin=0, vmax=16)
b.metric("SVD class subspaces", ps); b.metric("Eigen-digits + nearest neighbours", pe)
if truth is not None:
    b.metric("True label", truth)
if pe != ps:
    b.warning("The two methods disagree, so this digit is doubtful.")
R = S.residuals(x)[0]
f, ax = fig(4, 4)
ax.barh(range(10), R, color=[RED if d == ps else "#C3C9D3" for d in range(10)]); ax.set_yticks(range(10)); ax.invert_yaxis()
ax.set_xlabel("Relative distance to the subspace"); ax.set_ylabel("Digit"); ax.set_title("Smallest distance wins", fontsize=10)
draw(c, f)

st.subheader("Rebuild the digit from eigen-digits")
k = st.slider("Basis vectors used", 1, 64, 30)
Q = E.all_vectors[:, :k]
z = x - E.mean
rebuilt = E.mean + Q @ (Q.T @ z)
c = st.columns([1, 1, 2])
heat(c[0], rebuilt.reshape(8, 8), f"Projection on {k} vectors", cmap="gray_r", vmin=0, vmax=16)
c[1].metric("Cosine similarity to the original", f"{vectors.cosine(x, rebuilt):.4f}")
c[1].metric("Distance ‖x − x̂‖", f"{vectors.distance(x, rebuilt):.3f}")
c[1].metric("Variance explained in training", f"{100 * np.sum(E.values[:k]) / np.sum(E.values):.1f} %")
f, axs = plt.subplots(2, 6, figsize=(6, 2.3), layout="constrained")
for j, ax in enumerate(axs.ravel()):
    ax.imshow(E.all_vectors[:, j].reshape(8, 8), cmap="RdBu"); ax.axis("off"); ax.set_title(f"q{j + 1}", fontsize=8)
draw(c[2], f)
c[2].caption("The first 12 eigen-digits: orthonormal vectors that form the basis.")
