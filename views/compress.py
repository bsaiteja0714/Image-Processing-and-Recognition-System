from views.common import *
from lae.eigen import svd, low_rank

header("Compress with SVD", "A picture is a sum of simple rank-1 layers, ordered by importance. Keeping the first few stores far fewer numbers.", 5, 10)
rgb = pick_image(256)


@st.cache_data(show_spinner="Computing the singular value decomposition…")
def factor(a):
    return [svd(a[:, :, i]) for i in range(3)]


F = factor(rgb)
h, w = rgb.shape[:2]
r = min(h, w)
k = st.slider("Layers to keep, k", 1, r, min(25, r))
out = np.dstack([low_rank(*f, k) for f in F])
compare(rgb, out, a=f"Rank {k}")
stored = k * (h + w + 1)
s = np.sqrt(sum(f[1] ** 2 for f in F))
energy = np.cumsum(s ** 2) / np.sum(s ** 2)
c = st.columns(4)
c[0].metric("Numbers stored per channel", f"{stored:,}", f"of {h * w:,}", delta_color="off", delta_arrow="off")
c[1].metric("Compression ratio", f"{h * w / stored:.2f} : 1")
c[2].metric("Energy kept", f"{100 * energy[k - 1]:.2f} %")
c[3].metric("PSNR", f"{im.psnr(rgb, out):.1f} dB")
if stored >= h * w:
    st.warning(f"At k = {k} the factors need at least as many numbers as the image, so nothing is saved.")
a, b = st.columns(2)
f, ax = fig()
ax.semilogy(range(1, r + 1), np.maximum(s, 1e-9), color=RED); ax.axvline(k, color=INK, lw=.8, ls="--")
ax.set_xlabel("Index i"); ax.set_ylabel("Singular value σᵢ"); draw(a, f)
f, ax = fig()
ax.plot(range(1, r + 1), 100 * energy, color=BLUE); ax.axvline(k, color=INK, lw=.8, ls="--")
ax.set_xlabel("Layers kept, k"); ax.set_ylabel("Energy kept (%)"); draw(b, f)
st.latex(r"A_k=\sum_{i=1}^{k}\sigma_i u_i v_i^{T},\qquad \|A-A_k\|_F=\sqrt{\sigma_{k+1}^2+\dots+\sigma_r^2}")
err = np.sqrt(np.sum((rgb - out) ** 2)); tail = np.sqrt(np.sum(s[k:] ** 2))
st.write(f"Check of the Eckart–Young error formula: measured error **{err:.6f}**, predicted from the discarded singular values **{tail:.6f}**.")
