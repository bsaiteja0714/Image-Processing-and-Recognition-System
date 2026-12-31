from views.common import *
from lae import systems

header("Remove noise", "Each clean pixel should be close to the measured pixel and to its neighbours. That gives one linear equation per pixel.", 4)
g0 = im.grey(pick_image())
c = st.columns(3)
sigma = c[0].slider("Noise to add (σ)", 0, 60, 25)
lam = c[1].slider("Smoothing strength λ", 0.0, 6.0, 1.0, 0.1)
method = c[2].radio("Method", ["Gauss-Seidel", "Jacobi"], horizontal=True).lower()
noisy = np.clip(g0 + np.random.default_rng(0).normal(0, sigma, g0.shape), 0, 255)
out, _ = systems.denoise(noisy, lam, method)
compare(noisy, out, "Noisy", "Cleaned")
c = st.columns(3)
c[0].metric("Unknowns", f"{g0.size:,}")
if sigma:
    c[1].metric("PSNR before", f"{im.psnr(g0, noisy):.1f} dB")
    c[2].metric("PSNR after", f"{im.psnr(g0, out):.1f} dB", f"{im.psnr(g0, out) - im.psnr(g0, noisy):+.1f} dB")
st.latex(r"(I+\lambda L)\,x=b\qquad (1+\lambda d_i)\,x_i-\lambda\sum_{j\sim i}x_j=b_i")
st.write("Here d is the number of neighbours of pixel i. Because 1 + λd > λd, the matrix is strictly diagonally dominant, "
         "so both iterations are guaranteed to converge.")
a, b = st.columns(2)
f, ax = fig()
for name, col in (("jacobi", BLUE), ("gauss-seidel", RED)):
    hist = systems.denoise(noisy, lam, name, 1e-6, 200)[1]
    ax.semilogy(range(1, len(hist) + 1), np.maximum(hist, 1e-17), color=col, label=f"{name.title()}: {len(hist)} sweeps")
ax.set_xlabel("Sweep"); ax.set_ylabel("Relative residual"); ax.legend(frameon=False); ax.set_title("Convergence to 10⁻⁶", fontsize=10)
draw(a, f)
b.markdown("**Check against a direct method**")
n = 10
patch = noisy[:n, :n]
A = systems.smoothing_matrix(n, n, lam)
direct = systems.solve_lu(A, patch.ravel())
it = systems.denoise(patch, lam, method, 1e-12, 5000)[0].ravel()
b.write(f"The same equations for the top-left {n} × {n} block form a dense {n * n} × {n * n} matrix. LU decomposition and the iteration agree to")
b.metric("Largest difference", f"{np.max(np.abs(direct - it)):.1e}")
b.write(f"Strictly diagonally dominant: **{'yes' if systems.is_diagonally_dominant(A) else 'no'}**")
