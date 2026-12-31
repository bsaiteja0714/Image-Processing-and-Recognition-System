from views.common import *
from lae import polynomials as P, transforms as tf

header("Correct the lens", "A lens moves each point along its radius. Finding where a pixel really came from means solving a polynomial equation.", 7, 8, 9)
st.latex(r"P(r)=c_4r^4+c_3r^3+c_2r^2+r=r_{\text{true}}")
st.caption("r is the radius in the photo and r_true the correct radius, both divided by half the image diagonal.")
with st.sidebar:
    st.subheader("Task")
    mode = st.radio("Photo", ["Simulate distortion, then correct it", "Correct my uploaded photo"])
rgb = pick_image(400)
c = st.columns(3)
c3 = c[0].slider("c₃", -0.30, 0.60, 0.25, 0.01)
c2 = c[1].slider("c₂", -0.30, 0.30, 0.0, 0.01)
c4 = c[2].slider("c₄", -0.20, 0.30, 0.0, 0.01, help="Not 0: the equation is a quartic, solved by Ferrari's method.")

with st.expander("Measure the coefficients from a printed ruler or grid"):
    st.write("Enter radii measured in the photo and their true values (both between 0 and 1). The coefficients are the least-squares solution of a linear system.")
    t = st.data_editor({"r in photo": [0.2, 0.4, 0.6, 0.8, 1.0], "true r": [0.202, 0.416, 0.654, 0.928, 1.25]}, num_rows="dynamic", width="stretch")
    quart = st.checkbox("Fit c₂, c₃ and c₄ (otherwise c₃ only)")
    try:
        a = np.array(t["r in photo"], float), np.array(t["true r"], float)
        if not np.isfinite(np.concatenate(a)).all():
            raise ValueError("Fill in every cell with a number.")
        fit = tf.calibrate(*a, quart)
        st.success("Set the sliders to: " + ",  ".join(f"{k} = {v:.4f}" for k, v in fit.items()))
    except (ValueError, TypeError) as e:
        st.error(str(e) or "Fill in every cell with a number.")

try:
    lens = tf.Lens(c3, c2, c4)
except ValueError as e:
    st.error(str(e)); st.stop()
if mode.startswith("Sim"):
    bad = tf.distort(rgb, lens, 255.0)
    out = tf.undistort(bad, lens, 255.0)
    k = st.columns(3)
    show(k[0], rgb, "Original"); show(k[1], bad, "Through the lens"); show(k[2], out, "Corrected")
    ok = np.zeros(rgb.shape[:2], bool); h, w = ok.shape; ok[h // 6:-h // 6, w // 6:-w // 6] = True
    st.write(f"PSNR against the original, central area: **{im.psnr(rgb[ok], bad[ok]):.1f} dB** before and **{im.psnr(rgb[ok], out[ok]):.1f} dB** after correction.")
else:
    compare(rgb, tf.undistort(rgb, lens, 255.0), a="Corrected")

st.subheader("The equation for one pixel")
rt = st.slider("True radius of the pixel", 0.05, float(round(P.horner(lens.p, 1.0) - 0.005, 2)), 0.6, 0.01)
eq = lens.equation(rt)
st.latex(poly_latex(eq) + "=0")
exact, roots = lens.seen_radius_exact(rt)
nr, hn = P.newton(eq, rt)
bi, hb = P.bisection(eq, 0.0, 1.0)
a, b = st.columns(2)
with a:
    names = {2: "Linear", 3: "Quadratic formula", 4: "Cardano", 5: "Ferrari"}
    st.dataframe({"Method": [names[len(eq)] + " (exact formula)", "Newton–Raphson", "Bisection"],
                  "Root r": [f"{v:.12f}" for v in (exact, nr, bi)],
                  "Steps": ["–", str(len(hn) - 1), str(len(hb))],
                  "|P(r) − r_true|": [f"{abs(P.horner(eq, v)):.1e}" for v in (exact, nr, bi)]}, hide_index=True, width="stretch")
    pos, neg = P.descartes(eq)
    st.markdown(f"**All roots:** {',  '.join(f'{z.real:.4f}' + (f' {z.imag:+.4f}i' if abs(z.imag) > 1e-9 else '') for z in roots)}")
    st.markdown(f"**Descartes' rule:** at most {pos} positive and {neg} negative real root(s).  \n"
                f"**Sturm's theorem:** exactly {P.sturm_count(eq, 0, 1)} root in (0, 1], so the pixel is unambiguous.")
    v, s = P.vieta(eq), P.symmetric_functions(roots)
    st.dataframe({"Vieta": [f"Σ of products of {k + 1} root(s)" for k in range(len(v))],
                  "From coefficients": [f"{x + 0.0:.8f}" for x in v], "From roots": [f"{complex(x).real:.8f}" for x in s]}, hide_index=True, width="stretch")
    R = np.hypot(rgb.shape[0] - 1, rgb.shape[1] - 1) / 2
    st.write(f"In pixels (all roots multiplied by R = {R:.1f}) the root is {exact * R:.2f}, from the transformed equation:")
    st.latex(poly_latex(P.scale_roots(eq, R), "x") + "=0")
f, ax = fig(5, 3.4)
x = np.linspace(0, 1, 200)
ax.plot(x, P.horner(lens.p, x), color=RED, label="P(r)"); ax.plot(x, x, color=GREY, ls=":", label="no distortion")
ax.axhline(rt, color=INK, lw=.8); ax.plot(exact, rt, "o", color=INK); ax.annotate(f"r = {exact:.4f}", (exact, rt), xytext=(6, -14), textcoords="offset points")
ax.set_xlabel("Radius in photo, r"); ax.set_ylabel("True radius"); ax.legend(frameon=False)
draw(b, f)
f, ax = fig(5, 2.8)
ax.semilogy(range(len(hn)), np.maximum(np.abs(np.array(hn) - exact), 1e-17), "o-", color=RED, label="Newton–Raphson")
ax.semilogy(range(1, len(hb) + 1), np.maximum(np.abs(np.array(hb) - exact), 1e-17), color=BLUE, label="Bisection")
ax.set_xlabel("Step"); ax.set_ylabel("Error"); ax.legend(frameon=False)
draw(b, f)
