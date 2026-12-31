from views.common import *
from lae import transforms as tf, systems

header("Straighten a page", "Four page corners determine the perspective transformation: eight equations in eight unknowns.", 3, 4, 6)
rgb = pick_image(640, default=2)
h, w = rgb.shape[:2]
auto = st.toggle("Find the corners automatically", True, help="Works for a light page on a darker surface.")
found = None
if auto:
    try:
        g = systems.denoise(im.grey(rgb), 1.0)[0]
        found = scanner.find_page(g)
    except ValueError as e:
        st.warning(f"{e} Enter the corners below.")
start = found if found is not None else np.array([[w * .2, h * .2], [w * .8, h * .2], [w * .8, h * .8], [w * .2, h * .8]])
a, b = st.columns([3, 2])
with b:
    names = ["Top left", "Top right", "Bottom right", "Bottom left"]
    t = st.data_editor({"Corner": names, "x": start[:, 0].round(1).tolist(), "y": start[:, 1].round(1).tolist()},
                       disabled=["Corner"], hide_index=True, width="stretch", key=f"c{auto}{h}{w}{rgb.sum():.0f}")
    ow = int(st.number_input("Output width", 50, 1200, 560)); oh = int(st.number_input("Output height", 50, 1200, 200))
    method = st.radio("Solver", ["LU decomposition", "Gaussian elimination"], horizontal=True)
try:
    pts = np.column_stack([np.array(t["x"], float), np.array(t["y"], float)])
    if not np.isfinite(pts).all():
        raise ValueError("Fill in all eight coordinates.")
    A, rhs = tf.homography_system(pts, scanner.page_corners((oh, ow)))
    H = tf.homography(pts, scanner.page_corners((oh, ow)), "lu" if method[0] == "L" else "gauss")
    out = tf.warp(rgb, H, (oh, ow), fill=235.0)
except (ValueError, TypeError) as e:
    st.error(str(e)); st.stop()
f, ax = fig(6, 6 * h / w)
ax.imshow(im.to_uint8(rgb)); q = np.vstack([pts, pts[:1]])
ax.plot(q[:, 0], q[:, 1], "o-", color=RED, lw=1.5); ax.axis("off")
draw(a, f)
show(st, out, "Straightened page")
st.subheader("The linear system A h = b")
st.latex(r"\footnotesize " + latex_matrix(A, 1) + r"\,h=" + latex_matrix(rhs[:, None], 1))
c = st.columns(2)
c[0].latex("H=" + latex_matrix(H, 5))
h8 = H.ravel()[:8]
other = (systems.solve_gauss if method[0] == "L" else systems.solve_lu)(A, rhs)
c[1].metric("Residual ‖A h − b‖", f"{np.sqrt(np.sum((A @ h8 - rhs) ** 2)):.1e}")
c[1].metric("LU and Gaussian elimination differ by", f"{np.max(np.abs(h8 - other)):.1e}")
c[1].metric("det H", f"{systems.det(H):.4g}")
