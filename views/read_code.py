from views.common import *
from lae.transforms import Lens

header("Read a handwritten code",
       "A postal or exam-form code is photographed at an angle, through an imperfect lens, in poor light. "
       "The system repairs the photo step by step with linear algebra and then reads the digits.")

with st.sidebar:
    st.subheader("Photo")
    source = st.radio("Source", ["Simulate a bad photo", "Upload my photo"])
    if source.startswith("Sim"):
        code = st.text_input("Code to write", "500032", max_chars=10, help="1 to 10 digits. Unseen handwriting samples are used.")
        seed = int(st.number_input("Handwriting and camera position", 0, 9999, 9, help="Change the number for different handwriting and a different tilt."))
        tilt = st.slider("Camera tilt", 0.0, 1.5, 1.0, 0.1)
        c3_true = st.slider("Lens distortion c₃", 0.0, 0.40, 0.18, 0.02)
        noise = st.slider("Sensor noise (σ)", 0, 50, 18)
    else:
        up = st.file_uploader("Photo of dark digits on white paper", type=["png", "jpg", "jpeg", "bmp", "webp"])
        st.caption("Best result: one line of separate digits, thick pen, whole sheet visible on a dark surface.")
        c3_true = st.slider("Lens distortion c₃", 0.0, 0.40, 0.0, 0.02, help="0 for most phone photos. Measure it on the page “Correct the lens”.")
        n = int(st.number_input("Number of digits (0 = detect)", 0, 20, 0))
    st.subheader("Corrections")
    do_noise = st.toggle("Remove noise", True)
    do_lens = st.toggle("Correct the lens", True)
    do_page = st.toggle("Straighten the page", True, help="Turn off if the picture is already a flat, cropped page.")
    model = models()[st.selectbox("Recogniser", list(models()))]

if source.startswith("Sim"):
    if not (code.isascii() and code.isdigit()):
        st.error("Enter digits only, for example 500032.")
        st.stop()
    photo, expected = simulated(code, seed, tilt, c3_true, float(noise)), len(code)
else:
    if up is None:
        st.info("Upload a photo in the sidebar to begin.")
        st.stop()
    try:
        photo, expected = im.load(up.getvalue(), 640), n or None
    except ValueError as e:
        st.error(str(e))
        st.stop()

corners = None
if source.startswith("Up") and do_page and st.toggle("Type the page corners myself", help="Use this if the page is not found automatically. Coordinates are pixels in the photo below."):
    h, w = photo.shape[:2]
    show(st, photo, f"Photo: x runs from 0 to {w - 1}, y from 0 to {h - 1}")
    t = st.data_editor({"Corner": ["Top left", "Top right", "Bottom right", "Bottom left"], "x": [0.0, w - 1.0, w - 1.0, 0.0],
                        "y": [0.0, 0.0, h - 1.0, h - 1.0]}, disabled=["Corner"], hide_index=True)
    try:
        corners = np.column_stack([np.array(t["x"], float), np.array(t["y"], float)])
    except (TypeError, ValueError):
        corners = np.full((4, 2), np.nan)
    if not np.isfinite(corners).all():
        st.error("Fill in all eight coordinates.")
        st.stop()

try:
    r = scanner.scan(photo, model, lens=Lens(c3_true) if do_lens and c3_true else None,
                     lam=1.0 if do_noise else 0, corners=corners, rectify=do_page, expected=expected)
except ValueError as e:
    show(st, photo, "Photo")
    st.error(f"The code could not be read. {e}")
    st.stop()

left, right = st.columns(2)
show(left, photo, "Photo as taken")
show(right, r["page"], "Page after correction")

m = st.columns(3)
m[0].metric("Code read", r["text"])
if source.startswith("Sim"):
    ok = sum(a == b for a, b in zip(r["text"], code)) if len(r["text"]) == len(code) else 0
    m[1].metric("Digits correct", f"{ok} of {len(code)}")
m[2].metric("Lowest margin", f"{min(np.sort(s)[-1] - np.sort(s)[-2] for s in r['scores']):.3f}",
            help="Smallest gap between the best and second-best digit score. Near 0 means that digit is doubtful.")

st.subheader("How each digit was decided")
cols = st.columns(max(len(r["digits"]), 6))
for i, d in enumerate(r["digits"]):
    s = np.sort(r["scores"][i])[::-1]
    second = int(np.argsort(-r["scores"][i])[1])
    cols[i].image(im.to_uint8(255 - r["vectors"][i].reshape(8, 8) * 15.9).repeat(12, 0).repeat(12, 1), width="stretch")
    cols[i].markdown(f"**{d}** · {s[0]:.2f}  \nnext: {second} · {s[1]:.2f}")

st.subheader("What happened at each step")
steps = [("Greyscale", r["grey"], "The photo is a matrix G. Colour photos are reduced by G = 0.299R + 0.587G + 0.114B.", (2,))]
if do_noise:
    steps.append(("Noise removed", r["denoised"], f"One equation per pixel, {r['grey'].size:,} unknowns: (I + λL)x = b, solved by "
                  f"Gauss–Seidel in {len(r['residuals'])} sweeps (relative residual {r['residuals'][-1]:.1e}).", (4,)))
if do_lens and c3_true:
    steps.append(("Lens corrected", r["undistorted"], f"For every pixel the cubic {c3_true:.2f}r³ + r − r_true = 0 is solved for the radius r in the photo.", (7, 8, 9)))
if do_page:
    steps.append(("Page straightened", r["page"], "Four page corners give an 8 × 8 linear system for the homography H; each output pixel is fetched through H⁻¹.", (3, 4, 6)))
steps.append(("Digits separated", np.where(r["ink"], 30, 240), "Column sums of the ink matrix are zero between digits, which marks where to cut.", (2,)))
for t, (name, picture, text, mods) in zip(st.tabs([s[0] for s in steps]), steps):
    a, b = t.columns([3, 2])
    show(a, picture, name)
    b.write(text)
    b.caption(tag(*mods))
    if name == "Page straightened":
        b.latex("H=" + latex_matrix(r["H"], 4))
st.caption("Recognition: " + tag(1, 5, 10))
