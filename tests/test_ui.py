"""Every page must open and react to its controls without an exception."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(p.stem for p in (ROOT / "views").glob("*.py") if p.stem not in ("common", "__init__"))


def open_page(name):
    at = AppTest.from_string(f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
                             f"exec(compile(open({str(ROOT / 'views' / (name + '.py'))!r}, encoding='utf8').read(), {name!r}, 'exec'))",
                             default_timeout=90)
    return at.run()


@pytest.mark.parametrize("name", PAGES)
def test_page_opens(name):
    at = open_page(name)
    assert not at.exception
    assert not at.error


def test_code_is_read():
    at = open_page("read_code")
    assert at.metric[0].value == "500032"


def test_letters_rejected():
    at = open_page("read_code")
    at.sidebar.text_input[0].set_value("12a4").run()
    assert not at.exception and "digits only" in at.error[0].value


def test_singular_transform_message():
    at = open_page("transform")
    at.slider[1].set_value(0.0).run()
    assert not at.exception and "det = 0" in at.error[0].value


def test_bad_lens_message():
    at = open_page("lens")
    at.slider[0].set_value(-0.30); at.slider[1].set_value(-0.30); at.slider[2].set_value(-0.20)
    at.run()
    assert not at.exception and "not increasing" in at.error[0].value


@pytest.mark.parametrize("op", ["Brightness and contrast", "Negative", "Sharpen", "Laplacian (edges)", "Edge strength (Sobel)"])
def test_matrix_operations(op):
    at = open_page("matrix")
    at.selectbox[0].set_value(op) if at.selectbox[0].label == "Operation" else [s for s in at.selectbox if s.label == "Operation"][0].set_value(op)
    assert not at.run().exception


def upload(at, label, data):
    [f for f in at.sidebar.file_uploader if f.label == label][0].upload("photo.png", data, "image/png")
    return at.run()


def test_uploaded_photo_is_read():
    import io, sys
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT))
    from lae import recognition as rec, scanner
    _, (X, y) = rec.load_digits()
    photo, _ = scanner.photograph(scanner.make_page(X[:6]), np.random.default_rng(1), c3=0, noise=8)
    f = io.BytesIO(); Image.fromarray(photo.astype("uint8")).save(f, "PNG")
    at = open_page("read_code")
    at.sidebar.radio[0].set_value("Upload my photo").run()
    upload(at, "Photo of dark digits on white paper", f.getvalue())
    assert not at.exception
    got = at.metric[0].value
    assert len(got) == 6 and sum(int(a) == b for a, b in zip(got, y[:6])) >= 5


def test_broken_upload_shows_message():
    at = open_page("matrix")
    upload(at, "Upload an image", b"this is not a picture")
    assert not at.exception and "not a readable image" in at.error[0].value


def test_typed_corners_and_flat_mode():
    import io
    import numpy as np
    from PIL import Image
    from lae import recognition as rec, scanner
    _, (X, _) = rec.load_digits()
    f = io.BytesIO(); Image.fromarray(scanner.make_page(X[:6]).astype("uint8")).save(f, "PNG")
    at = open_page("read_code")
    at.sidebar.radio[0].set_value("Upload my photo").run()
    upload(at, "Photo of dark digits on white paper", f.getvalue())
    [t for t in at.main.toggle if "corners" in t.label][0].set_value(True).run()      # default corners = whole picture
    assert not at.exception and len(at.metric[0].value) == 6


def test_straightening_switched_off_is_handled():
    at = open_page("read_code")
    [t for t in at.sidebar.toggle if t.label == "Straighten the page"][0].set_value(False).run()
    assert not at.exception
    assert at.error or at.metric[0].value != "500032"
