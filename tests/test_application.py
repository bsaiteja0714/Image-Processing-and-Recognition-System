"""Image operations and the complete scanner."""
import io
import numpy as np
import pytest
from PIL import Image
from lae import imaging as im, recognition as rec, scanner, transforms as tf


@pytest.fixture(scope="module")
def data():
    (X, y), test = rec.load_digits()
    return rec.SvdSubspaces(*rec.training_set(X, y)), rec.EigenDigits(*rec.training_set(X, y)), test


def png(a):
    f = io.BytesIO(); Image.fromarray(a).save(f, "PNG"); return f.getvalue()


def test_load_modes():
    assert im.load(png(np.zeros((20, 30), np.uint8))).shape == (20, 30, 3)
    clear = np.zeros((20, 30, 4), np.uint8)
    assert im.load(png(clear)).min() == 255                    # transparent becomes white
    assert max(im.load(png(np.zeros((900, 1800, 3), np.uint8)), 400).shape) == 400


@pytest.mark.parametrize("bad", [b"", b"not an image", png(np.zeros((3, 3), np.uint8)), png(np.zeros((40, 40, 3), np.uint8))[:60]])
def test_bad_files(bad):
    with pytest.raises(ValueError):
        im.load(bad)


def test_rotation_90_is_exact():
    a = np.arange(49.).reshape(7, 7)
    assert np.allclose(tf.warp(a, tf.about_centre(tf.rotation(90), 7, 7)), np.rot90(a))


def test_reflection_is_exact():
    a = np.arange(35.).reshape(5, 7)
    assert np.allclose(tf.warp(a, tf.about_centre(tf.scaling(-1, 1), 7, 5)), a[:, ::-1])


def test_blur_keeps_constant_image():
    assert np.allclose(im.convolve(np.full((9, 9), 7.), im.KERNELS["Gaussian blur"]), 7)


def test_otsu_separates():
    a = np.r_[np.full(100, 40.), np.full(50, 200.)].reshape(10, 15)
    assert 40 < im.otsu(a) < 200


def test_harris_finds_square_corners():
    a = np.zeros((60, 60)); a[20:40, 20:40] = 255
    pts, _ = im.corners(a, 4)
    assert len(pts) == 4
    for c in [(20, 20), (39, 20), (20, 39), (39, 39)]:
        assert np.min(np.abs(pts - c).max(axis=1)) <= 2


def test_principal_axis_angle():
    y, x = np.mgrid[-50:51, -50:51]; t = np.radians(30)
    u, v = x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t)
    _, _, V = im.principal_axes((abs(u) < 40) & (abs(v) < 6))
    assert abs(abs(V[0, 0]) - np.cos(t)) < 0.01


def test_lens_round_trip():
    y, x = np.mgrid[0:120, 0:160]; a = 128 + 60 * np.sin(x / 9) * np.cos(y / 11)
    for lens in (tf.Lens(0.25), tf.Lens(-0.2), tf.Lens(0.15, 0.05, 0.05)):
        b = tf.undistort(tf.distort(a, lens), lens)
        assert np.max(np.abs(a - b)[30:-30, 40:-40]) < 3


def test_calibration_recovers_coefficients():
    r = np.linspace(.1, 1, 8)
    c = tf.calibrate(r, r + .2 * r ** 3 - .05 * r ** 2 + .03 * r ** 4, quartic=True)
    assert c == pytest.approx({"c4": .03, "c3": .2, "c2": -.05}, abs=1e-8)


def test_accuracy_on_unseen_digits(data):
    svd, pca, (X, y) = data
    assert np.mean(svd.predict(X) == y) > .95 and np.mean(pca.predict(X) == y) > .95


def test_corners_found(data):
    rng = np.random.default_rng(3)
    photo, truth = scanner.photograph(scanner.make_page(data[2][0][:6]), rng, c3=0, noise=10)
    assert np.max(np.abs(scanner.find_page(im.grey(photo)) - truth)) < 6


def test_full_scan(data):
    rng = np.random.default_rng(8); X, y = data[2]; good = 0
    for _ in range(8):
        i = rng.choice(len(X), 6)
        photo, _ = scanner.photograph(scanner.make_page(X[i]), rng)
        good += np.sum(scanner.scan(photo, data[0], tf.Lens(.18), expected=6)["digits"] == y[i])
    assert good >= 43                                             # 90 % of 48


def test_blank_and_dark_photos(data):
    rng = np.random.default_rng(0)
    blank, _ = scanner.photograph(np.full((200, 560), 235.), rng)
    for photo in (blank, np.full((300, 400), 20.), rng.uniform(0, 255, (300, 400))):
        with pytest.raises(ValueError):
            scanner.scan(photo, data[0])


def test_empty_digit():
    with pytest.raises(ValueError):
        rec.normalise(np.zeros((20, 20)))
