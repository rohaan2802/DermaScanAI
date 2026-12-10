"""Enhancement (FR-04)."""

import numpy as np
import pytest

from dermascan import enhance


def test_enhance_keeps_shape_and_type(scc_photo):
    work = enhance.resize_to_work(scc_photo)
    out = enhance.enhance(work)
    assert out.shape == work.shape
    assert out.dtype == np.uint8


def test_colour_constancy_removes_a_colour_cast(textured_image):
    """A strong blue cast (cool camera white balance) is pulled back to neutral."""
    cast = textured_image.astype(np.float32)
    cast[..., 0] *= 1.6                       # boost blue channel (BGR)
    cast = np.clip(cast, 0, 255).astype(np.uint8)
    corrected = enhance.shades_of_grey(cast)

    def channel_spread(img):
        means = img.reshape(-1, 3).mean(axis=0)
        return means.max() - means.min()

    assert channel_spread(corrected) < channel_spread(cast)


def test_resize_caps_the_longest_edge():
    img = np.zeros((1000, 2000, 3), np.uint8)
    out = enhance.resize_to_work(img)
    assert max(out.shape[:2]) == enhance.WORK_SIZE
    assert out.shape[1] / out.shape[0] == pytest.approx(2.0, rel=0.01)


def test_resize_never_upscales():
    img = np.zeros((100, 200, 3), np.uint8)
    assert enhance.resize_to_work(img).shape == img.shape


def test_load_image_rejects_non_images(tmp_path):
    bad = tmp_path / "notes.jpg"
    bad.write_text("this is not a photo")
    with pytest.raises(ValueError):
        enhance.load_image(bad)


def test_load_image_handles_non_ascii_paths(tmp_path, scc_photo):
    import cv2
    path = tmp_path / "تصویر_photo.jpg"          # Urdu filename
    cv2.imencode(".jpg", scc_photo)[1].tofile(str(path))
    assert enhance.load_image(path).shape == scc_photo.shape


def test_views_are_the_same_lesion_reoriented():
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    got = dict(zip(enhance.VIEWS, enhance.views(img, list(enhance.VIEWS)), strict=True))
    assert np.array_equal(got["original"], img)
    assert np.array_equal(got["hflip"], img[:, ::-1])
    assert np.array_equal(got["vflip"], img[::-1])
    assert got["rot90"].shape == got["rot270"].shape == (6, 4, 3)
    assert np.array_equal(np.rot90(got["rot90"], k=1), img)     # undo a clockwise turn
    for v in got.values():
        assert v.flags["C_CONTIGUOUS"]                     # the encoder needs contiguous input


def test_zoom_keeps_the_centre(scc_photo):
    work = enhance.resize_to_work(scc_photo)
    z = enhance.views(work, ["zoom"])[0]
    h, w = work.shape[:2]
    assert abs(z.shape[0] - 0.8 * h) <= 2 and abs(z.shape[1] - 0.8 * w) <= 2
    dh, dw = (h - z.shape[0]) // 2, (w - z.shape[1]) // 2
    assert np.array_equal(z, work[dh:dh + z.shape[0], dw:dw + z.shape[1]])


def test_unknown_view_name_is_an_error():
    with pytest.raises(KeyError):
        enhance.views(np.zeros((4, 4, 3), np.uint8), ["mirror"])
