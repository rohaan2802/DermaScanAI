import numpy as np, pytest
from app import enhance


@pytest.mark.parametrize("name", list(enhance.TECHNIQUES))
def test_every_technique_keeps_shape_and_dtype(name, lesion):
    out = enhance.apply(name, lesion)
    assert out.shape == lesion.shape and out.dtype == np.uint8


def test_shades_of_gray_removes_colour_cast(lesion):
    cast = lesion.copy(); cast[..., 2] = np.clip(cast[..., 2].astype(int) + 60, 0, 255)
    out = enhance.shades_of_gray(cast)
    m_in, m_out = cast.reshape(-1, 3).mean(0), out.reshape(-1, 3).mean(0)
    assert np.ptp(m_out) < np.ptp(m_in)


def test_unknown_technique():
    with pytest.raises(ValueError):
        enhance.apply("magic", np.zeros((10, 10, 3), np.uint8))
