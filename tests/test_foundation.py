import numpy as np
import pytest

from iris.config import DATASET_DIR
from iris.dataset import iter_samples
from iris.io import read_gray, write_image


def test_io_roundtrip_unicode_path(tmp_path):
    image = (np.arange(64 * 48) % 256).astype(np.uint8).reshape(48, 64)
    path = tmp_path / "مجلد" / "eye.png"
    assert write_image(path, image)
    assert np.array_equal(read_gray(path), image)


@pytest.mark.skipif(not DATASET_DIR.exists(), reason="CASIA dataset not present")
def test_dataset_index():
    samples = iter_samples()
    assert len(samples) == 2639
    assert {s.eye for s in samples} == {"L", "R"}
    assert samples == sorted(samples, key=lambda s: s.path)
