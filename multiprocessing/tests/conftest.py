import numpy as np
import pytest
from PIL import Image


def make_dataset(tmp_path, n_subjects=3, iris_per=3, fp_per=3):
    raw = tmp_path / "raw"
    for s in range(1, n_subjects + 1):
        subj = str(s)
        for eye in ("left", "right"):
            d = raw / subj / eye
            d.mkdir(parents=True)
            for i in range(iris_per):
                arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"img{i}.bmp")
        fp_dir = raw / subj / "Fingerprint"
        fp_dir.mkdir(parents=True)
        for i in range(fp_per):
            arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
            Image.fromarray(arr).save(fp_dir / f"{subj}__M_finger_{i}.bmp")
    return raw


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path)
