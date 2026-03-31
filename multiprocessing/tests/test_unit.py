import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

from src.data import build_manifest
from src.model import MultimodalModel
from src.preprocessing import preprocess

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TF_CFG = {"iris": {"image_size": [32, 32], "mean": MEAN, "std": STD},
           "fingerprint": {"image_size": [32, 32], "mean": MEAN, "std": STD}}


def test_manifest_splits(dataset, tmp_path):
    df = build_manifest(dataset, tmp_path / "m.parquet", seed=42)

    for sid in df["sample_id"]:
        assert len(df[df["sample_id"] == sid]["split"].unique()) == 1

    train_subjects = set(df[df["split"] == "train"]["subject_id"])
    assert train_subjects == set(df["subject_id"])


def _cfg(fusion="concat", n_classes=5):
    return OmegaConf.create({
        "name": "resnet18",
        "fusion": fusion, "freeze_until": None,
        "hidden_dim": 64, "dropout": 0.1, "num_classes": n_classes,
    })


@pytest.mark.parametrize("fusion", ["concat", "attention", "average"])
def test_forward(fusion):
    model = MultimodalModel(_cfg(fusion, n_classes=3))
    batch = {"iris": torch.randn(2, 3, 224, 224),
             "fingerprint": torch.randn(2, 3, 224, 224)}
    out = model(batch)
    assert out.shape == (2, 3)
    assert not torch.isnan(out).any()


def test_freeze():
    cfg = _cfg()
    cfg.freeze_until = "layer2"
    model = MultimodalModel(cfg)
    frozen = sum(1 for p in model.iris_enc.parameters() if not p.requires_grad)
    assert frozen > 0


def test_process_deterministic(dataset, tmp_path):
    df = build_manifest(dataset, tmp_path / "m.parquet", seed=42)
    preprocess(df, tmp_path / "seq", TF_CFG, backend="sequential", shard_size=50)
    preprocess(df, tmp_path / "mp", TF_CFG, backend="process", num_workers=2, shard_size=50)

    seq = pq.read_table(tmp_path / "seq")
    mp = pq.read_table(tmp_path / "mp")

    seq_by_id = {seq.column("sample_id")[i].as_py(): i for i in range(len(seq))}
    for i in range(len(mp)):
        sid = mp.column("sample_id")[i].as_py()
        j = seq_by_id[sid]
        for mod in ("iris", "fingerprint"):
            t1 = np.frombuffer(seq.column(mod)[j].as_py(), dtype=np.float32)
            t2 = np.frombuffer(mp.column(mod)[i].as_py(), dtype=np.float32)
            np.testing.assert_allclose(t1, t2, atol=1e-6)
