import pytest
import ray.data
import torch
from omegaconf import OmegaConf

from src.data import build_manifest, make_label_map
from src.model import MultimodalModel
from src.preprocessing import preprocess
from src.trainer import _make_decode_fn

pytestmark = pytest.mark.usefixtures("ray_init")

TF_CFG = {
    "iris": {"image_size": [32, 32], "mean": [.5, .5, .5], "std": [.5, .5, .5]},
    "fingerprint": {"image_size": [32, 32], "mean": [.5, .5, .5], "std": [.5, .5, .5]},
}


@pytest.mark.integration
def test_end_to_end(small_dataset, tmp_path):
    manifest_path = tmp_path / "m.parquet"
    df = build_manifest(small_dataset, manifest_path, seed=42)
    lm = make_label_map(df)
    preprocess(str(manifest_path), tmp_path / "processed", TF_CFG, lm, shard_size=50)

    ds = ray.data.read_parquet(str(tmp_path / "processed" / "train"))
    decode = _make_decode_fn([3, 32, 32])
    ds = ds.map_batches(decode, batch_format="numpy")
    batch = next(iter(ds.iter_torch_batches(batch_size=4)))

    assert batch["iris"].shape[1:] == (3, 32, 32)
    assert "fingerprint" in batch and "label" in batch

    cfg = OmegaConf.create({
        "name": "resnet18", "freeze_until": None,
        "hidden_dim": 32, "dropout": 0.1, "num_classes": len(lm),
    })
    model = MultimodalModel(cfg)
    logits = model({"iris": batch["iris"], "fingerprint": batch["fingerprint"]})
    loss = torch.nn.CrossEntropyLoss()(logits, batch["label"])
    assert not torch.isnan(loss)

    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.parameters() if p.requires_grad)
