import torch
from omegaconf import OmegaConf
from torchvision import transforms as T

from src.data import BiometricDataset, build_manifest
from src.model import MultimodalModel
from src.preprocessing import preprocess
from src.utils import seed_everything


def test_end_to_end(dataset, tmp_path):
    seed_everything(42)
    df = build_manifest(dataset, tmp_path / "m.parquet", seed=42)
    lm = BiometricDataset.make_label_map(df)

    tf_cfg = {"iris": {"image_size": [32, 32], "mean": [.5, .5, .5], "std": [.5, .5, .5]},
              "fingerprint": {"image_size": [32, 32], "mean": [.5, .5, .5], "std": [.5, .5, .5]}}
    preprocess(df, tmp_path / "processed", tf_cfg, backend="sequential")

    ds = BiometricDataset(df, "train", lm, tensor_store=str(tmp_path / "processed"))
    sample = ds[0]
    assert sample["iris"].shape == (3, 32, 32)

    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    batch = next(iter(loader))

    cfg = OmegaConf.create({
        "name": "resnet18",
        "fusion": "concat", "freeze_until": None,
        "hidden_dim": 32, "dropout": 0.1, "num_classes": len(lm),
    })
    model = MultimodalModel(cfg)
    logits = model({"iris": batch["iris"], "fingerprint": batch["fingerprint"]})
    loss = torch.nn.CrossEntropyLoss()(logits, batch["label"])
    assert not torch.isnan(loss)

    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.parameters() if p.requires_grad)
