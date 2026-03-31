from omegaconf import OmegaConf

from src.model import MultimodalModel


def _cfg(n_classes=5):
    return OmegaConf.create({
        "name": "resnet18", "freeze_until": None,
        "hidden_dim": 64, "dropout": 0.1, "num_classes": n_classes,
    })


def test_frozen_backbone():
    cfg = _cfg()
    cfg.freeze_until = "layer2"
    model = MultimodalModel(cfg)
    frozen = sum(1 for p in model.iris_enc.parameters() if not p.requires_grad)
    assert frozen > 0
