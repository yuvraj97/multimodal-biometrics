
import random
from pathlib import Path

import numpy as np
import structlog
import torch
from omegaconf import OmegaConf

log = structlog.get_logger()

_DEFAULT_CFG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path=None, overrides=None):
    cfg = OmegaConf.load(path or _DEFAULT_CFG)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    log.info("seeded", seed=seed)


def resolve_device(device="auto"):
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    log.info("device", resolved=device)
    return torch.device(device)
