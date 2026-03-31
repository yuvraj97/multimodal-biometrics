
import structlog
import torch
from omegaconf import OmegaConf
from PIL import Image

from src.model import MultimodalModel
from src.preprocessing import build_transform
from src.utils import resolve_device

log = structlog.get_logger()


class InferencePipeline:

    def __init__(self, model, iris_tf, finger_tf, label_map, device):
        self.model = model.to(device)
        self.model.eval()
        self.iris_tf = iris_tf
        self.finger_tf = finger_tf
        self.device = device
        self.idx2label = {v: k for k, v in label_map.items()}

    @classmethod
    def from_checkpoint(cls, ckpt_path, config_path, device="auto"):
        device = resolve_device(device)
        cfg = OmegaConf.load(config_path)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        model = MultimodalModel(cfg.model)
        model.load_state_dict(ckpt["model"])

        iris_tf = build_transform(
            image_size=tuple(cfg.preprocessing.transforms.iris.image_size),
            mean=list(cfg.preprocessing.transforms.iris.mean),
            std=list(cfg.preprocessing.transforms.iris.std),
        )
        finger_tf = build_transform(
            image_size=tuple(cfg.preprocessing.transforms.fingerprint.image_size),
            mean=list(cfg.preprocessing.transforms.fingerprint.mean),
            std=list(cfg.preprocessing.transforms.fingerprint.std),
        )
        log.info("loaded_checkpoint", path=str(ckpt_path), classes=len(ckpt["label_map"]))
        return cls(model, iris_tf, finger_tf, ckpt["label_map"], device)

    @torch.no_grad()
    def predict(self, iris_path=None, fingerprint_path=None):
        iris = self._load(iris_path, self.iris_tf)
        fp = self._load(fingerprint_path, self.finger_tf)
        batch = {
            "iris": iris.unsqueeze(0).to(self.device),
            "fingerprint": fp.unsqueeze(0).to(self.device),
        }
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=1)
        topk_p, topk_i = probs.topk(min(5, probs.size(1)), dim=1)
        idx = topk_i[0, 0].item()
        return {
            "predicted": self.idx2label[idx],
            "confidence": round(topk_p[0, 0].item(), 4),
            "top5": [(self.idx2label[i.item()], round(p.item(), 4))
                     for i, p in zip(topk_i[0], topk_p[0])],
        }

    @staticmethod
    def _load(path, tf):
        if not path:
            raise ValueError("Image path required")
        return tf(Image.open(path).convert("RGB"))
