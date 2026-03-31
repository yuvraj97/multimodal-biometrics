
import structlog
import torch
import torch.nn as nn
import torchvision.models as models

log = structlog.get_logger()


class Backbone(nn.Module):

    def __init__(self, name="resnet18", freeze_until=None):
        super().__init__()
        base = getattr(models, name)(weights="IMAGENET1K_V1")
        self.feat_dim = base.fc.in_features
        self.net = nn.Sequential(*list(base.children())[:-1])

        if freeze_until:
            freezing = True
            for pname, param in self.net.named_parameters():
                if freezing:
                    param.requires_grad = False
                if freeze_until in pname:
                    freezing = False

    def forward(self, x):
        return self.net(x).flatten(1)


class ConcatFusion(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.BatchNorm1d(out_dim))

    def forward(self, a, b):
        return self.proj(torch.cat([a, b], dim=1))


class AttentionFusion(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.Tanh(), nn.Linear(dim, 2), nn.Softmax(dim=1),
        )

    def forward(self, a, b):
        w = self.attn(torch.cat([a, b], dim=1)).unsqueeze(2)
        stacked = torch.stack([a, b], dim=1)
        return (stacked * w).sum(dim=1)


class AverageFusion(nn.Module):
    def forward(self, a, b):
        return (a + b) / 2.0


class MultimodalModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        freeze = cfg.freeze_until
        hdim = cfg.hidden_dim
        n_classes = cfg.num_classes
        strategy = cfg.fusion

        self.iris_enc = Backbone(cfg.name, freeze)
        self.finger_enc = Backbone(cfg.name, freeze)
        fdim = self.iris_enc.feat_dim

        if strategy == "concat":
            self.fusion = ConcatFusion(fdim * 2, hdim)
            cls_in = hdim
        elif strategy == "attention":
            self.fusion = AttentionFusion(fdim)
            cls_in = fdim
        elif strategy == "average":
            self.fusion = AverageFusion()
            cls_in = fdim
        else:
            raise ValueError(f"Unknown fusion: {strategy}")

        self.head = nn.Sequential(
            nn.Linear(cls_in, hdim), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(hdim, n_classes),
        )

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info("model", fusion=strategy, classes=n_classes, params=total, trainable=trainable)

    def forward(self, batch):
        iris_f = self.iris_enc(batch["iris"])
        finger_f = self.finger_enc(batch["fingerprint"])
        fused = self.fusion(iris_f, finger_f)
        return self.head(fused)
