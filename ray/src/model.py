import torch
import torch.nn as nn
import torchvision.models as models
import structlog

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
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU())

    def forward(self, a, b):
        return self.proj(torch.cat([a, b], dim=1))


class MultimodalModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        freeze = cfg.freeze_until
        hdim = cfg.hidden_dim
        n_classes = cfg.num_classes

        self.iris_enc = Backbone(cfg.name, freeze)
        self.finger_enc = Backbone(cfg.name, freeze)
        fdim = self.iris_enc.feat_dim

        self.fusion = ConcatFusion(fdim * 2, hdim)

        self.head = nn.Sequential(
            nn.Linear(hdim, hdim), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(hdim, n_classes),
        )

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info("model", classes=n_classes, params=total, trainable=trainable)

    def forward(self, batch):
        iris_f = self.iris_enc(batch["iris"])
        finger_f = self.finger_enc(batch["fingerprint"])
        fused = self.fusion(iris_f, finger_f)
        return self.head(fused)
