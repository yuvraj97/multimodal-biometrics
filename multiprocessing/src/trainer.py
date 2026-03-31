
import time
from pathlib import Path

import structlog
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR

log = structlog.get_logger()


def build_optimizer(cfg, model):
    params = [p for p in model.parameters() if p.requires_grad]
    oc = cfg.optimizer
    if oc.name == "adamw":
        return torch.optim.AdamW(params, lr=oc.lr, betas=tuple(oc.betas), weight_decay=oc.weight_decay)
    if oc.name == "adam":
        return torch.optim.Adam(params, lr=oc.lr, betas=tuple(oc.betas))
    if oc.name == "sgd":
        return torch.optim.SGD(params, lr=oc.lr, momentum=oc.momentum,
                                weight_decay=oc.weight_decay)
    raise ValueError(f"Unknown optimizer: {oc.name}")


def build_scheduler(cfg, optimizer):
    sc = cfg.scheduler
    if not sc.name or sc.name == "null":
        return None
    if sc.name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.epochs - sc.warmup_epochs,
                                  eta_min=sc.min_lr)
    if sc.name == "step":
        return StepLR(optimizer, step_size=sc.step_size, gamma=sc.gamma)
    if sc.name == "plateau":
        return ReduceLROnPlateau(optimizer, mode=cfg.checkpoint.mode, patience=sc.patience)
    raise ValueError(f"Unknown scheduler: {sc.name}")


class Trainer:

    def __init__(self, model, optimizer, scheduler, cfg, device, label_map=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = cfg
        self.device = device
        self.label_map = label_map

        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=cfg.loss.label_smoothing)

        self.use_amp = cfg.amp.enabled and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.amp_dtype = torch.float16

        self.ckpt_dir = Path(cfg.checkpoint.dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_metric = float("inf") if cfg.checkpoint.mode == "min" else float("-inf")
        self._es_best = float("inf") if cfg.checkpoint.mode == "min" else float("-inf")
        self.patience_left = cfg.early_stopping.patience

    def fit(self, train_loader, val_loader):
        history = []
        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            tr = self._train_epoch(train_loader)
            vl = self._val_epoch(val_loader)

            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(vl["val_loss"])
                else:
                    self.scheduler.step()

            row = {"epoch": epoch, "lr": lr, "time": round(time.perf_counter() - t0, 2), **tr, **vl}
            history.append(row)
            log.info("epoch", **row)

            self._checkpoint(epoch, vl)
            if self._should_stop(vl):
                log.info("early_stop", epoch=epoch)
                break
        return history

    def _train_epoch(self, loader):
        self.model.train()
        total_loss, correct, total, n_batch = 0, 0, 0, 0
        accum = self.cfg.gradient_accumulation_steps
        self.optimizer.zero_grad()

        for i, batch in enumerate(loader):
            iris = batch["iris"].to(self.device, non_blocking=True)
            fp = batch["fingerprint"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model({"iris": iris, "fingerprint": fp})
                loss = self.criterion(logits, labels) / accum

            self.scaler.scale(loss).backward()

            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * accum
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            n_batch += 1

        return {"train_loss": round(total_loss / max(n_batch, 1), 6),
                "train_acc": round(correct / max(total, 1), 4)}

    @torch.no_grad()
    def _val_epoch(self, loader):
        self.model.eval()
        total_loss, correct, total, n_batch = 0, 0, 0, 0
        for batch in loader:
            iris = batch["iris"].to(self.device, non_blocking=True)
            fp = batch["fingerprint"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model({"iris": iris, "fingerprint": fp})
                loss = self.criterion(logits, labels)
            total_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            n_batch += 1
        return {"val_loss": round(total_loss / max(n_batch, 1), 6),
                "val_acc": round(correct / max(total, 1), 4)}

    def _checkpoint(self, epoch, val_metrics):
        ckpt_cfg = self.cfg.checkpoint
        if ckpt_cfg.save_every > 0 and epoch % ckpt_cfg.save_every == 0:
            self._save(self.ckpt_dir / f"epoch_{epoch:04d}.pt", epoch, val_metrics)

        v = val_metrics[ckpt_cfg.metric]
        better = (ckpt_cfg.mode == "min" and v < self.best_metric) or \
                 (ckpt_cfg.mode == "max" and v > self.best_metric)
        if better:
            self.best_metric = v
            self._save(self.ckpt_dir / "best.pt", epoch, val_metrics)
            log.info("new_best", metric=ckpt_cfg.metric, value=v)

    def _save(self, path, epoch, metrics):
        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "metrics": metrics,
            "best_metric": self.best_metric,
            "label_map": self.label_map,
        }, path)

    def _should_stop(self, val_metrics):
        v = val_metrics[self.cfg.checkpoint.metric]
        es = self.cfg.early_stopping
        improved = (self.cfg.checkpoint.mode == "min" and v < self._es_best - es.min_delta) or \
                   (self.cfg.checkpoint.mode == "max" and v > self._es_best + es.min_delta)
        if improved:
            self._es_best = v
            self.patience_left = es.patience
        else:
            self.patience_left -= 1
        return self.patience_left <= 0
