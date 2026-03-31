import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import ray.data
import ray.train
import ray.train.torch
from ray.train import (
    Checkpoint,
    CheckpointConfig,
    FailureConfig,
    RunConfig,
    ScalingConfig,
)
from ray.train.torch import TorchTrainer
from ray.util.metrics import Gauge

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision.transforms import v2 as T_v2

import numpy as np
from omegaconf import OmegaConf
import structlog

from src.model import MultimodalModel

log = structlog.get_logger()

_train_loss_gauge = Gauge("train_loss", description="train loss")
_val_loss_gauge = Gauge("val_loss", description="val loss")
_epoch_gauge = Gauge("train_epoch", description="epoch")
_throughput_gauge = Gauge("training_throughput_imgs_per_sec", description="imgs/sec")


def build_optimizer(cfg, model, num_workers=1):
    params = [p for p in model.parameters() if p.requires_grad]
    oc = cfg.optimizer
    scaled_lr = oc.lr * num_workers
    return torch.optim.AdamW(
        params, lr=scaled_lr, betas=tuple(oc.betas),
        weight_decay=oc.weight_decay,
        fused=torch.cuda.is_available(),
    )


def build_scheduler(cfg, optimizer):
    sc = cfg.scheduler
    if not sc:
        return None

    warmup_epochs = sc["warmup_epochs"]
    main_sched = CosineAnnealingLR(
        optimizer,
        T_max=max(cfg.epochs - warmup_epochs, 1),
        eta_min=sc["min_lr"],
    )

    if warmup_epochs > 0:
        warmup_sched = LinearLR(
            optimizer, start_factor=1e-3, total_iters=warmup_epochs,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_sched, main_sched],
            milestones=[warmup_epochs],
        )
    return main_sched


def _read_tensor_shape(processed_dir):
    with open(Path(processed_dir) / "tensor_shape.json") as f:
        return json.load(f)


def _make_decode_fn(tensor_shape):
    C, H, W = tensor_shape

    def decode(batch):
        n = len(batch["iris"])
        iris = np.frombuffer(
            b"".join(batch["iris"]), dtype=np.uint8,
        ).reshape(n, C, H, W).astype(np.float32) / 255.0
        fp = np.frombuffer(
            b"".join(batch["fingerprint"]), dtype=np.uint8,
        ).reshape(n, C, H, W).astype(np.float32) / 255.0
        return {
            "iris": iris,
            "fingerprint": fp,
            "label": batch["label"].astype(np.int64),
        }

    return decode


def _build_augment_transform_v2(aug_cfg):
    parts = []
    if aug_cfg["random_horizontal_flip"] > 0:
        parts.append(T_v2.RandomHorizontalFlip(p=aug_cfg["random_horizontal_flip"]))
    if aug_cfg["random_rotation"] > 0:
        parts.append(T_v2.RandomRotation(aug_cfg["random_rotation"]))
    cj = aug_cfg["color_jitter"]
    if cj:
        parts.append(T_v2.ColorJitter(**cj))
    return T_v2.Compose(parts) if parts else None


def _prepare_batch(batch, device, iris_mean, iris_std, fp_mean, fp_std, augment=None):
    iris = torch.from_numpy(batch["iris"]).pin_memory().to(device, non_blocking=True)
    fp = torch.from_numpy(batch["fingerprint"]).pin_memory().to(device, non_blocking=True)
    labels = torch.from_numpy(batch["label"]).pin_memory().to(device, non_blocking=True)
    if augment is not None:
        iris = augment(iris)
        fp = augment(fp)
    iris = ((iris - iris_mean) / iris_std).to(memory_format=torch.channels_last)
    fp = ((fp - fp_mean) / fp_std).to(memory_format=torch.channels_last)
    return iris, fp, labels


def _flush_gradients(scaler, optimizer, model, max_grad_norm):
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()


def _unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def train_loop_per_worker(config):
    tcfg = config["training"]
    mcfg = config["model"]
    label_map = config["label_map"]

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    train_shard = ray.train.get_dataset_shard("train")
    val_shard = ray.train.get_dataset_shard("val")

    model = MultimodalModel(OmegaConf.create(mcfg))
    model = model.to(memory_format=torch.channels_last)
    model = torch.compile(model, mode="reduce-overhead")
    model = ray.train.torch.prepare_model(model)

    world_size = ray.train.get_context().get_world_size()
    tcfg_oc = OmegaConf.create(tcfg)
    optimizer = build_optimizer(tcfg_oc, model, num_workers=world_size)
    scheduler = build_scheduler(tcfg_oc, optimizer)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=tcfg["loss"]["label_smoothing"],
    )

    device = ray.train.torch.get_device()
    use_amp = tcfg["amp"]["enabled"] and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    amp_dtype = torch.float16

    best_metric = es_best = float("inf")
    patience_left = tcfg["early_stopping"]["patience"]

    batch_size = config["batch_size"]
    accum = tcfg["gradient_accumulation_steps"]
    prefetch = config["prefetch_batches"]
    start_epoch = 1

    checkpoint = ray.train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as d:
            state = torch.load(Path(d) / "checkpoint.pt", weights_only=False)
            _unwrap(model).load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scheduler and state["scheduler"]:
                scheduler.load_state_dict(state["scheduler"])
            start_epoch = state["epoch"] + 1
            best_metric = state["best_metric"]
            es_best = state["best_metric"]
            patience_left = state["patience_left"]
            log.info("resumed_from_checkpoint", start_epoch=start_epoch)

    aug_cfg = config["augmentation"]
    augment = _build_augment_transform_v2(aug_cfg) if aug_cfg else None

    norm_cfg = config["normalize"]
    iris_mean = torch.tensor(norm_cfg["iris_mean"], device=device).view(1, 3, 1, 1)
    iris_std = torch.tensor(norm_cfg["iris_std"], device=device).view(1, 3, 1, 1)
    fp_mean = torch.tensor(norm_cfg["fp_mean"], device=device).view(1, 3, 1, 1)
    fp_std = torch.tensor(norm_cfg["fp_std"], device=device).view(1, 3, 1, 1)

    max_grad_norm = tcfg["max_grad_norm"]
    is_rank0 = ray.train.get_context().get_world_rank() == 0

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        epoch_t0 = time.perf_counter()

        model.train()
        train_loss_sum = torch.zeros(1, device=device)
        correct_sum = torch.zeros(1, dtype=torch.long, device=device)
        total_sum = torch.zeros(1, dtype=torch.long, device=device)
        n_batch = 0
        optimizer.zero_grad()

        step = 0
        for batch in train_shard.iter_batches(
            batch_size=batch_size, prefetch_batches=prefetch, batch_format="numpy",
        ):
            iris, fp, labels = _prepare_batch(
                batch, device, iris_mean, iris_std, fp_mean, fp_std, augment,
            )

            with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model({"iris": iris, "fingerprint": fp})
                loss = criterion(logits, labels) / accum

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(
                    f"NaN/Inf loss at epoch {epoch} step {step}; "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )

            scaler.scale(loss).backward()
            step += 1

            if step % accum == 0:
                _flush_gradients(scaler, optimizer, model, max_grad_norm)

            train_loss_sum += loss.detach() * accum
            correct_sum += (logits.detach().argmax(1) == labels).sum()
            total_sum += labels.size(0)
            n_batch += 1

        if step % accum != 0:
            _flush_gradients(scaler, optimizer, model, max_grad_norm)

        tl = train_loss_sum.item() / max(n_batch, 1)
        ta = correct_sum.item() / max(total_sum.item(), 1)
        train_metrics = {"train_loss": round(tl, 6), "train_acc": round(ta, 4)}

        model.eval()
        val_loss_sum = torch.zeros(1, device=device)
        val_correct_sum = torch.zeros(1, dtype=torch.long, device=device)
        val_total_sum = torch.zeros(1, dtype=torch.long, device=device)
        val_n = 0

        with torch.no_grad():
            for batch in val_shard.iter_batches(
                batch_size=batch_size, prefetch_batches=prefetch, batch_format="numpy",
            ):
                iris, fp, labels = _prepare_batch(
                    batch, device, iris_mean, iris_std, fp_mean, fp_std,
                )

                with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model({"iris": iris, "fingerprint": fp})
                    loss = criterion(logits, labels)

                val_loss_sum += loss.detach()
                val_correct_sum += (logits.argmax(1) == labels).sum()
                val_total_sum += labels.size(0)
                val_n += 1

        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(val_loss_sum)
            torch.distributed.all_reduce(val_correct_sum)
            torch.distributed.all_reduce(val_total_sum)
            val_n_tensor = torch.tensor([val_n], device=device)
            torch.distributed.all_reduce(val_n_tensor)
            val_n = int(val_n_tensor.item())

        vl = val_loss_sum.item() / max(val_n, 1)
        va = val_correct_sum.item() / max(val_total_sum.item(), 1)
        val_metrics = {"val_loss": round(vl, 6), "val_acc": round(va, 4)}

        lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()

        elapsed = time.perf_counter() - epoch_t0
        imgs_per_sec = total_sum.item() / max(elapsed, 1e-6)
        _train_loss_gauge.set(tl)
        _val_loss_gauge.set(vl)
        _epoch_gauge.set(epoch)
        _throughput_gauge.set(imgs_per_sec)

        metrics = {
            "epoch": epoch, "lr": lr,
            **train_metrics, **val_metrics,
            "throughput_imgs_sec": round(imgs_per_sec, 1),
        }

        ckpt_cfg = tcfg["checkpoint"]
        val_v = val_metrics[ckpt_cfg["metric"]]

        should_save = False
        if ckpt_cfg["save_every"] > 0 and epoch % ckpt_cfg["save_every"] == 0:
            should_save = True
        if val_v < best_metric:
            best_metric = val_v
            should_save = True

        if should_save and is_rank0:
            with tempfile.TemporaryDirectory() as tmpdir:
                torch.save(
                    {
                        "epoch": epoch,
                        "model": _unwrap(model).state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler else None,
                        "metrics": val_metrics,
                        "best_metric": best_metric,
                        "label_map": label_map,
                        "patience_left": patience_left,
                    },
                    os.path.join(tmpdir, "checkpoint.pt"),
                )
                ray.train.report(
                    metrics, checkpoint=Checkpoint.from_directory(tmpdir),
                )
        else:
            ray.train.report(metrics)

        es_cfg = tcfg["early_stopping"]
        improved = val_v < es_best - es_cfg["min_delta"]
        if improved:
            es_best = val_v
            patience_left = es_cfg["patience"]
        else:
            patience_left -= 1
        if patience_left <= 0:
            break


def load_ray_datasets(processed_dir):
    train_ds = ray.data.read_parquet(str(Path(processed_dir) / "train"))
    val_ds = ray.data.read_parquet(str(Path(processed_dir) / "val"))
    return {"train": train_ds, "val": val_ds}


def run_training(cfg, resume_from=None):
    processed_dir = Path(cfg.paths.processed_dir).resolve()
    tensor_shape = _read_tensor_shape(processed_dir)

    with open(processed_dir / "label_map.json") as f:
        label_map = json.load(f)

    datasets = load_ray_datasets(processed_dir)

    decode = _make_decode_fn(tensor_shape)

    for key in datasets:
        datasets[key] = datasets[key].map_batches(
            decode, batch_format="numpy", batch_size=512, zero_copy_batch=True,
        ).materialize()

    log.info("datasets_prepared", val_blocks=datasets["val"].num_blocks())

    aug_cfg = None
    if cfg.preprocessing.augmentations.enabled:
        aug_cfg = OmegaConf.to_container(
            cfg.preprocessing.augmentations, resolve=True,
        )

    tf = cfg.preprocessing.transforms
    normalize_cfg = {
        "iris_mean": list(tf.iris.mean),
        "iris_std": list(tf.iris.std),
        "fp_mean": list(tf.fingerprint.mean),
        "fp_std": list(tf.fingerprint.std),
    }

    train_loop_config = {
        "training": OmegaConf.to_container(cfg.training, resolve=True),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "label_map": label_map,
        "batch_size": cfg.data.batch_size,
        "prefetch_batches": cfg.data.prefetch_batches,
        "augmentation": aug_cfg,
        "normalize": normalize_cfg,
    }

    cpus_per_worker = cfg.training.scaling.cpus_per_worker
    storage_path = str(Path(cfg.paths.checkpoint_dir).resolve())

    resources = {"CPU": cpus_per_worker}
    if cfg.training.scaling.use_gpu:
        resources["GPU"] = 1
        resources["train_gpu"] = 1

    if resume_from:
        trainer = TorchTrainer.restore(
            resume_from,
            train_loop_per_worker=train_loop_per_worker,
            datasets=datasets,
        )
    else:
        trainer = TorchTrainer(
            train_loop_per_worker,
            train_loop_config=train_loop_config,
            datasets=datasets,
            scaling_config=ScalingConfig(
                num_workers=cfg.training.scaling.num_workers,
                use_gpu=cfg.training.scaling.use_gpu,
                resources_per_worker=resources,
                placement_strategy="SPREAD",
                trainer_resources={"CPU": 1, "GPU": 0},
            ),
            dataset_config=ray.train.DataConfig(
                datasets_to_split=["train", "val"],
            ),
            run_config=RunConfig(
                storage_path=storage_path,
                failure_config=FailureConfig(max_failures=3),
                checkpoint_config=CheckpointConfig(num_to_keep=3),
            ),
        )

    result = trainer.fit()
    log.info("training_complete", best_metric=result.metrics)

    ckpt_dir = Path(cfg.paths.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if result.checkpoint:
        with result.checkpoint.as_directory() as d:
            src = Path(d) / "checkpoint.pt"
            if src.exists():
                shutil.copy2(src, ckpt_dir / "best.pt")
                log.info("saved_best", path=str(ckpt_dir / "best.pt"))

    return result
