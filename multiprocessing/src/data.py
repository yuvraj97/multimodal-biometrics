
import json
import shutil
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import structlog
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.preprocessing import build_transform

log = structlog.get_logger()

KAGGLE_DATASET = "ninadmehendale/multimodal-iris-fingerprint-biometric-data"
KAGGLE_SUBFOLDER = "IRIS and FINGERPRINT DATASET"


def download_dataset(raw_dir):
    raw_dir = Path(raw_dir)
    if raw_dir.exists() and any(raw_dir.iterdir()):
        log.info("data_exists", path=str(raw_dir))
        return raw_dir

    log.info("downloading", dataset=KAGGLE_DATASET)
    cached = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    src = cached / KAGGLE_SUBFOLDER
    if not src.exists():
        raise FileNotFoundError(f"Expected subfolder not found: {src}")

    log.info("copying", src=str(src), dest=str(raw_dir))
    shutil.copytree(src, raw_dir)
    return raw_dir


def _scan_subject(sd):
    subj = sd.name
    iris = sorted(f for f in (sd / "left").iterdir() if f.suffix.lower() == ".bmp") + \
           sorted(f for f in (sd / "right").iterdir() if f.suffix.lower() == ".bmp")
    fps = sorted(f for f in (sd / "Fingerprint").iterdir() if f.suffix.lower() == ".bmp")
    return [
        {"sample_id": f"{subj}_{i:02d}", "subject_id": subj,
         "iris_path": str(ip), "fingerprint_path": str(fp)}
        for i, (ip, fp) in enumerate(zip(iris, fps))
    ]


def build_manifest(raw_dir, manifest_path, split_ratios=None, seed=42):
    raw_dir, manifest_path = Path(raw_dir), Path(manifest_path)
    if split_ratios is None:
        split_ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

    subject_dirs = sorted(
        [d for d in raw_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    if not subject_dirs:
        raise FileNotFoundError(f"No subject directories in {raw_dir}")

    records = []
    for sd in subject_dirs:
        records.extend(_scan_subject(sd))

    df = pd.DataFrame(records)

    rng = np.random.RandomState(seed)
    splits = []
    for _, group in df.groupby("subject_id"):
        n = len(group)
        idx = rng.permutation(n)
        t_end = int(n * split_ratios["train"])
        v_end = t_end + max(1, int(n * split_ratios["val"]))
        labels = ["test"] * n
        for i in idx[:t_end]:
            labels[i] = "train"
        for i in idx[t_end:v_end]:
            labels[i] = "val"
        splits.extend(labels)
    df["split"] = splits

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df), manifest_path)

    log.info("manifest_built", path=str(manifest_path), samples=len(df),
             subjects=df["subject_id"].nunique(),
             splits=df["split"].value_counts().to_dict())
    return df


class BiometricDataset(Dataset):

    def __init__(self, manifest, split, label_map,
                 iris_tf=None, finger_tf=None,
                 iris_base_tf=None, finger_base_tf=None,
                 tensor_store=None, shard_cache_size=8):
        self.samples = manifest[manifest["split"] == split].reset_index(drop=True)
        self.label_map = label_map
        self.split = split
        self.iris_tf = iris_tf
        self.finger_tf = finger_tf
        self.iris_base_tf = iris_base_tf
        self.finger_base_tf = finger_base_tf
        self._shard_index = None
        self._shards = []
        self._shard_cache = {}
        self._max_cached_shards = shard_cache_size
        if tensor_store:
            self._build_shard_index(tensor_store)
        log.info("dataset", split=split, n=len(self.samples),
                 classes=len(label_map), shards=len(self._shards))

    def _build_shard_index(self, store_path):
        split_dir = Path(store_path) / f"split={self.split}"
        self._shards = sorted(split_dir.glob("shard_*.parquet"))
        self._tensor_shape = json.loads(pq.read_schema(self._shards[0]).metadata[b"tensor_shape"])
        self._shard_index = {}
        for si, sp in enumerate(self._shards):
            ids = pq.read_table(sp, columns=["sample_id"]).column("sample_id")
            for ri in range(len(ids)):
                self._shard_index[ids[ri].as_py()] = (si, ri)

    def _read_shard(self, shard_idx):
        if shard_idx in self._shard_cache:
            return self._shard_cache[shard_idx]
        if len(self._shard_cache) >= self._max_cached_shards:
            self._shard_cache.pop(next(iter(self._shard_cache)))
        table = pq.read_table(self._shards[shard_idx])
        self._shard_cache[shard_idx] = table
        return table

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples.iloc[idx]
        sample_id = row["sample_id"]
        return {
            "iris": self._get(sample_id, "iris", row["iris_path"],
                              self.iris_base_tf, self.iris_tf),
            "fingerprint": self._get(sample_id, "fingerprint", row["fingerprint_path"],
                                     self.finger_base_tf, self.finger_tf),
            "label": self.label_map[row["subject_id"]],
            "sample_id": sample_id,
        }

    def _get(self, sample_id, mod, raw_path, base_tf, aug_tf):
        if self._shard_index is not None:
            si, ri = self._shard_index[sample_id]
            table = self._read_shard(si)
            raw = table.column(mod)[ri].as_py()
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(self._tensor_shape).copy())
            return aug_tf(t) if aug_tf else t

        img = Image.open(raw_path).convert("RGB")
        t = base_tf(img)
        return aug_tf(t) if aug_tf else t

    @staticmethod
    def make_label_map(manifest):
        subjects = sorted(manifest["subject_id"].unique())
        return {s: i for i, s in enumerate(subjects)}


def build_loaders(manifest, data_cfg, preproc_cfg,
                  tensor_store=None):
    label_map = BiometricDataset.make_label_map(manifest)

    aug = None
    if preproc_cfg.augmentations.enabled:
        ac = preproc_cfg.augmentations
        parts = []
        if ac.random_horizontal_flip > 0:
            parts.append(T.RandomHorizontalFlip(p=ac.random_horizontal_flip))
        if ac.random_rotation > 0:
            parts.append(T.RandomRotation(ac.random_rotation))
        if ac.color_jitter:
            parts.append(T.ColorJitter(**dict(ac.color_jitter)))
        if parts:
            aug = T.Compose(parts)

    has_store = tensor_store and Path(tensor_store).exists()
    if has_store:
        iris_base = finger_base = None
    else:
        ic, fc = preproc_cfg.transforms.iris, preproc_cfg.transforms.fingerprint
        iris_base = build_transform(tuple(ic.image_size), list(ic.mean), list(ic.std))
        finger_base = build_transform(tuple(fc.image_size), list(fc.mean), list(fc.std))

    lc = data_cfg.loader
    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = BiometricDataset(
            manifest, split, label_map,
            iris_tf=aug if is_train else None,
            finger_tf=aug if is_train else None,
            iris_base_tf=iris_base,
            finger_base_tf=finger_base,
            tensor_store=tensor_store,
            shard_cache_size=lc.shard_cache_size,
        )
        loaders[split] = DataLoader(
            ds, batch_size=lc.batch_size, shuffle=is_train,
            num_workers=lc.num_workers,
            pin_memory=lc.pin_memory and torch.cuda.is_available(),
            prefetch_factor=lc.prefetch_factor if lc.num_workers > 0 else None,
            persistent_workers=lc.persistent_workers and lc.num_workers > 0,
            drop_last=is_train,
        )
    return loaders
