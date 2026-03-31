from pathlib import Path
import shutil

import kagglehub
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import structlog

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


def build_manifest(raw_dir, manifest_path, split_ratios=None, seed=42,
                   multiply=1):
    raw_dir, manifest_path = Path(raw_dir).resolve(), Path(manifest_path)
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

    if multiply > 1:
        replicas = []
        for k in range(multiply):
            replica = df.copy()
            replica["subject_id"] = replica["subject_id"].astype(str) + f"_r{k}"
            replica["sample_id"] = replica["sample_id"].astype(str) + f"_r{k}"
            replicas.append(replica)
        df = pd.concat(replicas, ignore_index=True)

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

    for split_name in ("train", "val", "test"):
        split_df = df[df["split"] == split_name]
        pq.write_table(
            pa.Table.from_pandas(split_df),
            manifest_path.parent / f"manifest_{split_name}.parquet",
        )

    log.info("manifest_built", path=str(manifest_path), samples=len(df),
             subjects=df["subject_id"].nunique(),
             splits=df["split"].value_counts().to_dict())
    return df


def make_label_map(manifest):
    subjects = sorted(manifest["subject_id"].unique())
    return {s: i for i, s in enumerate(subjects)}
