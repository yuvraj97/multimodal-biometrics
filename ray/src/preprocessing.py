import json
import time
from pathlib import Path
from functools import lru_cache, partial
from concurrent.futures import ThreadPoolExecutor

import ray
import ray.data
from ray.autoscaler.sdk import request_resources

import cv2
import numpy as np
import torch
from torchvision.transforms import v2 as T

import pyarrow as pa
import pyarrow.parquet as pq
import structlog

log = structlog.get_logger()


def build_transform(image_size, mean, std):
    steps = [
        T.Resize(tuple(image_size)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=mean, std=std),
    ]
    return T.Compose(steps)


def _wait_for_cpus(target_cpus, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        available = ray.cluster_resources().get("CPU", 0)
        if available >= target_cpus:
            log.info("cluster_scaled", target=target_cpus, available=available)
            return
        log.info("waiting_for_cluster", target=target_cpus, available=available)
        time.sleep(10)
    available = ray.cluster_resources().get("CPU", 0)
    log.warning("scale_up_timeout", target=target_cpus, available=available)


def _cv2_load_resize(path, *, hw):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cv2.imread failed: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    return img.transpose(2, 0, 1).tobytes()


class TransformWorker:

    def __init__(self, tf_configs, label_map_ref):
        self._label_map = ray.get(label_map_ref)
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._loaders = {}
        for key in ("iris", "fingerprint"):
            hw = tuple(tf_configs[key]["image_size"])
            self._loaders[key] = lru_cache(maxsize=2048)(
                partial(_cv2_load_resize, hw=hw)
            )

    def _process_row(self, sample_id, subject_id, iris_path, fp_path):
        label = self._label_map[subject_id]
        iris = self._loaders["iris"](iris_path)
        fp = self._loaders["fingerprint"](fp_path)
        return sample_id, label, iris, fp

    def __call__(self, batch):
        futures = [
            self._pool.submit(
                self._process_row,
                batch.column("sample_id")[i].as_py(),
                batch.column("subject_id")[i].as_py(),
                batch.column("iris_path")[i].as_py(),
                batch.column("fingerprint_path")[i].as_py(),
            )
            for i in range(batch.num_rows)
        ]
        results = [f.result() for f in futures]
        ids, labels, iris_list, fp_list = zip(*results)
        return pa.table({
            "sample_id": list(ids),
            "label": pa.array(labels, type=pa.int32()),
            "iris": pa.array(iris_list, type=pa.large_binary()),
            "fingerprint": pa.array(fp_list, type=pa.large_binary()),
        })


def _process_split(split_name, manifest_dir, processed_dir,
                   read_cols, tf_configs, label_map_ref, shard_size,
                   compute_kwargs, num_blocks):
    split_dir = processed_dir / split_name
    sentinel = split_dir / "_SUCCESS"

    if sentinel.exists():
        log.info("split_cached", split=split_name)
        return split_name, 0

    split_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = manifest_dir / f"manifest_{split_name}.parquet"
    split_ds = ray.data.read_parquet(
        str(split_manifest), columns=read_cols,
        override_num_blocks=num_blocks,
    )

    split_ds = split_ds.map_batches(
        TransformWorker,
        batch_size=shard_size,
        batch_format="pyarrow",
        fn_constructor_kwargs={
            "tf_configs": tf_configs,
            "label_map_ref": label_map_ref,
        },
        num_cpus=0.5,
        zero_copy_batch=True,
        **compute_kwargs,
    )

    split_ds.write_parquet(
        str(split_dir),
        num_rows_per_file=5000,
    )

    split_rows = sum(
        pq.read_metadata(pf).num_rows
        for pf in split_dir.glob("*.parquet")
    )
    sentinel.write_text(f"rows={split_rows}\n")
    log.info("split_written", split=split_name, rows=split_rows)
    return split_name, split_rows


def preprocess(manifest_path, processed_dir, tf_configs, label_map,
               shard_size=500, cluster_cpus=0, scale_up_timeout=300):
    processed_dir = Path(processed_dir)

    all_done = all(
        (processed_dir / split / "_SUCCESS").exists()
        for split in ("train", "val", "test")
    )
    if all_done:
        log.info("preprocess_cached", dir=str(processed_dir))
        total = sum(
            pq.read_metadata(pf).num_rows
            for pf in processed_dir.rglob("*.parquet")
        )
        return {"ok": 0, "skipped": total, "elapsed": 0, "throughput": 0}

    processed_dir.mkdir(parents=True, exist_ok=True)

    with open(processed_dir / "label_map.json", "w") as f:
        json.dump(label_map, f)

    C = 3
    H, W = tf_configs["iris"]["image_size"]
    tensor_shape = [C, H, W]

    label_map_ref = ray.put(label_map)

    if cluster_cpus > 0:
        request_resources(num_cpus=cluster_cpus)
        _wait_for_cpus(cluster_cpus, timeout=scale_up_timeout)

    t0 = time.perf_counter()
    ok = 0
    manifest_dir = Path(manifest_path).parent
    read_cols = ["sample_id", "subject_id", "iris_path", "fingerprint_path"]
    num_blocks = max(4, int(cluster_cpus)) if cluster_cpus > 0 else 4

    compute_kwargs = {"concurrency": 4}
    if cluster_cpus > 0:
        compute_kwargs["concurrency"] = (2, max(cluster_cpus, 4))
        compute_kwargs["resources"] = {"preprocess": 1}

    try:
        pending = [
            s for s in ("train", "val", "test")
            if not (processed_dir / s / "_SUCCESS").exists()
        ]

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                s: pool.submit(
                    _process_split, s, manifest_dir,
                    processed_dir, read_cols, tf_configs, label_map_ref,
                    shard_size, compute_kwargs, num_blocks,
                )
                for s in pending
            }
            for split_name, fut in futures.items():
                _, rows = fut.result()
                ok += rows

    finally:
        if cluster_cpus > 0:
            request_resources(bundles=[])

    with open(processed_dir / "tensor_shape.json", "w") as f:
        json.dump(tensor_shape, f)

    elapsed = time.perf_counter() - t0
    throughput = ok / elapsed if elapsed > 0 else 0
    log.info("preprocess_done", ok=ok,
             elapsed=f"{elapsed:.1f}s", throughput=f"{throughput:.1f} img/s")
    return {"ok": ok, "skipped": 0, "elapsed": elapsed, "throughput": throughput}
