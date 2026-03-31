
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import structlog
from PIL import Image
from torchvision import transforms as T

log = structlog.get_logger()


def build_transform(image_size, mean, std):
    return T.Compose([T.Resize(tuple(image_size)), T.ToTensor(), T.Normalize(mean=mean, std=std)])


def _process_one(args):
    sample_id, modality, img_path, tf_kwargs = args
    tf = build_transform(**tf_kwargs)
    tensor = tf(Image.open(img_path).convert("RGB"))
    return sample_id, modality, tensor.numpy().tobytes()


def preprocess(manifest, processed_dir, tf_configs,
               backend="process", num_workers=8, shard_size=500):
    processed_dir = Path(processed_dir)
    existing = sorted(processed_dir.glob("split=*/shard_*.parquet"))
    if existing:
        total = sum(pq.read_metadata(f).num_rows for f in existing)
        log.info("preprocess_cached", shards=len(existing), samples=total)
        return {"ok": 0, "skipped": total * 2,
                "elapsed": 0, "throughput": 0}

    C = 3
    H, W = tf_configs["iris"]["image_size"]
    schema = pa.schema([
        ("sample_id", pa.string()),
        ("iris", pa.large_binary()),
        ("fingerprint", pa.large_binary()),
    ], metadata={b"tensor_shape": json.dumps([C, H, W]).encode()})

    ok = 0
    t0 = time.perf_counter()

    for split, split_df in manifest.groupby("split"):
        split_dir = processed_dir / f"split={split}"
        split_dir.mkdir(parents=True, exist_ok=True)

        sample_groups = []
        for _, row in split_df.iterrows():
            sample_id = row["sample_id"]
            tasks = []
            for mod, col in [("iris", "iris_path"), ("fingerprint", "fingerprint_path")]:
                tasks.append((sample_id, mod, row[col], tf_configs[mod]))
            sample_groups.append((sample_id, tasks))

        for shard_num, start in enumerate(range(0, len(sample_groups), shard_size)):
            chunk = sample_groups[start:start + shard_size]
            flat_tasks = [t for _, tasks in chunk for t in tasks]

            if backend in ("process", "thread"):
                cls = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
                with cls(max_workers=num_workers) as pool:
                    futures = {pool.submit(_process_one, t): t for t in flat_tasks}
                    results = [fut.result() for fut in as_completed(futures)]
            else:
                results = [_process_one(t) for t in flat_tasks]

            by_sample = {}
            for sample_id, mod, raw_bytes in results:
                by_sample.setdefault(sample_id, {})[mod] = raw_bytes
                ok += 1

            ids = [sample_id for sample_id, _ in chunk]
            batch = pa.table({
                "sample_id": ids,
                "iris": pa.array([by_sample[s]["iris"] for s in ids], type=pa.large_binary()),
                "fingerprint": pa.array([by_sample[s]["fingerprint"] for s in ids], type=pa.large_binary()),
            }, schema=schema)
            shard_path = split_dir / f"shard_{shard_num:05d}.parquet"
            pq.write_table(batch, shard_path)
            log.info("shard_written", path=str(shard_path.relative_to(processed_dir)), samples=len(ids))

    elapsed = time.perf_counter() - t0
    throughput = ok / elapsed

    log.info("preprocess_done", ok=ok,
             elapsed=f"{elapsed:.1f}s", throughput=f"{throughput:.1f} img/s")
    return {"ok": ok, "skipped": 0,
            "elapsed": elapsed, "throughput": throughput}
