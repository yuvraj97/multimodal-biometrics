import pandas as pd

from src.data import build_manifest


def test_manifest(small_dataset, tmp_path):
    mp = tmp_path / "manifest.parquet"
    df = build_manifest(small_dataset, mp, seed=42)

    assert mp.exists()
    assert len(df) > 0
    assert {"sample_id", "subject_id", "iris_path", "fingerprint_path", "split"} <= set(df.columns)

    loaded = pd.read_parquet(mp)
    pd.testing.assert_frame_equal(df, loaded)

    for sid in df["sample_id"]:
        assert len(df[df["sample_id"] == sid]["split"].unique()) == 1

    assert set(df[df["split"] == "train"]["subject_id"]) == set(df["subject_id"])
