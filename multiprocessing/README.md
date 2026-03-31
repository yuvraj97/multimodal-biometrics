# Biometric MLOps

Iris + fingerprint biometric pipeline.

```bash
cd multiprocessing
pip install -r requirements.txt
make pipeline
```

Individual steps:

```bash
python scripts/build_manifest.py
python scripts/preprocess.py
python scripts/train.py
python scripts/infer.py --checkpoint checkpoints/best.pt --config checkpoints/config.yaml --iris img.bmp
```

Config overrides work via CLI args: `python scripts/train.py training.epochs=20 model.fusion=attention`

Tests: `make test` (unit), `make test-all` (+ integration), `make lint` (ruff)
