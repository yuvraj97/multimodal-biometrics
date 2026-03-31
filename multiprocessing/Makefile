.PHONY: install test test-all lint manifest preprocess train pipeline clean

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short -m "not integration"

test-all:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/ scripts/

manifest:
	python scripts/build_manifest.py

preprocess:
	python scripts/preprocess.py

train:
	python scripts/train.py

pipeline: manifest preprocess train

clean:
	rm -rf data/processed/ checkpoints/ outputs/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
