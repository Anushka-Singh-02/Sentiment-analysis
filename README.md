# Sentiment Hybrid - Reproducible Code for Paper

This repository contains a minimal, reproducible implementation of the **Hybrid Transformer with Attention Pooling** used in the accompanying paper "Advances in Sentiment Analysis Using Transformer-Based Language Models".

## Contents
- `src/` - source code (model, dataset, training, inference, utils)
- `requirements.txt` - Python dependencies
- `experiments/` - example run scripts
- `results/` - place to store produced metrics and checkpoints
- `checkpoints/` - (created by training) stores trained models

## Quick start (small/smoke run)
1. Create a Python environment (recommended Python 3.9+)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. Run a quick small IMDB smoke test (this will download datasets & models):
```bash
python src/train.py --backbone bert-base-uncased --dataset imdb --small --epochs 1 --batch 8
```

3. Run inference:
```bash
python src/infer.py --ckpt checkpoints/hybrid_imdb_small.pt --text "I loved this movie, it was fantastic!"
```

## Reproducing paper experiments
Use `experiments/run_imdb.sh` and `experiments/run_twitter.sh` as starting points. See comments in `src/train.py` for configurable options such as `--backbone`, `--max_len`, `--distill`.

## Notes
- The repo is intended to be a clean, self-contained demonstration for reviewers. For full-scale experiments (full IMDB, full SemEval), increase `--epochs`, remove `--small`, and run on a GPU machine.
- Checkpoints will be saved under `checkpoints/`.
