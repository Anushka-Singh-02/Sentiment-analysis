#!/bin/bash
# Example: small smoke test for IMDB
python src/train.py --backbone bert-base-uncased --dataset imdb --small --epochs 2 --batch 8
