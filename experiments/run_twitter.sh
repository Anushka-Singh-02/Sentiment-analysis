#!/bin/bash
# Example: small smoke test for SemEval/Twitter (3-way)
python src/train.py --backbone bert-base-uncased --dataset semeval --small --epochs 2 --batch 8
