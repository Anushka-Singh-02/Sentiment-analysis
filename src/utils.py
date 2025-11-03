import random, numpy as np, torch
from sklearn.metrics import f1_score, accuracy_score

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def compute_metrics(preds, labels):
    import numpy as _np
    preds = _np.argmax(preds, axis=1)
    acc = accuracy_score(labels, preds)
    try:
        f1_macro = f1_score(labels, preds, average='macro')
    except Exception:
        f1_macro = 0.0
    return {'accuracy': acc, 'f1_macro': f1_macro}
