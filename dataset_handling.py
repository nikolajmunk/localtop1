import gc
import os
from contextlib import contextmanager

import numpy as np

from input_generators import sample_unit_vectors_dot_between

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = os.path.join(HERE, "embeddings")

@contextmanager
def load_dataset(load_fn):
    """Load a dataset and clean up large arrays on exit."""
    data, queries, alpha, beta, name = load_fn()
    try:
        yield data, queries, alpha, beta, name
    finally:
        del data
        del queries
        gc.collect()

def load_sms():
    N_QUERY_HOLDOUT = 20
    rng = np.random.default_rng(107)
    vecs = np.load(os.path.join(EMB_DIR, "sms_vecs.npy")).astype(np.float64)
    labels = np.load(os.path.join(EMB_DIR, "sms_labels.npy"))
    spam_idx = np.where(labels == 1)[0]
    
    # Randomly select held-out query indices
    holdout_idx = rng.choice(spam_idx, size=N_QUERY_HOLDOUT, replace=False)
    holdout_mask = np.zeros(len(labels), dtype=bool)
    holdout_mask[holdout_idx] = True

    corpus_mask = ~holdout_mask
    corpus     = vecs[corpus_mask].astype(np.float64)
    is_flagged = labels[corpus_mask] == 1

    queries = vecs[holdout_idx].astype(np.float64)

    return corpus, queries, 0.50, 0.30, "SMS"

def load_adversarial(alpha=0.5, beta=0.3, n=10000, d=10, close_fraction=1/100):
    q = np.array([1]+[0]*(d-1))
    # close_count = 1000
    close_count = int(np.ceil(n * close_fraction))
    far_count = n - close_count
    vecs = np.concatenate([
        sample_unit_vectors_dot_between(close_count, q, alpha, min(alpha+0.01, 1)),
        sample_unit_vectors_dot_between(far_count, q, max(beta-0.01, 0), beta),
    ])
    return vecs, [q], alpha, beta, fr"Adversarial"
