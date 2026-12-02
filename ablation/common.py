"""Shared helpers for the RAG ablation scripts (data split, RRF, metrics, bootstrap)."""
from __future__ import annotations

import json
import re

import numpy as np

SPLIT_SEED = 420  # same seed as Andrew_Make_RRF_Data.ipynb
RRF_K = 60


def load_pubmedqa(path):
    """Load a PubMedQA json file as {pubid(str): entry}."""
    with open(path) as f:
        return json.load(f)


def abstract_text(entry):
    return " ".join(entry["CONTEXTS"])


def frozen_split(pqal):
    """Return {'train','val','test'} -> list of pubid strings (700/100/200).

    Reproduces DataFrame.sample(frac=1, random_state=420) from Andrew's notebook,
    so every method can be evaluated on the identical examples.
    """
    keys = list(pqal)
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(keys))
    shuffled = [keys[i] for i in perm]
    return {"train": shuffled[:700], "val": shuffled[700:800], "test": shuffled[800:]}


def rrf_fuse(rankings, k=RRF_K):
    """Reciprocal rank fusion of several ranked id lists -> one fused id list."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# ---------- retrieval metrics ----------

def gold_rank(ranked_ids, gold_id):
    """1-based rank of the gold abstract, or None if it is not in the list."""
    for i, doc_id in enumerate(ranked_ids, start=1):
        if doc_id == gold_id:
            return i
    return None


def recall_flags(ranks, k):
    return np.array([1.0 if (r is not None and r <= k) else 0.0 for r in ranks])


def rr_values(ranks, k=10):
    return np.array([1.0 / r if (r is not None and r <= k) else 0.0 for r in ranks])


# ---------- statistics ----------

def bootstrap_ci(values, n_boot=10000, seed=0):
    """Mean and 95% percentile bootstrap CI."""
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Paired comparison of a - b over the same examples.

    Returns (mean diff, ci_low, ci_high, p) where p is a two-sided bootstrap p-value
    for 'difference is zero'.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(min(p, 1.0))


# ---------- PubMedQA decision extraction ----------

_DECISION_RE = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


def extract_decision(text):
    """First yes/no/maybe word in the text, else None.

    Weak heuristic: PubMedQA long answers often never say yes/no, so always report
    the parse rate next to accuracy.
    """
    m = _DECISION_RE.search(text or "")
    return m.group(1).lower() if m else None
