"""Stage 1 of the RAG ablation: compare retrieval configurations.

Configurations: bm25, dense, rrf (bm25+dense), rrf+rerank, dense+rerank.
Metrics: Recall@{1,3,5,10} and MRR@10 against the gold abstract, with 95% bootstrap CIs.

Run once on the 1,000-abstract corpus, and again with --distractors to make retrieval hard:

    python ablation/retrieval_ablation.py --split val
    python ablation/retrieval_ablation.py --split val --distractors pubmedqa/data/ori_pqaa.json --max-distractors 20000

Outputs (in --out-dir): retrievals_<tag>_<split>.jsonl (top-10 ids per question per config,
consumed by generation_ablation.py) and retrieval_metrics_<tag>_<split>.csv.

Tune on --split val. Evaluate once on --split test for the numbers you report.
Requires: bm25s, txtai, sentence-transformers, numpy (pandas not needed).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (abstract_text, bootstrap_ci, frozen_split, gold_rank, load_pubmedqa,  # noqa: E402
                    recall_flags, rr_values, rrf_fuse)

KEEP = 10  # ranked ids stored per config


def build_corpus(pqal, distractor_path, max_distractors, seed):
    """Gold abstracts plus optional distractors from PQA-A, deduplicated by pubid."""
    corpus = {pid: abstract_text(e) for pid, e in pqal.items()}
    n_gold = len(corpus)
    if distractor_path:
        extra = load_pubmedqa(distractor_path)
        ids = [pid for pid in extra if pid not in corpus]
        if max_distractors and len(ids) > max_distractors:
            ids = random.Random(seed).sample(ids, max_distractors)
        for pid in ids:
            corpus[pid] = abstract_text(extra[pid])
    print(f"corpus: {n_gold} gold + {len(corpus) - n_gold} distractors = {len(corpus)}")
    return corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pqal", default="pubmedqa/data/ori_pqal.json")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--distractors", default=None, help="path to ori_pqaa.json (PQA-A)")
    ap.add_argument("--max-distractors", type=int, default=0, help="0 = use all")
    ap.add_argument("--candidates", type=int, default=25, help="first-stage depth (matches the 25/25 used so far)")
    ap.add_argument("--dense-model", default="neuml/pubmedbert-base-embeddings")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only first N questions (for smoke tests)")
    ap.add_argument("--out-dir", default="ablation_results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import bm25s
    from txtai import Embeddings

    pqal = load_pubmedqa(args.pqal)
    qids = frozen_split(pqal)[args.split]
    if args.limit:
        qids = qids[: args.limit]
    questions = [pqal[q]["QUESTION"] for q in qids]

    corpus = build_corpus(pqal, args.distractors, args.max_distractors, args.seed)
    doc_ids = list(corpus)
    texts = [corpus[d].lower() for d in doc_ids]
    tag = "distractors" if args.distractors else "gold_only"
    n = args.candidates

    # first-stage retrievers
    print("indexing bm25...")
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize(texts, stopwords="en"))
    print("indexing dense (slow on CPU for large corpora)...")
    dense = Embeddings(path=args.dense_model)
    dense.index([(d, t, None) for d, t in zip(doc_ids, texts)])

    pos, _ = bm25.retrieve(bm25s.tokenize([q.lower() for q in questions], stopwords="en"),
                           k=min(n, len(doc_ids)))
    bm25_ranked = [[doc_ids[int(i)] for i in row] for row in pos]
    dense_ranked = [[str(d) for d, _ in row] for row in dense.batchsearch(questions, n)]
    rrf_ranked = [rrf_fuse([b, d]) for b, d in zip(bm25_ranked, dense_ranked)]

    rankings = {"bm25": bm25_ranked, "dense": dense_ranked, "rrf": rrf_ranked}

    if not args.no_rerank:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(args.reranker, max_length=512)

        def rerank(first_stage):
            out = []
            for q, cands in zip(questions, first_stage):
                cands = cands[:n]
                scores = ce.predict([(q, corpus[c]) for c in cands], batch_size=16)
                out.append([c for c, _ in sorted(zip(cands, scores), key=lambda x: -x[1])])
            return out

        rankings["rrf+rerank"] = rerank(rrf_ranked)
        rankings["dense+rerank"] = rerank(dense_ranked)

    # write retrievals + metrics
    os.makedirs(args.out_dir, exist_ok=True)
    ret_path = os.path.join(args.out_dir, f"retrievals_{tag}_{args.split}.jsonl")
    with open(ret_path, "w") as f:
        for name, ranked in rankings.items():
            for qid, r in zip(qids, ranked):
                f.write(json.dumps({"pubid": qid, "config": name, "ranked_ids": r[:KEEP]}) + "\n")

    rows = []
    for name, ranked in rankings.items():
        ranks = [gold_rank(r[:KEEP], q) for q, r in zip(qids, ranked)]
        row = {"config": name, "corpus": tag, "corpus_size": len(corpus), "split": args.split, "n": len(qids)}
        for k in (1, 3, 5, 10):
            m, lo, hi = bootstrap_ci(recall_flags(ranks, k), seed=args.seed)
            row[f"recall@{k}"], row[f"recall@{k}_lo"], row[f"recall@{k}_hi"] = round(m, 4), round(lo, 4), round(hi, 4)
        m, lo, hi = bootstrap_ci(rr_values(ranks, KEEP), seed=args.seed)
        row["mrr@10"], row["mrr@10_lo"], row["mrr@10_hi"] = round(m, 4), round(lo, 4), round(hi, 4)
        rows.append(row)

    met_path = os.path.join(args.out_dir, f"retrieval_metrics_{tag}_{args.split}.csv")
    with open(met_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'config':14s} {'R@1':>14s} {'R@3':>14s} {'R@5':>14s} {'MRR@10':>14s}")
    for r in rows:
        cell = lambda k: f"{r[k]:.3f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]"
        print(f"{r['config']:14s} {cell('recall@1'):>14s} {cell('recall@3'):>14s} {cell('recall@5'):>14s} {cell('mrr@10'):>14s}")
    print(f"\nwrote {ret_path}\nwrote {met_path}")


if __name__ == "__main__":
    main()
