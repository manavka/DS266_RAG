"""Stage 2 of the RAG ablation: how much does the generator depend on retrieval?

Conditions (all on the same frozen split, same decoding):
  none               no context
  gold               only the gold abstract (oracle retrieval)
  <config>@k<k>      top-k abstracts from a retrieval config (e.g. rrf+rerank@k3)
  <config>@k<k>-nogold  same, with the gold abstract removed (does the model ignore bad context?)

    # generate (GPU needed). Add --adapter <dir> for a LoRA adapter, --load-4bit to match earlier runs.
    python ablation/generation_ablation.py generate --retrievals ablation_results/retrievals_distractors_test.jsonl \
        --split test --configs rrf rrf+rerank --ks 1 3 --out-dir ablation_results/base_qwen

    # score (CPU ok): ROUGE + yes/no/maybe accuracy with bootstrap CIs and paired comparisons
    python ablation/generation_ablation.py score --split test --out-dir ablation_results/base_qwen --reference gold

NOTE: build_messages() is a generic prompt. When evaluating a fine-tuned model, replace it with the
exact prompt used in that model's training, or the comparison is confounded by a prompt shift.
Requires: transformers, torch, (peft, bitsandbytes optional), rouge-score, numpy.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (abstract_text, bootstrap_ci, extract_decision, frozen_split,  # noqa: E402
                    load_pubmedqa, paired_bootstrap)

SYSTEM = ("You are a biomedical expert. Answer the question with a concise, evidence-based "
          "long-form answer of one to three sentences.")


def build_messages(question, docs):
    if docs:
        ctx = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
        user = f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    else:
        user = f"Question: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def safe_name(cond):
    return cond.replace("+", "_").replace("@", "_")


def make_conditions(args, qids, pqal, retrievals):
    """-> {condition: {pubid: [docs]}}"""
    text = {q: abstract_text(pqal[q]) for q in qids}
    cut = lambda s: s[: args.max_doc_chars]
    conds = {"none": {q: [] for q in qids}, "gold": {q: [cut(text[q])] for q in qids}}
    for cfg in args.configs:
        for k in args.ks:
            conds[f"{cfg}@k{k}"] = {q: [cut(_doc(retrievals, pqal, i)) for i in retrievals[cfg][q][:k]] for q in qids}
            conds[f"{cfg}@k{k}-nogold"] = {
                q: [cut(_doc(retrievals, pqal, i)) for i in [x for x in retrievals[cfg][q] if x != q][:k]] for q in qids}
    return conds


_corpus_cache = {}


def _doc(retrievals, pqal, doc_id):
    """Abstract text for any retrieved id (gold or distractor)."""
    if doc_id in pqal:
        return abstract_text(pqal[doc_id])
    if not _corpus_cache:
        raise SystemExit("retrieved a non-gold id; pass --distractors <ori_pqaa.json> so text can be looked up")
    return abstract_text(_corpus_cache[doc_id])


def cmd_generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pqal = load_pubmedqa(args.pqal)
    if args.distractors:
        _corpus_cache.update(load_pubmedqa(args.distractors))
    qids = frozen_split(pqal)[args.split]
    if args.limit:
        qids = qids[: args.limit]

    retrievals = {}
    with open(args.retrievals) as f:
        for line in f:
            r = json.loads(line)
            retrievals.setdefault(r["config"], {})[r["pubid"]] = r["ranked_ids"]
    conds = make_conditions(args, qids, pqal, retrievals)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "auto"}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    for cond, docs_by_q in conds.items():
        path = os.path.join(args.out_dir, f"preds_{args.split}_{safe_name(cond)}.jsonl")
        done = set()
        if os.path.exists(path):  # resume
            with open(path) as f:
                done = {json.loads(l)["pubid"] for l in f}
        todo = [q for q in qids if q not in done]
        print(f"[{cond}] {len(done)} done, {len(todo)} to go")
        with open(path, "a") as out:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i: i + args.batch_size]
                prompts = [tok.apply_chat_template(build_messages(pqal[q]["QUESTION"], docs_by_q[q]),
                                                   tokenize=False, add_generation_prompt=True) for q in batch]
                enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                for q, g in zip(batch, gen):
                    answer = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    out.write(json.dumps({"pubid": q, "condition": cond, "prediction": answer}) + "\n")
                out.flush()


def cmd_score(args):
    from rouge_score import rouge_scorer

    pqal = load_pubmedqa(args.pqal)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    per_cond = {}
    for path in sorted(glob.glob(os.path.join(args.out_dir, f"preds_{args.split}_*.jsonl"))):
        rows = [json.loads(l) for l in open(path)]
        if not rows:
            continue
        cond = rows[0]["condition"]
        scores = {}
        for r in rows:
            e = pqal[r["pubid"]]
            s = scorer.score(e["LONG_ANSWER"], r["prediction"])
            dec = extract_decision(r["prediction"])
            scores[r["pubid"]] = {
                "rouge1": s["rouge1"].fmeasure, "rouge2": s["rouge2"].fmeasure, "rougeL": s["rougeL"].fmeasure,
                "parsed": 0.0 if dec is None else 1.0,
                "correct": 1.0 if dec == e["final_decision"] else 0.0,
                "words": float(len(r["prediction"].split())),
            }
        per_cond[cond] = scores

    metrics = ["rouge1", "rouge2", "rougeL", "parsed", "correct", "words"]
    summary = []
    for cond, sc in per_cond.items():
        row = {"condition": cond, "n": len(sc)}
        for m in metrics:
            mean, lo, hi = bootstrap_ci([v[m] for v in sc.values()])
            row[m], row[m + "_lo"], row[m + "_hi"] = round(mean, 4), round(lo, 4), round(hi, 4)
        summary.append(row)

    ref = per_cond.get(args.reference)
    paired = []
    if ref is None:
        print(f"reference condition '{args.reference}' not found; skipping paired tests")
    else:
        for cond, sc in per_cond.items():
            if cond == args.reference:
                continue
            common_ids = [q for q in sc if q in ref]
            for m in ("rouge1", "rougeL", "correct"):
                d, lo, hi, p = paired_bootstrap([sc[q][m] for q in common_ids], [ref[q][m] for q in common_ids])
                paired.append({"condition": cond, "vs": args.reference, "metric": m, "n": len(common_ids),
                               "diff": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p": round(p, 4)})

    for name, rows in (("generation_summary", summary), ("generation_paired", paired)):
        if rows:
            p = os.path.join(args.out_dir, f"{name}_{args.split}.csv")
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print("wrote", p)

    print(f"\n{'condition':26s} {'n':>4s} {'ROUGE-1':>20s} {'ROUGE-L':>20s} {'acc':>7s} {'parsed':>7s} {'words':>6s}")
    for r in summary:
        print(f"{r['condition']:26s} {r['n']:4d} "
              f"{r['rouge1']:.3f} [{r['rouge1_lo']:.3f},{r['rouge1_hi']:.3f}] "
              f"{r['rougeL']:.3f} [{r['rougeL_lo']:.3f},{r['rougeL_hi']:.3f}] "
              f"{r['correct']:7.3f} {r['parsed']:7.2f} {r['words']:6.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "score"):
        p = sub.add_parser(name)
        p.add_argument("--pqal", default="pubmedqa/data/ori_pqal.json")
        p.add_argument("--split", choices=["train", "val", "test"], default="val")
        p.add_argument("--out-dir", default="ablation_results/generation")
    g = sub.choices["generate"]
    g.add_argument("--retrievals", required=True)
    g.add_argument("--distractors", default=None, help="ori_pqaa.json, needed if retrievals contain distractor ids")
    g.add_argument("--configs", nargs="+", default=["rrf", "rrf+rerank"])
    g.add_argument("--ks", nargs="+", type=int, default=[1, 3])
    g.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    g.add_argument("--adapter", default=None)
    g.add_argument("--load-4bit", action="store_true")
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--max-doc-chars", type=int, default=2500, help="truncate each abstract (keeps prompts bounded)")
    g.add_argument("--limit", type=int, default=0)
    s = sub.choices["score"]
    s.add_argument("--reference", default="gold", help="condition the others are compared against")
    args = ap.parse_args()
    {"generate": cmd_generate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
