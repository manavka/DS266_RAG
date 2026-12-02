# Project Proposal Review

The course PDF (`FinalProject.pdf`) is the final-project rubric, not the group's proposal. The proposal below was inferred from the repo's code and results. Nothing was re-run for this review.

## What the proposal appears to be

**Question:** Does domain-adapting the generator in a biomedical RAG pipeline improve long-form answers on PubMedQA, and which adaptation method works best with only 700 training examples?

- **Data:** the 1,000 expert-labeled PubMedQA questions (`pqa_labeled`), split 70/10/20. The target is the `LONG_ANSWER` field.
- **Retrieval (shared):**
  - BM25 (`bm25s`) and PubMedBERT dense embeddings, fused with RRF.
  - A `bge-reranker-v2-m3` reranker on top.
  - The top 3 abstracts go into the prompt.
- **Generator:** Qwen2.5-7B-Instruct, plus Llama 3.2 1B for some prompt-tuning runs.
- **One adaptation method per person** (satisfies the rubric's "each member works on a separate model" rule):
  - Manav: LoRA, with ablations over rank, target modules, learning rate, epochs and loss masking.
  - Andrew: prompt tuning (soft prompts).
  - Brent: full SFT.
- **Baselines:** Qwen with retrieval but no adaptation, and Claude Sonnet 5.5 answering with no retrieval in 3 sentences or fewer.
- **Metrics:** BLEU, ROUGE-1/2/L, METEOR and sentence-embedding similarity against the long answer.
- **Current results (n=300):**

| Model | ROUGE-1 | ROUGE-L |
|---|---|---|
| Base Qwen + RAG | 0.326 | 0.211 |
| Prompt tuning | 0.369 | 0.278 |
| LoRA (best, r32) | 0.373 | 0.283 |
| Full SFT (best) | 0.381 | 0.285 |

## Suggested changes, by rubric weight

**1. Retrieval is nearly trivial, which weakens the RAG claim.**
- The corpus is only the 1,000 gold abstracts, so Recall@1 is 95-98% by construction. The corpus is also labeled `train+test`.
- Retrieval is therefore close to oracle context. You are testing "generate from the gold abstract", not RAG.
- Add the `pqaa_*` abstracts already in `pubmedqa/data` as distractors (~200k) and re-report recall.
- Add ablations: no retrieval, gold-only, BM25 only, dense only, RRF with and without reranking, and top-k of 1/3/5.
- Report that RRF (96.6% R@1) is worse than dense alone (98.0%) at R@1, and explain why.

**2. The experiments aren't comparable across members.**
- Manav's files use a 700/300 split (`lora_runs/rag_*.jsonl`). Andrew's shared files use 700/100/200 (`pubmedqa_*_rrf.jsonl`). Brent's SFT carves 70 validation examples out of the 700 training examples and evaluates on 300.
- Hyperparameters appear to have been picked by looking at test-set metrics.
- Fix: one frozen split, a validation set used only for tuning, and every method evaluated once on the same held-out test set, with the same decoding settings and the same quantization. LoRA and the baseline ran in 4-bit while SFT ran in bf16.

**3. The statistics can't support the conclusions.**
- Per-example standard deviations are about 0.11, but the LoRA ablation differences are about 0.005-0.01. Most of those are noise.
- Add bootstrap confidence intervals and paired significance tests, plus 3 seeds for the headline methods.
- The two identical `r16_attn_default` reruns agree to within 0.0003, so decoding is stable. The gaps between configs are what's too small.

**4. The objective is weak and needs justification.**
- N-gram overlap against a one-or-two-sentence reference rewards length and style, not correctness.
- Prompt tuning has a *lower* METEOR (0.259) than the unadapted baseline (0.310) despite a higher ROUGE. That looks like a length effect, so report output lengths.
- Add the standard PubMedQA metric: accuracy and macro-F1 on yes/no/maybe, extracted from the generated answer. You already have `final_decision` and an "always yes" baseline in the Llama notebook.
- Add a faithfulness measure: an NLI or claim-support check against the retrieved context, or an LLM judge on a ~50-example sample with a small human spot-check.
- Use a different model as judge than the one used as a baseline (Sonnet).
- BERTScore or BioBERT-based scores are a cheap addition.

**5. The baselines are inconsistent.** The Sonnet baseline answers in 3 sentences with no context, so it differs in both length and retrieval from the Qwen systems. Either give it the same retrieved context and length limit, or label it as a separate "no-retrieval frontier model" reference. Also add a fine-tuned model *without* retrieval, so you can separate "learned the answer style" from "learned to use context".

**6. Frame it as a research question with a hypothesis.**
- The unifying story could be: how do LoRA, prompt tuning and full SFT compare at 700 examples in terms of quality, trainable parameters and compute, and do they learn to use context or just the style?
- You already log trainable parameters and runtime, so a quality-versus-cost table is nearly free.
- Be explicit about who has done this before and what you do differently. The proposal needs at least 4 real citations. For example:
  - PubMedQA (Jin et al. 2019)
  - LoRA
  - Prompt tuning (Lester et al. 2021)
  - RAG (Lewis et al. 2020)
  - RRF (Cormack et al. 2009)
  - BioASQ
  - Medical-RAG work such as MedRAG/MIRAGE.

**7. Methodology and analysis is worth 50%, so add error analysis.**
- Your `fullseq_loss` run has the lowest training loss (1.60) but worse metrics than answer-only loss, and 2-epoch SFT has a *rising* eval loss (1.82 -> 1.96) with flat metrics. Both are the "loss patterns" the rubric asks about, so write them up.
- Add a breakdown by yes/no/maybe class and by question type.
- Add 10-20 qualitative failure cases, including hallucinated claims and cases where the model ignores the context.
- Check for contamination: Qwen and Sonnet may have seen PubMedQA.
- Optionally train on the unlabeled `pqaa` set to test whether more data changes the ranking.

**8. Smaller items.**
- The README is a stub. Add a requirements file and instructions.
- Remove `lora_runs-old/` and the committed adapter weights.
- The pipeline code is copy-pasted across notebooks, so move the shared code into a module.
- Write an authors' contributions section for the report.

## If time is short

The due date is Monday, so do these first:
1. Freeze one split and re-evaluate all methods on it (item 2).
2. Add confidence intervals (item 3).
3. Add yes/no/maybe accuracy and a small faithfulness check (item 4).
4. Add the retrieval ablations and distractor corpus (item 1).
5. Write the error analysis (item 7).
