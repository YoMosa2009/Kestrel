# 13 — Kestrel V4 research survey

> **Status (2026-12-07): research only. Nothing in this doc has been trained, run or measured
> on Kestrel.** It condenses the V4 research sweep of 2026-12-07 into one reference. The plan
> that follows from it is [docs/14](14-v4-plan.md); the design paper is
> [papers/kestrel-v4-paper.md](papers/kestrel-v4-paper.md).
>
> **Inputs.** The synthesized report
> [reports/Kestrel V4 research roadmap.md](../reports/Kestrel%20V4%20research%20roadmap.md) and the eight
> notes files in
> [research_notes/Kestrel V4 research roadmap/](../research_notes/Kestrel%20V4%20research%20roadmap/):
> `kestrel_internal_history`, `looped_transformers`, `glm54_primary_sources`,
> `early_fusion_vision`, `long_context`, `data_and_training`, `architecture_components_gallery`,
> `open_weight_releases_2026`. Where they disagree, the report wins, and for GLM-5.4
> `glm54_primary_sources.md` (read from Z.ai's own blog and docs) wins over every other note.
> No new research was done for this doc.

**Confidence tags** used on every finding:

| tag | meaning |
|---|---|
| **verified primary** | read on the primary source on 2026-12-07 (the paper, the vendor's own blog or docs, a Hugging Face config, or this repo) |
| **secondary** | news, trackers, a curator's summary of a vendor claim, a search snippet, or a paper cited from prior knowledge and marked "not re-fetched" in the notes |
| **extrapolated** | arithmetic or inference applied to Kestrel. No source tests it at Kestrel's scale |

Dates are publication or first-submission dates as recorded in the notes. arXiv IDs and URLs are
copied from the notes unchanged.

---

## 0. Corrections to premises in the research brief and notes

These were checked against the repo and the primary sources. They hold throughout docs 13, 14
and the paper.

| # | premise | what is true | source | tag |
|---|---|---|---|---|
| 1 | "Kestrel trains looped at a fixed R=2" | Training already samples R ∈ {1, 2, 3} with p = (0.25, 0.50, 0.25). The draw happens on every forward call, so each micro-batch inside gradient accumulation gets its own R. R=2 is only the inference default | `kestrel/config.py:53`, `kestrel/train.py` line 475, `kestrel/model.py` line 402 | verified primary |
| 2 | "Kestrel uses AdamW; try Muon" | The optimizer is already **Muon** (2-D non-embedding matrices) **plus AdamW** (embedding, 1-D params, depthwise convs, PKM value tables). A Muon-vs-AdamW A/B is not a priority | `kestrel/optim.py` | verified primary |
| 3 | "Kestrel uses a SuperBPE superword tokenizer" | SuperBPE **failed its gate** (~16% token reduction vs the 18% gate) and was not adopted. The shipped tokenizer is a standard 49,152-entry byte-level BPE, digit-split. It is still project-specific, so off-the-shelf same-vocabulary logit distillation stays blocked | [NANO_RUNBOOK.md](../NANO_RUNBOOK.md), `tokenizer/kestrel-bpe.json` | verified primary |
| 4 | "Copy is 0%, so in-context copying fails" | "Verbatim copy 0%" is a **memorization** metric: the share of generated 20-grams found in the training corpus. **Lower is better.** It is not an in-context copy test. What is true is that Kestrel has **no in-context retrieval eval at any length** (no passkey, NIAH or MQAR) | `scripts/eval_generalization.py`, `scripts/eval_context.py` | verified primary |
| 5 | "GLM-5.4's loop gave +15% MMLU-Pro and +12% GPQA" | The primary iso-parameter table shows **+3.4 points on MMLU-Pro (71.65 → 75.05) and +8.7 points on GPQA-Diamond (47.58 → 56.26)**. As relative gains these are +4.7% and +18.2% (arithmetic), so the secondary figures match neither reading | [Z.ai blog, 2026-11-23](https://z.ai/blog/glm-5.4) vs [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice) | verified primary (table); secondary (VentureBeat) |

Two smaller corrections: the gallery URL given in the brief (`sebastianraschka.com/llm-architecture`)
returns 404; the live gallery is
[sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/).
And the per-token KV figure of ~2.5 KiB in `long_context.md` ignores looping; with per-pass
caches at R=2 it is ~3.5 KiB (§2.4).

---

## 1. Where Kestrel stands (V3, 2026-11-04)

All figures from the repo, via `kestrel_internal_history.md`. Tag: **verified primary**.

| item | value |
|---|---|
| parameters | 157.2M (125.8M non-embedding, which includes 21.2M PKM) |
| layout | 20 blocks: 5 entry + 10 looped core + 5 exit. Every 4th block is attention: blocks 3 (entry), 7 and 11 (core), 15 and 19 (exit) |
| mixers | 15 NoPE GLA blocks (causal conv k=4, L2-normed q/k, per-head scalar decay, SiLU output gate) + 5 GQA blocks (10 heads / 2 KV, QK-RMSNorm, RoPE with PI ×4) |
| memory | 2 PKM sites at blocks 7 and 14 (both in the core), 128² = 16,384 slots each, top-k 8 |
| width | d_model 640, head_dim 64, d_ff 1792 (SwiGLU), tied 49,152 embedding |
| context | 4,096 (PI ×4, 1,000 steps ≈ 0.2B tokens) |
| tokens seen | 4.759B pretraining, about 30 tokens per parameter |
| engine | C# .NET 8, custom-arch GGUF; ~23 tok/s decode on 12 CPU threads; f32 parity ≤0.0001, f16 ≤0.017, argmax 100% at R=1–3 |

**Parameter split** (hand-computed from the code; sums to ~157.4M):

| part | params | share |
|---|---|---|
| 20 SwiGLU MLPs (3.44M each) | 68.8M | 43.7% |
| tied embedding (49,152 × 640) | 31.46M | 20.0% |
| 15 GLA mixers (~2.06M each) | 30.9M | 19.6% |
| 2 PKM sites | ~21.2M | 13.5% |
| 5 GQA mixers (983K each) | 4.9M | 3.1% |

This split is why vocabulary growth and MoE are poor levers at fixed size (§5): a third of the
model is already lookup tables, and softmax attention is only 3%.

**What worked:** the Phase C corpus (val_mean 2.523 → 1.770); 4k PI (loss at 3k–4k 1.868 → 1.580,
no regression at 1k); assistant-only SFT loss; the V3 SFT audit; quality continued pretraining on
unseen second-half source files (val_mean 1.6345 → 1.5976, −2.3%); Roost one-fact-per-row (100%
self-fact recall).

**What did not:** MTP (worse on 10 of 10 domains, −6.1% speed); UltraFeedback DPO (facts 48.3% →
38.3%, harmful refused 18.0% → 3.3%, fact answers 18 → 68 words); SuperBPE (16% vs 18% gate);
R=3 never beat R=2 (v0.2 probe: R1 1.8726, R2 1.8527, R3 1.8531); arithmetic 0% throughout; chat
fact accuracy flat at 48.3% after step 4's −2.3% val loss.

**Measured compute** ([HANDOFF.md](../HANDOFF.md), [docs/11](11-v3-plan.md)):

| runtime | tok/s at seq 4096 | units/hour | units per 1B tokens |
|---|---|---|---|
| A100-SXM4-40GB | 16.3k (with evals and Drive saves) – 17.9k (bench) | ~6.73 | 104–115 |
| G4 (RTX PRO 6000 Blackwell, 96 GB) | 22–23.5k | ~10.05 | 119–127 (arithmetic from the raw figures) |

The project logged the G4 as "~13% more per token"; the raw figures give 13–21% more, depending
on which A100 figure is the baseline. On the A100, any checkpointing lighter than every block
ran out of memory. No G4 or A100 measurement exists above seq 4096 or with image tokens.

---

## 2. Looped transformers, including GLM-5.4

### 2.1 GLM-5.4 (primary sources)

Read in full on 2026-12-07 from the [Z.ai blog "GLM-5.4: Toward Generalized Coding with Our First
Loop Transformer", 2026-11-23](https://z.ai/blog/glm-5.4) and the
[Z.ai developer docs](https://docs.z.ai/guides/llm/glm-5.4). Tag: **verified primary** unless noted.

- **What it is.** Z.ai's first "Loop Transformer", **adapted from the pretrained GLM-5 base by
  continued training**, not trained looped from scratch. Z.ai's reason: "looped models trained
  from scratch still lag behind unshared models under the same pre-training compute budget."
- **Layout.** 78 layers: prelude L1–26, loop L27–54 run twice with shared weights, coda L55–78.
  The loop is ~36% of unique layers (Kestrel's core is 50%).
- **Damp Gate.** Per pass: x_k = x_{k−1} + β_k ⊙ (h_k − x_{k−1}), β_k = sigmoid(Linear(RMSNorm(x))),
  independent per token and per iteration. Added because writing loop outputs straight into the
  hidden state made activation norms blow up. After training, pass 1 writes conservatively and
  pass 2 opens the gates; harder tokens get larger pass-1 writes.
- **Hybrid KV cache.** Pass 2 reuses pass 1's sparse KV (KV latent + top-k, k = 2048 in the
  figure) and indexer output, plus its own local sliding window. The figure label reads "128-tok
  window"; the label is small, so 128 is a likely reading. An extra loop costs one window of KV,
  not a second full-context cache. Index reuse performed "nearly identically" to recomputing.
- **Validation ladder:** 1B, 4B, 30B and 750B base sizes.
- **Iso-parameter ablation** (30B, same architecture as the 750B base, ~10% more training
  compute, after 200K long-context SFT, thinking on):

  | benchmark | baseline | + loop | points | avg. length change |
  |---|---|---|---|---|
  | AIME25 | 19.17 | 30.42 | +11.3 | −635 tokens (−2%) |
  | GPQA-Diamond | 47.58 | 56.26 | +8.7 | −2,473 tokens (−11.7%) |
  | AA-LCR | 40.33 | 47.67 | +7.3 | −539 tokens (−9.7%) |
  | MMLU-Pro | 71.65 | 75.05 | +3.4 | −863 tokens (−14.9%) |
  | IFBench | 50.20 | 53.47 | +3.3 | −763 tokens (−13.0%) |

  Z.ai's framing: "memory-intensive tasks benefit from more parameters, while reasoning-intensive
  tasks benefit from more effective compute."
- **Limits and status.** "Marathon thinking" loops; adaptive compute is future work. Input is
  "Text Embedding + Projected 24-layer ViT Features", so it is **not encoder-free**. Context 1M,
  max output 128K. **Weights not open**: "We plan to open-source the model weights responsibly
  after completing necessary safety hardening" (no date, no license). **No arXiv paper**; the blog
  is the write-up (alphaXiv mirrors it under the non-arXiv ID "2611.glm-5",
  [alphaXiv](https://www.alphaxiv.org/abs/2611.glm-5)).

**Implication for Kestrel.** Kestrel already has GLM-5.4's prelude/loop/coda shape and already
loops the middle. What it lacks is the stabilization package. The Damp Gate is directly portable
at 641 parameters per pass (scalar, 640→1 + bias) or ~0.41M (vector, 640→640 + bias). For a
**retrofit**, initialize the gate bias high so β ≈ 1: then x = h, which is exactly V3's current
behaviour (**extrapolated**). GLM's hybrid KV matters less here than the headlines suggest (§2.4).

### 2.2 The research line (2018–2026)

| work | date | key numbers | tag |
|---|---|---|---|
| Huginn-3.5B, [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) / [HTML v2](https://arxiv.org/html/2502.05171v2) | 2025-02-07 | 3.5B, 800B tokens; prelude 2 / core 4 / coda 2; input injection every iteration; r̄=32, backprop last 8. **Two failed runs:** one collapsed, one learned to ignore the recurrent state (perplexity identical at r=1 and r=32). Fixed with sandwich norm and peak LR 4e-5. ARC-E 49.07 (r=4) → 69.91 (r=32); GSM8K CoT r=1 scored 0 | verified primary |
| Ouro / LoopLM, [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) / [HTML v2](https://arxiv.org/html/2510.25741v2) | 2025-10 | 1.4B and 2.6B, 7.7T tokens, 4 steps (8 caused loss spikes). Ouro-1.4B vs Qwen3-4B: MMLU 67.35 vs 73.19, MATH500 82.40 vs 59.60. **~2 bits of knowledge per parameter, looped or not**; looping improves knowledge manipulation, not storage. Peaks at trained depth (MMLU 67.45 → 64.49 at 8 steps). Decode with last-step KV cuts memory 4× within ~0.3 GSM8K; first-step-only KV collapses GSM8K to 18.73 | verified primary |
| Iso-Depth Scaling Laws, [arXiv:2604.21106](https://arxiv.org/abs/2604.21106) | 2026-04-22 (v4 2026-10-28) | L = E + A(N_once + r^φ·N_rec)^−α + B·D^−β, **φ = 0.46**. At matched training compute, unique layers win. 410M at r=4 ≈ 580M non-looped in loss, at ≈1B training cost. Truncated BPTT lowers φ to 0.38; hyperconnections raise it to 0.65 | verified primary |
| STARS, [arXiv:2605.26733](https://arxiv.org/abs/2605.26733) | 2026-05-26 | Looped LMs peak then collapse past the trained depth; Jacobian spectral-radius regularization plus random loop sampling stabilizes. No numbers in abstract | verified primary |
| ELR, [arXiv:2610.12582](https://arxiv.org/abs/2610.12582) | 2026-10-08 | Gated state update with learned step size, loop counts mixed within each optimizer update, **zero-init loop-index conditioning**; can start late in pretraining. 4B dense: −0.52 at 1 loop, **+7.25 at 4 loops** (ten-task average). Last-loop-only KV keeps memory at the 1-loop level | verified primary |
| MixerLoop, [arXiv:2608.18230](https://arxiv.org/abs/2608.18230) | 2026-08-18 | Repeat only the Gated DeltaNet mixer. At 110M it keeps 41.5% of full-loop CORE gain with 45.9% fewer recurrent projection FLOPs | verified primary |
| MoR, [arXiv:2507.10524](https://arxiv.org/abs/2507.10524) | 2025-07-14 | Per-token recursion depth via routers, 135M–1.7B. Abstract-level only | verified primary (abstract) |
| PLT, [arXiv:2510.24824](https://arxiv.org/abs/2510.24824) | 2025-10-28 | First-loop KV shared with later loops plus gated sliding-window attention; cross-loop parallelism | verified primary (abstract) |
| Retrofitted recurrence, [arXiv:2511.07384](https://arxiv.org/abs/2511.07384) | 2025-11-10 | Converts pretrained LMs to depth-recurrent with a curriculum that raises recurrences; beats post-training at equal compute on math | verified primary (abstract) |
| Saunshi et al., [arXiv:2502.17416](https://arxiv.org/abs/2502.17416) | 2025-02 | Looped models: worse perplexity than iso-FLOP non-looped, equal or better on reasoning | secondary (not re-fetched) |
| TRM, [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) | 2025-10-06 | 7M params, 45% ARC-AGI-1, 8% ARC-AGI-2 | verified primary |
| Inkling 2 Mini, [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/) | 2026-11-20 | Middle 12 of 24 layers × 3 passes; prelude output to every pass; cross-pass gate **starts fully closed**. Middle looping beat end looping on **27 of 28** evals; looping "over 50% more compute-efficient" on the scaling ladder; non-looped 7.5% cheaper per step. A variable-loop research model kept improving on N-hop lookup to 10 loops (2× training max) | verified primary |
| Nanbeige 4.2 3B, via [Raschka, Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) | 2026-09-09 | 22 layers × 2. Two passes best cost/benefit; training from scratch beat upcycling; **sharing KV across passes halved it but hurt quality**, so separate caches kept | secondary |
| Dory1.0 4B, via [Raschka looped explainer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing.md) | 2026-10-16 | 8 + 20×2 + 8; re-injects the input-stack output and L2-normalizes before each pass; nGPT-style residuals; gated GQA | secondary |

Not verified beyond search listings: LT2 ([arXiv 2605.20670](https://arxiv.org/html/2605.20670)),
Looped State-Space LMs, and several 2026 titles listed in `looped_transformers.md`. No study
combines looping with product-key memory, and none tests GLA specifically inside a loop.

### 2.3 What the evidence says, applied to Kestrel

1. **Looping is a reasoning lever, not a knowledge lever.** Ouro (~2 bits/param either way),
   Huginn ("less capacity to memorize facts"), and GLM-5.4's table (largest gains AIME/GPQA,
   smallest MMLU-Pro/IFBench) agree. **verified primary**
2. **The flat R=2-vs-R=3 result fits a mild Huginn failure** (the model learns to under-use extra
   passes). Kestrel has no gate, no re-injection and no loop-index signal. **extrapolated**
3. **Scaling-law expectation.** At φ=0.46, Kestrel's 10 once-run + 10 looped blocks behave like
   ~23.8 unique blocks at R=2 and ~26.6 at R=3, not 30 and 40. The law was fit on transformer
   stacks, not GLA hybrids. **extrapolated**
4. **Recommended package** (report): (a) Damp Gate per core pass, bias initialized high for the
   retrofit; (b) additive re-injection of the entry-stack output before each pass with a
   zero-initialized scale (Dory1.0, Huginn, Inkling 2 Mini); (c) zero-initialized loop-index
   embeddings, ~2.6K params (ELR); (d) R ∈ {1, 2, 3, 4} with p ≈ (0.15, 0.45, 0.25, 0.15), mean
   ~2.4, ~+10–15% block FLOPs (+13% by arithmetic: 34 vs 30 blocks), **full backprop** (truncation
   lowers φ to 0.38). Inkling's "starts closed" init suits introducing a loop from scratch, not
   retrofitting a working one. **extrapolated** (each component **verified primary** at ≥1B)
5. **Defer** per-token adaptive exit (MoR, Ouro gates) and Coconut-style latent reasoning: at batch
   size 1 on CPU every skipped pass still has to update its GLA state. MixerLoop is a speed
   ablation only. **extrapolated**

### 2.4 KV cache with looping

Only 2 of Kestrel's 5 attention blocks sit in the loop. At R=2 there are 7 attention executions
per token (1 + 2×2 + 2), each storing K and V for 2 KV heads × 64 dims: **~3.5 KiB/token at fp16,
~112 MiB at 32k, ~448 MiB at 128k**. At R=4: 11 executions, ~5.5 KiB/token, ~704 MiB at 128k.
GLM-style reuse would trim R=2 toward ~2.5 KiB/token plus a window. **extrapolated** (arithmetic)

The reuse evidence conflicts: Nanbeige found shared KV hurt quality (**secondary**); Ouro found
last-pass-only KV nearly lossless at decode but first-pass-only collapsed GSM8K (**verified
primary**). **Keep per-pass caches by default**; test last-pass KV at decode only if CPU memory at
128k becomes binding.

---

## 3. Long context

| work | date | key numbers | tag |
|---|---|---|---|
| Kimi Linear, [HTML](https://arxiv.org/html/2510.26692) | 2025-10-30 | 3:1 KDA:MLA, **all MLA layers NoPE**. RULER@128K: NoPE 84.3 vs its own RoPE variant **78.8**. Ratio ablation (16 layers): 3:1 = 5.65 PPL, 1:1 5.66, 7:1 5.70, 15:1 5.82, all-attention 5.77 | verified primary |
| Liu, He & Qiu, "Mechanics of Long-Context Hybrid Models Part 1.1", [abs](https://arxiv.org/abs/2610.10114) / [HTML v1](https://arxiv.org/html/2610.10114v1) | 2026-10-07 (under review) | GLA and GDN hybrids at 376M/776M/1B; 50B tokens at 4k then 5B at 32k. **Removing position embedding from full-attention layers improves long-context performance and extrapolation.** 776M GLA-NoPE / GDN-NoPE with sliding-window linear attention (SWLA, window 4096) plus log-scaled NoPE logits: **100% NIAH-SK1 from 4k to 64k**; without SWLA, **0% at 32–64k**. GDN-NoPE ~90% SK2, ~53% SK3 at 64k | verified primary |
| Cohere "Rope to Nope and Back Again", [HTML](https://arxiv.org/html/2501.18795) | 2025-01-30 | NoPE layers do retrieval; RoPE layers carry recency bias. **QK-Norm hurt long context** (needle 7.93 vs 9.82 at 65k). RNoPE-SWA RULER retrieval 8k→256k: 96.1 → 74.8 vs baseline 96.6 → 57.1 | verified primary |
| Stuffed Mamba, [arXiv 2410.07145](https://arxiv.org/abs/2410.07145) | 2024-10-09 | RNNs trained on too-short contexts never learn to forget; **minimum training length scales linearly with state size** | verified primary |
| ProLong, [HTML](https://arxiv.org/html/2410.02660) | 2024-10-03 | Best mix **60% long / 40% short**; **100% long hurt** downstream despite better perplexity; **cross-document masking helped short and long**; short-instruction SFT enough, **even 1% synthetic long SFT hurt**; NIAH saturates (a 100-NIAH model scored 52.1 RAG) | verified primary |
| Fu et al., [arXiv 2402.10171](https://arxiv.org/abs/2402.10171) | 2024-02-15 | "500 million to 5 billion tokens" enough for retrieval anywhere in 128K (7B scale); balanced domain mix matters | verified primary |
| SmolLM3, [HF blog](https://huggingface.co/blog/smollm3) | 2025-07-08 | NoPE every 4th layer; 4k→32k (theta 1.5M) → 64k (theta 5M); intra-document masking; YaRN at inference for 128k | verified primary |
| Gated DeltaNet, [HTML](https://arxiv.org/html/2412.06464) | 2024-12 (ICLR 2025) | 1.3B: S-NIAH-2 at 4K: GDN 92.2 vs DeltaNet 18.6, Mamba2 56.2. GLA not in the table | verified primary |
| Llama 4, [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | 2025-04-05 | Interleaved NoPE layers plus inference-time attention temperature scaling | verified primary |
| Repeat After Me [2402.01032](https://arxiv.org/abs/2402.01032); Zoology [2312.04927](https://arxiv.org/abs/2312.04927) | 2024-02 / 2023-12 | Fixed-state models are bounded by state size on copy/recall; a minority of attention closes most of the gap; MQAR introduced | verified primary |

**Implications for Kestrel.**

- V3 has the reverse of the evidence-backed division of labour: compressed RoPE (PI ×4) and
  QK-RMSNorm sit in the only layers that can do exact lookup, while GLA is NoPE. **extrapolated**
- The 4k extension (1,000 steps, ~0.2B tokens) is below every cited long-context budget (Fu
  et al.'s 0.5B minimum; Liu et al.'s 5B at 32k). Its only check was loss by position, with eval
  windows that cross document boundaries. **verified primary** (repo)
- By Stuffed Mamba, GLA states trained at ≤4k may fail to forget at 32k. **Train at the target
  length.** **extrapolated**
- **Do not add attention layers.** Kestrel's 3:1 already matches Kimi Linear's best point.
  **extrapolated** from **verified primary**
- GLA → Gated DeltaNet would help in-state recall, but Canon Part 4.2 finds GLA plus a short conv
  (which Kestrel has) matches GDN at 8B/1T (§5). Mixer swap = V5 candidate unless V4's retrieval
  probes fail after the position fix. **extrapolated**
- Recipe (report): NoPE + log-length logit scale on all 5 GQA layers, drop PI, QK-norm on/off
  tested; A/B arm RoPE with base ~1e6 at 32k. ~0.8B tokens at 16k then ~1.0B at 32k, 60/40
  long/short, document masking, GLA state reset per document, 1–3% synthetic recall slice as an
  ablation. Beyond 32k only via SWLA + log scaling at inference; **advertise 128k only if
  multi-key NIAH holds there.** The exact log-scale form is a design choice, not from a source.
  **extrapolated**
- Main inference risk: CPU prefill at 128k is quadratic in 7 attention executions and has not been
  measured. **extrapolated**

---

## 4. Early-fusion vision

| work | date | key numbers | tag |
|---|---|---|---|
| Shukor et al., "Scaling Laws for Native Multimodal Models", [arXiv](https://arxiv.org/abs/2504.07951) / [HTML](https://arxiv.org/html/2504.07951) | 2025-04 (ICCV 2025) | 457 models, ~275M–3.7B. **Early fusion matches or beats late fusion at small scale when both are trained from scratch.** Images via a single linear layer; bidirectional attention within an image helped. Learned routing beat hard modality routing | verified primary |
| Chen et al., "How Far Are We from Removing the Visual Encoder?", [arXiv 2609.35457](https://arxiv.org/abs/2609.35457) | 2026-09-28 | Against a **pretrained** encoder, encoder-free models "underperform at small scales yet are predicted to catch up at around **1e22 FLOPs**" | verified primary |
| Ge, Li & Qiu, "What Does the Visual Encoder Buy?", [arXiv 2611.26917](https://arxiv.org/abs/2611.26917) | 2026-11-20 | Encoder-free decoders 158M–1.04B: global image info within ~1B tokens; **layout info 0.04–0.07 nats and does not grow with model size** (5 of 6 image types). Production encoder-free models 0.53–0.76 nats; encoder-based 0.65–0.82. Defines Visual Information Gain (VIG) | verified primary |
| "Encoder-Free MLLMs Learn Implicit Encoders", [arXiv 2610.24239](https://arxiv.org/abs/2610.24239) | 2026-10-16 | Early layers act as implicit encoders | verified primary |
| Gemma 4 report, [HTML](https://arxiv.org/html/2607.02770v1) | 2026-07-02 | 12B encoder-free: one 35M-param matmul over 48×48 patches replaces a 550M encoder; 2-D coordinate embeddings. InfographicVQA 88.4, **58.7 at 280 vision tokens** | verified primary |
| NEO, [HTML](https://arxiv.org/html/2510.14979) | 2025-10 (ICLR 2026) | Two-conv stem (stride 16, then 2) → **one token per 32×32 px**; bidirectional within image; pre-buffer layers. NEO-2.2B DocVQA 89.9, TextVQA 74.0 | verified primary |
| SmolVLM, [HTML](https://arxiv.org/html/2504.05299v1) | 2025-04-07 | 256M = SigLIP-B/16 (~93M) + SmolLM2-135M: TextVQA 50.2, DocVQA 58.3, ChartQA 55.6, MMMU 29.0, AI2D 46.4. Lessons: aggressive token compression, completion-only SFT loss, too much CoT hurts | verified primary |
| LFM2-VL-450M, [Liquid AI](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models) | 2025-08-12 | SigLIP2 NaFlex Base (86M); text share annealed 95% → 30%; ~100B multimodal tokens | verified primary |
| FineVision, [arXiv 2510.17269](https://arxiv.org/abs/2510.17269v1) | 2025-10-20 | 24M+ samples, 9.5B answer tokens, decontaminated against 66 benchmarks | verified primary |
| EVE [2406.11832](https://arxiv.org/abs/2406.11832); EVEv2 [2502.06788](https://arxiv.org/abs/2502.06788); MoT [2411.04996](https://arxiv.org/abs/2411.04996) | 2024–2025 | EVE supervises the patch layer with a pretrained ViT's features during training only; EVEv2/MoT use modality-specific weights | secondary (not re-fetched) |
| LFM3, [Liquid AI](https://www.liquid.ai/blog/lfm3) | 2026-10-27 | Uses a 164M in-house vision encoder, not encoder-free | verified primary |

**Implications for Kestrel.**

- **Only encoder-free early fusion meets both user constraints** (one densely shared model, same
  size). Every strong sub-500M VLM uses an 86–93M SigLIP-family encoder, 55–60% of Kestrel's size.
  **verified primary** (anchors) / **extrapolated** (fit)
- **Cost:** NEO-style stem 0.49M + 1.64M, 2-D row/column embeddings ~0.08M, `<img>`, `</img>`,
  `<row_end>` tokens negligible: **~2.2M (+1.4%)**. A 384² image is 144 tokens, a 512² tile 256.
  New vocab must stay ≤ 65,536 (uint16 shards). **extrapolated** (arithmetic)
- **Compute gap:** Kestrel's whole V4 budget is ~1e19 FLOPs, about four orders of magnitude below
  the ~1e22 crossover. The deficit is layout/OCR. **The honest target is captioning, simple VQA and
  screenshot gist, not documents.** SmolVLM-256M's scores are an upper bound V4 should not expect.
  **extrapolated**
- **Design:** bidirectional attention within an image only in the 5 attention blocks (prefix-style
  span mask); GLA causal in raster order with row-end tokens; vision learned in the non-looped
  entry stack; start fully shared (vision FFN copies would cost ~3.44M per layer). With NoPE in
  attention (§3), 2-D position comes from stem-added embeddings, not 2-D RoPE. **extrapolated**
- **Main mitigation:** distil the stem and early layers toward frozen SigLIP2-B patch features
  during training only (EVE-style), teacher features precomputed once to Drive; zero inference
  parameters. Not validated at ~150M by any source. **extrapolated**
- **Expected ranges** from `early_fusion_vision.md` are opinion, not predictions: POPE 70–82, VQAv2
  45–60, GQA 35–45, TextVQA 10–30, DocVQA 5–25, ChartQA 10–30, AI2D 30–40, MMMU ~25–28 (chance).
  **extrapolated**
- **Fallback:** heavier distillation, then a tiny 5–15M conv encoder (no published VLM result at
  this scale; speculative), then frozen SigLIP2-B + projector (+55% params, ViT pass per image on
  CPU; breaks both constraints). **extrapolated**

---

## 5. Data, tokens, code and tool use

### 5.1 Token budget and knowledge

| finding | source (date) | tag |
|---|---|---|
| SmolLM2-135M trained on 2T tokens, 360M on 4T; WSD with 20% decay | [SmolLM2, arXiv 2502.02737](https://arxiv.org/html/2502.02737v1) (2025-02) | verified primary |
| Gemma 3 270M: 6T tokens; ~170M of 270M params are embeddings | [Google Developers Blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/) (2025-08) | verified primary |
| Up to ~4 epochs of repetition ≈ unique data | [Muennighoff et al., arXiv 2305.16264](https://arxiv.org/abs/2305.16264) | verified primary |
| ~2 bits of knowledge per parameter (at ~1,000 exposures) | [Allen-Zhu & Li, arXiv 2404.05405](https://arxiv.org/abs/2404.05405) | secondary (not re-fetched) |
| Pythia models with hidden size < ~1,000 degraded late in heavy overtraining (softmax bottleneck) | [Godey et al., arXiv 2404.07647](https://arxiv.org/abs/2404.07647) | secondary (not re-fetched) |
| Chinchilla-shaped fits: each token doubling buys ~75–80% of the previous doubling's loss drop (~0.15 nats 4.76B→10B, ~0.10–0.12 nats 10B→20B, dense-transformer constants) | [Hoffmann et al. 2203.15556](https://arxiv.org/abs/2203.15556); [Besiroglu et al. 2404.10102](https://arxiv.org/abs/2404.10102) | extrapolated |

**Implication.** Kestrel at ~30 tokens/param is nowhere near saturation, but step 4's −2.3% val loss
did not move chat facts. Knowledge is capped near ~2 bits/param, so **the realistic factual-QA fix
is tool-backed retrieval plus calibrated refusal, not memorization.** Kestrel's d_model is 640:
watch for a late plateau. **extrapolated**

### 5.2 What to train on

| source | evidence | tag |
|---|---|---|
| FineWeb-Edu (score ≥3) 60/40 with DCLM | SmolLM2: FineWeb-Edu wins knowledge, DCLM wins commonsense ([SmolLM2](https://arxiv.org/html/2502.02737v1)) | verified primary |
| Nemotron-CC HQ synthetic | +5.6 MMLU over DCLM at 8B, 1T tokens ([arXiv 2412.02595](https://arxiv.org/abs/2412.02595)). v2 is gated on HF ([dataset](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2)) | verified primary |
| Ultra-FineWeb-L3 | 400B+ English QA and rewrites, card dated 2026-05-28 ([HF](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3)); license not checked | verified primary |
| Stack-Edu | Python MultiPL-E 20.7 → 25.6 in SmolLM2's anneal. Files must be fetched separately from Software Heritage; fallback OpenCoder corpora | verified primary (gain); secondary (download note) |
| FineMath-4+ | ~2× GSM8K vs InfiMM-WebMath | verified primary |
| Wikipedia | highest fact density | extrapolated |
| BeyondWeb | +3.1 / +2.0 / +2.6 pp over Nemotron-Synth at 1B/3B/8B (authors' claims); dataset proprietary ([arXiv 2508.10975](https://arxiv.org/abs/2508.10975)) | verified primary (claims) |

Do **not** generate synthetic data on Colab: released sets already embody 7–70B-teacher
distillation at zero generation cost. **extrapolated**

### 5.3 Distillation, optimizer, schedule, post-training

- **Online logit KD** would cut tokens per unit ~3–4× (a 1.7B teacher forward ≈ 3.4 GFLOP/token vs
  ~0.94 GFLOP/token for a 157M training step) and has no same-vocabulary teacher. **extrapolated**
- **MiniPLM** reweights the corpus by teacher-vs-reference probability, works across tokenizers
  ([arXiv 2410.17215](https://arxiv.org/abs/2410.17215)). The only distillation worth piloting.
  **verified primary**
- **Distillation scaling laws** ([arXiv 2502.08606](https://arxiv.org/abs/2502.08606)): distillation
  wins only when a teacher already exists and only up to a compute level. **verified primary**
- **Optimizer:** keep Muon + AdamW (§0). Wen et al. ([arXiv 2509.02046](https://arxiv.org/abs/2509.02046))
  find matrix optimizers ~1.3–1.4× over well-tuned AdamW at 0.1B, less when heavily overtrained.
  **verified primary**
- **Schedule:** keep WSD; warm-start from V3 with LR re-warm and ~5% replay
  ([Ibrahim et al., arXiv 2403.08763](https://arxiv.org/abs/2403.08763), **secondary**, not
  re-fetched); keep a pre-decay checkpoint. Whether a V3 pre-decay checkpoint exists was not
  checked.
- **Post-training:** drop UltraFeedback DPO (Kestrel's own result; DPO length bias,
  [Park et al. 2403.19159](https://arxiv.org/abs/2403.19159), **secondary**). Build calibrated
  refusals from the model's own closed-book errors ([R-Tuning, 2311.09677](https://arxiv.org/abs/2311.09677));
  remove SFT facts the base model cannot answer ([Gekhman et al., 2405.05904](https://arxiv.org/abs/2405.05904));
  both **secondary** (not re-fetched). If a preference stage stays, use length-controlled
  SimPO ([2405.14734](https://arxiv.org/abs/2405.14734)) or APO ([2408.06266](https://arxiv.org/abs/2408.06266)).
  RLVR only on tool-call validity. No RLVR result under ~300M was found.

### 5.4 Code and tool use

| finding | source (date) | tag |
|---|---|---|
| xLAM-2-1b-fc-r: 30.4% overall, **36.0% multi-turn** (BFCL-V4); Hammer2.1-1.5B: **15.6% multi-turn** (BFCL-v3). Aggregator, versions mixed | [benchmarklist xLAM](https://benchmarklist.com/models/xlam-2-1b-fc-r/); [benchmarklist Hammer](https://benchmarklist.com/models/hammer2.1-1.5b/) | secondary |
| SmolLM2 removed function calling from its 135M/360M SFT set | [SmolLM2](https://arxiv.org/html/2502.02737v1) | verified primary |
| When2Call: benchmark and training set for when not to call a tool | [arXiv 2504.18851](https://arxiv.org/abs/2504.18851) | secondary (not re-fetched) |
| No public BFCL score for any model under ~500M found | `data_and_training.md` | — |

**Implication.** Realistic targets at 157M: single and parallel calls in one fixed
`<tool_call>{json}</tool_call>` format, abstaining when no tool fits, calling a code-execution tool
instead of inventing output. All tool corpora together (xLAM-60k, ToolACE, When2Call, Hermes,
Glaive) are well under 0.2B tokens; the work is converting them to one format with tool-result
turns masked from the loss and real execution outputs. Constrained JSON decoding in the C# engine
removes most syntax failures. Kestrel has **no tool-use capability eval** today (only the `tool`
val loss of 0.798). **extrapolated**

---

## 6. Architecture components

| component | evidence | params at d=640 | tag |
|---|---|---|---|
| Head-wise post-SDPA sigmoid output gate (bias init high) | Qiu et al., [arXiv 2505.06708](https://arxiv.org/abs/2505.06708) (2025-05-10): best of 30+ variants at 1.7B dense / 15B MoE, 3.5T tokens; stability, fewer sinks, better extrapolation; <2% latency | +32K head-wise (+2.05M elementwise) | verified primary (evidence); extrapolated (Kestrel cost) |
| Value residual (zero-init λ) | ResFormer, [arXiv 2410.17897](https://arxiv.org/abs/2410.17897) (2024-10-23): equal loss with 16.11% fewer params and 20.3% less data. Untested with GLA or loops | ~0 | verified primary |
| Canon-style short convs on attention and MLP inputs (identity init) | Canon Part 4.2, [arXiv 2611.24963](https://arxiv.org/abs/2611.24963) (2026-11-12): ~30% token savings at 8B; **GLA + Canon matches GDN at 8B/1T**; differences "can all but disappear" at 1.3B/100B tokens. Part 4.1 [arXiv 2512.17351](https://arxiv.org/abs/2512.17351v1) | ~64K | verified primary |
| Engram-style hashed n-gram table | [arXiv 2601.07372](https://arxiv.org/abs/2601.07372) (2026-01-12): Engram-27B beat iso-param, iso-FLOP MoE (MMLU +3.4, NIAH 84.2 → 97.0). No evidence below 200M; changes Roost | varies | verified primary; V5 |
| Channel-wise decay / delta rule; AttnRes, LAuReL, mHC; sandwich norm | AttnRes [2603.15031](https://arxiv.org/abs/2603.15031) (~4% train / 2% inference); mHC [2512.24880](https://arxiv.org/abs/2512.24880) (6.7% overhead at n=4); LAuReL [2411.07501](https://arxiv.org/abs/2411.07501). Gains at ≥1B; loop interaction untested | varies | verified primary; V5 |
| MoE | trades total for active params; no gallery model under 4B total uses MoE | — | skip |
| Ternary QAT | Spectra [2407.12327](https://arxiv.org/abs/2407.12327): TriLMs only win per bit above ~1B | — | skip |
| Larger vocabulary | 49,152 is already 20% of params; 100k–262k would cost 30–140M more | — | skip |
| Differential attention | [2410.05258](https://arxiv.org/abs/2410.05258); 1 of 142 gallery cards | — | skip |
| MTP | lost on Kestrel (§1); [Gloeckle et al. 2404.19737](https://arxiv.org/abs/2404.19737) says it is "increasingly useful for larger model sizes" | — | skip |

**Governing warning.** Canon 4.2 found architecture differences only became measurable at 1–2T
tokens. At 157M and Kestrel's budget, **judge ablations on synthetic probes** (multi-hop, MQAR,
loop gain) and seed-controlled val loss, not on benchmark noise. The project's MTP pilot did this
(69M tokens per arm; the gap showed within 80 steps). **extrapolated** from **verified primary**

---

## 7. Raschka LLM Architecture Gallery (summary)

Live at **[sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/)**
(the URL in the brief returns 404). Machine-readable index:
[llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt), "Last updated: 2026-12-07".
Announced 2026-03-14 with 93 cards ([blog](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)).
Tag: **verified primary** for the gallery's contents; **secondary** for the vendor claims it
summarizes (many models post-date June 2026 and were not checked against model cards).

- **Scope (2026-12-07):** 142 model fact sheets, from GPT-2 XL (2019-11-05) to Qwen4 35B-A3B and
  MiniMax M4 (2026-12-03), plus 28 concept explainers, a memory calculator and an attention
  distribution page.
- **Attention distribution** ([page](https://sebastianraschka.com/llm-architecture-gallery/attention-mechanism-distribution/);
  categories overlap): GQA-family 100 (70.4%), sliding-window/global 47 (33.1%), MLA-family 36
  (25.4%), DeltaNet/Lightning/Kimi Delta hybrids 24 (16.9%), DeepSeek Sparse Attention 14 (9.9%),
  Mamba/mLSTM 9 (6.3%).
- **Keyword counts** over the one-line summaries (lower bounds): QK-Norm 45, "sliding" 44, gated
  attention 35, NoPE 20, MTP 14, Gated DeltaNet 13, KDA 9, looped 3. Among the 58 cards dated
  2026-07 to 2026-12: gated attention 29, QK-Norm 18, NoPE 12.
- **Trends:** MoE at large scale; 3:1 linear-recurrent:attention hybrids; output-gated attention;
  sliding/global at 3:1–6:1 with RoPE local and NoPE global; QK-Norm; and in 2026 KV sharing,
  sparse attention indexers, widened residual streams (mHC, Gated Residuals, AttnRes),
  embedding-side lookup capacity (PLE, Engram/n-gram), and looped depth at small scale (Nanbeige
  4.2, Ouro, Dory1.0).
- **Small models (≤4B)** avoid MoE and converge on conv-or-linear hybrids with few attention layers
  (LFM2/2.5/3, Granite-4.0-H, Olmicro, Nemotron 3 Nano 4B) or dense GQA, sometimes looped.
- **Kestrel V3 already matches** the 3:1 hybrid, short conv, QK-norm, NoPE recurrent layers, tied
  embeddings, deep-and-thin layout and middle looping. Its KV cache (~3.5 KiB/token at R=2) is far
  below every dense card (Gemma 3 270M 18 KiB; LFM2.5 350M 12 KiB).
- **Gaps vs the late-2026 recipe:** no attention output gate; RoPE (not NoPE) on global layers; no
  loop re-injection; no delta rule (no 2026 gallery model uses plain GLA); single residual stream.

---

## 8. Open-weight releases of 2026

Tag: mostly **secondary** (gallery, trackers, news); vendor blogs marked **verified primary**.

| release | date | relevance to Kestrel | source | tag |
|---|---|---|---|---|
| GLM-5.4 (Z.ai), ~750B | 2026-11-23 | Looped retrofit; weights **not** open | §2.1 | verified primary |
| Inkling 2 Mini (Thinking Machines), 26.4B / 3.4B active | 2026-11-20 | Middle loop × 3, gate starts closed | [blog](https://thinkingmachines.ai/news/inkling-2-mini/) | verified primary |
| Dory1.0 4B (NVIDIA) | 2026-10-16 | Looped with re-injection | [gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt) | secondary |
| Nanbeige 4.2 3B | 2026-07-21 | Looped × 2 from scratch; shared KV hurt | [Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) | secondary |
| Olmicro 275M–2.7B (Ai2), Apache 2.0 | 2026-11-30 | 24 GDN + 6 GQA, **no positional encoding anywhere**, sandwich norm; 5.27T tokens; 56.5 avg vs SmolLM3-3B 56.7 with under half the tokens | [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b.md); [AI Weekly](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b) | secondary |
| LFM3 1.7B (Liquid AI) | 2026-10-27 | 13 short-conv + 5 SWA + 6 global, head-wise gated attention, sandwich norm; 22T tokens; 164M vision encoder; on-policy distillation from 6 teachers | [blog](https://www.liquid.ai/blog/lfm3) | verified primary |
| Qwen4 35B-A3B | 2026-12-03 / 04 | 3:1 GDN:QSA; 20B hashed n-gram table at layer 2, 16 rows/token, host memory | [vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) | secondary |
| Gemma 4 (E2B, E4B, 26B-A4B, 31B; 12B on 2026-06-03) | 2026-04-02 | 12B encoder-free; E2B per-layer embeddings | §4; [PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings.md) | verified primary (12B report) |
| DeepSeek V4 / V4.1-Flash | 2026-04-24 / 09-10 | mHC, Engram (196B in V4.1-Flash) | gallery; news | secondary |
| Kimi K3 / K3.1 Pro | 2026-07-27 / 11 | 3:1 KDA + gated MLA, NoPE | gallery | secondary |

**Synthesis (report):** 2026 labs converged on what Kestrel already has (GLA-type hybrid, looped
middle, lookup memory). GLM-5.4, Inkling 2 Mini, Olmicro and Qwen4 validate the shape, not the
gaps. No small (<1B) open model with documented encoder-free early fusion was found, and no 2026
evidence exists at 100–200M for looping, n-gram tables or early fusion. **extrapolated**

---

## 9. Compute reality for V4

- At 200 units/month: A100 ≈ 1.74–1.92B tokens/month (104–115 units/1B); G4 ≈ 1.57–1.68B
  (119–127 units/1B), ≈1.48B at the plan's ~135 units/1B including evals and Drive saves.
  **The G4 buys wall-clock speed, not tokens.** **extrapolated** (arithmetic from measured figures)
- The G4's 96 GB (vs 40 GB) may allow lighter checkpointing and comfortable 32k training. Not
  measured. **extrapolated**
- Throughput is the hidden multiplier: training runs eager, `torch.compile` graph-breaks on the
  GLA chunk loop, and flash-linear-attention kernels were never tried because of the README's "no
  custom kernels" rule. Revisiting that rule is the only route to more tokens per unit.
  **verified primary** (repo) / **extrapolated** (lever)

---

## 10. Summary: what V4 should take from this

| area | take | skip / defer |
|---|---|---|
| looping | Damp Gate (β≈1 init), re-injection (zero-init), loop-index embedding, R ∈ {1..4}, full backprop, per-pass KV | per-token exit, Coconut, MixerLoop (speed only), first-pass-only KV |
| long context | NoPE + log scale in the 5 GQA layers, train at 16k → 32k, 60/40 long/short, doc masking, GLA resets, synthetic recall slice (ablation) | more attention layers, GDN swap (V5 unless probes fail), 1% long SFT |
| vision | encoder-free 2-conv stem, 2-D embeddings, image-span bidirectional mask, SigLIP2 feature distillation (training only), captioning/VQA target | OCR/document claims, VQ tokens, vision FFN copies at first |
| data | FineWeb-Edu/DCLM, Nemotron-CC HQ, Ultra-FineWeb-L3, Cosmopedia, Stack-Edu, FineMath, Wikipedia, ~5% replay | own synthetic generation, online logit KD |
| post-training | R-Tuning refusals, unknown-fact filtering, one tool format, real tool outputs, BFCL + When2Call eval | UltraFeedback DPO, long CoT |
| components | head-wise output gate, value residual, Canon convs | MoE, ternary, larger vocab, Differential attn, MTP |

Full notes: [research_notes/Kestrel V4 research roadmap/](../research_notes/Kestrel%20V4%20research%20roadmap/).
Synthesized report: [reports/Kestrel V4 research roadmap.md](../reports/Kestrel%20V4%20research%20roadmap.md).
Both were untracked in git on 2026-12-07.
