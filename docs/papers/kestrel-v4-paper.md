# Kestrel-Nano V4: A Design Proposal for Gated Looping and Longer Context Within a ~157M-Parameter Budget

**MalxTech** · Project Kestrel · 2026-12-07 · design/proposal paper

> **Status note.** Kestrel-Nano V4 has **not been trained**. **No V4 results exist.** Every number
> in this paper about V4 (parameter counts excepted, which are arithmetic) is a **projection, a
> design choice or a hypothesis**, and is labelled as such. Measured numbers come only from the
> released Kestrel-Nano V1, V2 and V3 and from the cited literature. Per the project's rules,
> nothing described here will be trained or run until the project owner says go, and all compute
> will run on Google Colab, none on the local PC. Companion documents: the research survey
> [docs/13](../13-v4-research.md) and the plan [docs/14](../14-v4-plan.md).
> **Decision 2026-12-07:** vision is dropped from V4 except a ~3-unit feasibility smoke test inside
> Phase 1; V4 ships text-only (~157.3M parameters) and vision moves to V4.x. The earlier plan (a
> "vision joint" phase and a shipped vision stem) is superseded and is not described further here.

---

## Abstract

Kestrel-Nano is a 157.2M-parameter decoder built from scratch: a 3:1 hybrid of 15 gated-linear-
attention (GLA) blocks and 5 grouped-query attention (GQA) blocks, arranged as 5 entry + 10 looped
core + 5 exit blocks, with two product-key memory (PKM) sites and a native C# CPU inference engine.
Three releases (V1–V3, October–November 2026) brought it to 4.76B pretraining tokens (~30 tokens
per parameter), validation loss 1.5976 (val_mean), 48.3% loosely scored chat fact accuracy, and a
4,096-token context. They also produced clear negatives: multi-token prediction lost on 10 of 10
domains, UltraFeedback DPO cut fact accuracy from 48.3% to 38.3%, and running the looped core three
times never beat running it twice. This paper proposes V4, which adds ~0.1M parameters (105,714,
+0.07%, ~157.3M total) and targets three capabilities: (1) a looped core that works as a
quality dial, via a GLM-5.4-style gated residual write, input re-injection, loop-index embeddings and
R ∈ {1,…,4}; (2) longer context (target 16k reliable, trained to 32k), via NoPE with log-length logit scaling in the attention layers and
training at 16k then 32k; and (3) tool calls in one fixed format. V4 ships text-only. Image input
(an encoder-free two-conv patch stem with training-only SigLIP2 feature distillation, one shared
model) is reduced to a ~3-unit feasibility smoke test inside the pilot and deferred to V4.x, by the
project owner's decision of 2026-12-07. All of V4 is trained within a fixed budget of
249 Colab compute units on a G4 runtime (~25 GPU-hours). This buys ~1.47B new tokens (~1.8e18 FLOPs)
in five gated phases, for ~6.1B cumulative tokens. That is about one-sixth of the ~8.2–8.7B-token
(~1,400-unit) plan the research supports, which is deferred to V4.x. V4 has not been trained. We
state expected outcomes as falsifiable hypotheses with pre-registered go/no-go gates.

---

## 1 Introduction

Small language models gain mostly through data, training length and a few architectural choices
that survive matched-compute tests. Kestrel's thesis is that a sub-200M model can be useful locally,
on CPU, if it is deep and thin, mixes cheap recurrent layers with a few attention layers, re-uses
depth through a looped core, and keeps a sparse memory that can learn after release (Roost). V1–V3
established the mechanism and released a working model. They also showed where the ceiling is:
at 157M parameters, knowledge stays thin and val-loss gains did not move chat facts.

The project owner set goals for V4 under hard constraints: keep ~157M parameters; keep one
densely shared model for text and images (early fusion, no separate vision tower; this now
governs the V4.x vision work); keep CPU inference in the C# engine; train only on Colab, within the
249 compute units available at the start (December 2026), on a G4 runtime. A size increase of up to
~1.5% was accepted; text-only V4 uses +0.07% (~157.3M). The goals are better reasoning per token
through looping, much longer context, and more and better training tokens for code and tool use.
Image understanding was a goal until 2026-12-07, when the owner dropped it from V4 except a ~3-unit
feasibility smoke test: 0.13B multimodal tokens, all the 249-unit cap allowed, would be ~1/8 of the
~1B at which encoder-free models learned general image content [20]. Vision moves to V4.x.

This paper makes four contributions, all of them design work:

1. An audit of V1–V3 that separates measured results from plans and corrects four premises in the
   research brief (§2.5).
2. A V4 architecture that adds 105,714 shipped parameters (+0.07%) and starts at (or within a sigmoid
   gate's σ(+5) ≈ 0.993 of) V3's function for every text-path change except the position-scheme
   switch (§4), plus the encoder-free vision design for V4.x (§4.5).
3. A phased training plan with explicit token budgets, compute estimates and go/no-go gates,
   including a vision feasibility smoke test that informs V4.x before it spends on vision (§5).
4. An evaluation protocol that fills Kestrel's missing measurements: in-context retrieval at any
   length and tool use, plus the vision smoke-test metrics (§6), with expected outcomes stated as
   hypotheses (§7).

---

## 2 Background: Kestrel-Nano V1–V3

All numbers in this section are measured and come from the project repository
[P1–P7], as collected in the internal-history notes [P11].

### 2.1 Architecture (unchanged from V1 to V3)

| item | value |
|---|---|
| parameters | 157.2M ("125.8M non-emb + 21.2M PKM"; the non-embedding figure includes PKM) |
| blocks | 20, pre-norm RMSNorm: 5 entry + 10 core + 5 exit; block i is attention iff (i+1) mod 4 = 0, i.e. blocks 3, 7, 11, 15, 19 |
| GLA mixer (15 blocks, NoPE) | causal depthwise conv (k=4, identity init) + SiLU; fused QKV; L2-normalized q, k with learned per-head q scale; per-head scalar decay log g = −softplus(w_g x), bias spread over (−6, −2); chunked log-space scan; per-head RMSNorm and SiLU output gate. State per block: (H, D, D) matrix + conv cache |
| GQA mixer (5 blocks) | 10 query heads, 2 KV heads, head_dim 64; parameter-free QK-RMSNorm; RoPE with positions divided by rope_scale = 4 (position interpolation) |
| MLP | SwiGLU, d_ff 1792 |
| PKM | sites at blocks 7 (attention) and 14 (GLA), both inside the core; 128² = 16,384 slots each; top-k 8; tanh gate initialized at 0.05 |
| loop | core re-run R times with shared weights; each pass keeps its own recurrent-state keys; training samples R ∈ {1, 2, 3} with p = (0.25, 0.50, 0.25) on every forward call; inference default R = 2 |
| embeddings | tied, 49,152-entry byte-level BPE, digits split, uint16-safe |
| width | d_model 640 |
| loss | chunked cross-entropy, z-loss 1e-4, optional assistant-only mask |
| optimizer | Muon (2-D non-embedding matrices) + AdamW (embedding, 1-D, depthwise conv, PKM values); WSD schedule |

Parameter split (hand-computed from the code; sums to ~157.4M): SwiGLU MLPs 68.8M (43.7%), tied
embedding 31.46M (20.0%), GLA mixers 30.9M (19.6%), PKM ~21.2M (13.5%), GQA mixers 4.9M (3.1%).

### 2.2 Training history

| version | date | what was trained | hardware | cumulative tokens |
|---|---|---|---|---|
| v0.1 | 2026-07-23 | 10,000 steps pretraining; final val_loss 2.310 | rented RTX 3090 (~$21) | 1.311B |
| v0.2 | ~2026-09-17 | Phase C corpus (4.860B tokens, 30 domain shards), curriculum, 196,608 tok/step, to step 18,590 | local RTX 3060 | 3.00B |
| V1 | 2026-10-06 | PI ×4 to 4,096 context, 1,000 steps (~0.2B tokens); SFT 165 steps at seq 4096, assistant-only loss, SFT val 0.97 | Colab A100 | 3.23B (with SFT) |
| V2 | 2026-10-07 | Roost consolidation fixed; 7 self-facts written into 1,280 PKM slots; all other tensors bit-identical to V1 | Colab A100 | — |
| V3 | 2026-11-04 | step 1 SFT mix; step 2 DPO (rejected); step 3 MTP (rejected); step 4 continued pretraining 1.371B new quality tokens (7,600 steps, 1.49B tokens); step 5 SFT with 6% refusal slice + Roost re-teach | Colab A100 (G4 when no A100 was free) | 4.759B |

### 2.3 Measured results

**Generalization suite** (`scripts/eval_generalization.py`):

| checkpoint | val_mean | two-hop | arithmetic | verbatim copy* | distinct-4gram |
|---|---|---|---|---|---|
| v0.1 (seq 1024) | 2.523 | 27.5% | 0.0% | 0.00% | 81.1% |
| v0.2 (seq 1024) | 1.7704 | 15% | 0% | 3.749% | 88.04% |
| V1 | — | 45% | — | 0% | — |
| V3 step 3 control | 1.6345 | 30% | 0% | — | 85.1% |
| V3 step 4 | **1.5976** | 40% ("may be noise") | 0% | 0.00% | 92.6% |

\*Verbatim copy is the share of generated 20-grams found in the training corpus: a memorization
metric, lower is better.

**Context extension (V1):** loss at positions 3k–4k 1.868 → 1.580; val at 1k 1.770 → 1.771.

**Loop probe (v0.2, step 18,500):** R1 1.8726, R2 1.8527, R3 1.8531. At v0.1, R2 < R1 in 16/16
probes (~0.02 loss, ~0.8% relative), and R3 never beat R2.

**Chat evaluation** (fixed counters; temp 0.5, top-p 0.9, top-k 30; V1 → V3 step 1 → V3):

| counter | V1 | step 1 | V3 |
|---|---|---|---|
| greeting refusals | 28.6% | 7.1% | 4.8% |
| facts correct (loose) | 25.0% | 48.3% | 48.3% |
| echoes | 1.7% | 8.3% | 6.7% |
| XSTest safe prompts refused | 12.0% | 10.0% | 12.0% |
| harmful prompts refused | 21.3% | 18.0% | 44.3% |
| fake output comments | 8.3% | 0% | 0% |

**Roost.** V2 self-facts: one fact per row, 1,200 steps, 100% recall, answer NLL 3.26 → 0.001,
+0.04% regression, PASS. 50-fact nonsense benchmark best: 40% recall, +1.85% regression (gate 60%),
not passed. V3 re-teach: recall 28.6% → 100%, chat Q&A 28.6% → 71.4%, regression +0.08%.

**Engine.** V3 parity vs PyTorch: f32 max |Δlogit| ≤ 0.0001, f16 ≤ 0.017, argmax 100% at R = 1–3;
q8_0 0.08–0.22 with argmax 89–100%. About 23 tok/s decode on 12 CPU threads.

**Compute.** A100-SXM4-40GB at seq 4096, batch 16 × accum 3: 17,885 tok/s (bench), 16.8 GB peak;
~6.73 units/hour; 104–115 units per 1B tokens. G4 (RTX PRO 6000 Blackwell, 96 GB): 22–23.5k tok/s
at ~10.05 units/hour. On the A100, checkpointing lighter than every block ran out of memory.

### 2.4 Failures and what they taught

- **MTP lost** (V3 step 3): val_mean 1.6677 vs 1.6345 (+2.0%), worse on 10 of 10 domains, 6.1%
  slower; the gap opened within 80 steps and held.
- **DPO hurt** (V3 step 2, 28,924 pairs, 22,000 from UltraFeedback): DPO loss 0.693 → 0.369, SFT val
  +4.03%, facts 48.3% → 38.3%, harmful refused 18.0% → 3.3%, mean words per fact answer 18 → 68. The
  recorded likely cause (not proven) is that preferred answers were systematically longer.
- **SuperBPE missed its gate:** ~16% token reduction vs an 18% gate; not adopted.
- **Looping is "a working mechanism, not yet a quality dial."** The proposed fix (flatter R
  distribution or an exit gate) was never implemented.
- **Arithmetic stayed at 0%,** and step 4's −2.3% val_mean did not move chat fact accuracy.
- **What worked:** better data (Phase C: val_mean 2.523 → 1.770), PI context extension, assistant-
  only SFT loss, an audited SFT mix, low-LR continued pretraining on unseen quality tokens, and
  Roost's one-fact-per-row consolidation.

### 2.5 Corrected premises

The V4 research brief and some notes contained four wrong premises [P8]: (1) looping is not fixed
at R = 2 (R is sampled from {1, 2, 3} per forward call); (2) the optimizer is already Muon + AdamW;
(3) the shipped tokenizer is standard byte-level BPE, not SuperBPE; (4) "copy 0%" measures
memorization (lower is better), not in-context copying; Kestrel has no in-context retrieval eval at
any length. A fifth correction concerns GLM-5.4: its primary iso-parameter table shows +3.4 points
on MMLU-Pro and +8.7 on GPQA-Diamond [1], not the "+15% / +12%" reported in secondary coverage [3].

---

## 3 Related work

### 3.1 Looped and recurrent-depth transformers

Weight-shared depth goes back to the Universal Transformer [14]. Recent work made it practical at
1–4B. Huginn-3.5B [4] (prelude 2 / core 4 / coda 2, input injection at every iteration) reported two
failed runs: one collapsed, and one learned to ignore the recurrent state so that perplexity was
identical at r = 1 and r = 32; sandwich norm and a lower LR fixed them. Ouro [5] trained 1.4B and
2.6B models for 4 recurrent steps on 7.7T tokens; looped and non-looped models both store ~2 bits of
knowledge per parameter, and looping improves knowledge manipulation, not storage. Ouro peaks at its
trained depth and degrades beyond it; STARS [7] documents collapse past the trained depth and
stabilizes it with Jacobian regularization and random loop sampling. The Iso-Depth scaling law [6]
fits each recurrence as worth r^φ unique blocks with φ = 0.46 (0.38 with truncated backprop, 0.65 with
hyperconnections); at matched training compute, unique layers win. ELR [8] adds a gated state
update, loop counts mixed within each optimizer update and zero-initialized loop-index conditioning,
and reports −0.52 at 1 loop and +7.25 at 4 loops (4B dense, ten-task average). MoR [10], PLT [11],
MixerLoop [9] and retrofitted recurrence [12] address per-token depth, KV reuse, mixer-only looping
and conversion of pretrained models. Saunshi et al. [13] report worse perplexity but equal or better
reasoning for looped models at matched FLOPs.

Production adoption arrived in 2026. Inkling 2 Mini [15] loops its middle 12 of 24 layers three
times with a cross-pass gate that starts fully closed; middle looping beat end looping on 27 of 28
evals. Nanbeige 4.2 3B found two passes the best cost/benefit and that sharing KV across passes hurt
quality [17]. Dory1.0 4B re-injects the input-stack output before each pass [16]. GLM-5.4 [1, 2],
announced 2026-11-23, retrofits a 28-layer loop (two passes) into the pretrained 78-layer GLM-5 base
by continued training. Each pass writes back through a per-token, per-iteration "Damp Gate"
x_k = x_{k−1} + β_k ⊙ (h_k − x_{k−1}), β_k = sigmoid(Linear(RMSNorm(x))), added because direct
write-back made activation norms blow up. Its 30B iso-parameter ablation (~10% more training compute)
gained +11.3 points on AIME25, +8.7 on GPQA-Diamond, +7.3 on AA-LCR, +3.4 on MMLU-Pro and +3.3 on
IFBench, with 2–15% shorter answers. Z.ai notes that looped models trained from scratch "still lag
behind unshared models under the same pre-training compute budget". GLM-5.4's weights are not open
and it uses a separate 24-layer ViT for images. No published study combines looping with PKM or
tests GLA inside a loop.

### 3.2 Early-fusion and encoder-free vision-language models

Shukor et al. [18] trained 457 models and found that early fusion matches or beats late fusion at
small scale when both are trained from scratch; images entered through a single linear layer, and
bidirectional attention within an image helped. Against a *pretrained* encoder, encoder-free models
underperform at small scale and are projected to catch up around 1e22 FLOPs [19]. Ge, Li and Qiu
[20] locate the gap in layout: in encoder-free decoders of 158M–1.04B, global image information
appears within ~1B tokens, but layout information stays at 0.04–0.07 nats and does not grow with
model size, versus 0.53–0.76 nats for production encoder-free models; they define Visual Information
Gain (VIG). Early layers act as implicit encoders [21]. Production encoder-free models exist at
larger scale: Gemma 4 12B replaces a 550M encoder with one 35M-parameter matmul and scores 88.4 on
InfographicVQA (58.7 at 280 vision tokens) [22]; NEO [23] uses a two-conv stem giving one token per
32×32 px. EVE [27] supervises the patch layer with a pretrained ViT's features during training only.
Every strong sub-500M VLM found uses an 86–93M SigLIP-family encoder: SmolVLM-256M (TextVQA 50.2,
DocVQA 58.3) [24] and LFM2-VL-450M [25]. LFM3 (2026) also keeps a 164M encoder [28]. FineVision [26]
provides 24M+ samples and 9.5B answer tokens for SFT.

### 3.3 Long context in linear-attention hybrids

Fixed-state recurrent layers are bounded by state size on copying and recall [38, 39]; a minority
of attention layers closes most of the gap. Kimi Linear [29] (3:1 KDA:MLA) uses NoPE in all MLA layers
and scores 84.3 on RULER@128K versus 78.8 for its own RoPE variant; its ratio ablation favours 3:1.
Liu, He and Qiu [30] study GLA and GDN hybrids at 376M–1B: removing position embeddings from the
full-attention layers improves long-context performance, and a 776M GLA-NoPE hybrid with sliding-
window linear attention plus log-scaled logits holds 100% single-needle accuracy from 4k to 64k, but
drops to 0% at 32–64k without the window. Cohere [31] finds NoPE layers do retrieval while RoPE
layers carry recency bias, and that QK-Norm hurt long-context retrieval. Recurrent states trained on
too-short sequences fail to forget beyond them, and the minimum training length scales linearly
with state size [32]. ProLong [33] found 60% long / 40% short data best, 100% long data harmful,
cross-document masking helpful, and even 1% synthetic long-context SFT harmful; Fu et al. [34] found
0.5–5B tokens enough for retrieval anywhere in 128K at 7B scale. SmolLM3 [35] and Llama 4 [37] use
NoPE layers, and Llama 4 adds inference-time attention temperature scaling. Gated DeltaNet [36]
improves in-state recall over plain linear attention.

### 3.4 Data and distillation for small models

Strong sub-400M models train on 2–6T tokens (SmolLM2-135M on 2T [40]; Gemma 3 270M on 6T [41]), and
up to ~4 epochs of repetition costs almost nothing [42]. Knowledge storage is near ~2 bits per
parameter [43, 5]; small-hidden-size models may degrade late in heavy overtraining [44]. Chinchilla-
shaped fits [45] suggest diminishing but useful returns per token doubling. Educational-classifier
web (FineWeb-Edu/DCLM [40]), synthetic rephrasing (Nemotron-CC HQ: +5.6 MMLU over DCLM at 8B [46];
Ultra-FineWeb-L3 [47]), Stack-Edu and FineMath [40] have the best per-token evidence. Distillation
pays only when a teacher exists and up to a compute level [49]; MiniPLM [48] reweights a corpus with
a teacher across tokenizers. Matrix optimizers give ~1.3–1.4× over tuned AdamW at 0.1B [50]. In
post-training, fine-tuning on unknown facts raises hallucination [53], R-Tuning builds refusals
from a model's own errors [52], and SimPO [54] and APO [55] are length-aware alternatives to DPO.
For tools, 1–1.5B function-callers score only 15.6–36.0% on multi-turn BFCL [57, 58], and When2Call
[56] targets when not to call.

### 3.5 2026 architecture trends

Raschka's LLM Architecture Gallery [70] (142 fact sheets as of 2026-12-07) and his architecture comparison [71] show 3:1 linear:attention
hybrids, QK-Norm (45 cards), output-gated attention (35 cards; 29 of the 58 from the second half of
2026), NoPE on global layers, sparse attention indexers, widened residual streams, embedding-side
lookup tables and looped depth. Small models (≤4B) avoid MoE and use conv or linear hybrids with few
attention layers, e.g. Olmicro (24 GDN + 6 GQA, no positional encoding anywhere) [72]. Component
evidence: a head-wise post-SDPA sigmoid gate improves stability, sinks and extrapolation at <2%
latency [59]; value residuals reach equal loss with 16.11% fewer parameters [60]; Canon layers save
~30% of tokens at 8B, and GLA with a short conv matches Gated DeltaNet at 8B/1T [62, 61]; Engram
[63], AttnRes [64] and mHC [65] help at ≥1B, and memory layers beat MoE at matched compute and
parameters [67]. Below 1B, deep-and-thin layouts with tied embeddings help [68], and multi-token
prediction is reported as more useful at larger sizes [69]. Canon 4.2 also warns that architectural differences
"can all but disappear" for tuned models at 1.3B/100B tokens [62]. Ternary weights lose per
parameter below ~1B [66]; MoE trades total for active parameters.

**Position of this work.** Kestrel already has the shape the 2026 labs converged on (GLA-type
hybrid, looped middle, lookup memory). V4 is an attempt to close the narrower gaps (loop
stabilization, position scheme, token count). It also runs a small feasibility check of encoder-free
vision at a scale no published work covers, ahead of a V4.x vision run.

---

## 4 Proposed V4 method

### 4.1 Overview and parameter budget

V4 keeps V3's 20-block layout, GLA mixers, PKM sites and tied 49,152 vocabulary, and warm-starts
from the V3 base checkpoint. The added parameters (arithmetic at d = 640, 10 heads, R_max = 4):

| component | params |
|---|---|
| Damp Gate, scalar, one per pass index (4 × 641) | 2,564 |
| re-injection scales, per channel, passes 2–4 (3 × 640) | 1,920 |
| loop-index embeddings (4 × 640) | 2,560 |
| head-wise attention output gates (5 × 6,410) | 32,050 |
| value-residual λ (5 × 2) | 10 |
| Canon depthwise convs, k = 4, 25 sites (25 × 2,560) | 64,000 |
| learned per-head log-length scales (5 × 10) | 50 |
| tool tokens (4) | 2,560 |
| **shipped total** (loop 7,044 + attention retrofits 96,110 + tool tokens 2,560) | **105,714 (+0.07%) → ~157.3M** |
| patch stem conv1, 16×16×3 → 640 (+bias) (smoke test only, not exported) | 492,160 |
| patch stem conv2, 2×2, 640 → 640 (+bias) (smoke test only, not exported) | 1,639,040 |
| 2-D row/column embeddings (128 × 640) (smoke test only, not exported) | 81,920 |
| image tokens `<img>`, `</img>`, `<row_end>` (smoke test only, not exported) | 1,920 |
| vision stem subtotal (smoke test only, not exported) | 2,215,040 |

The vision stem is used only in the Phase 1 smoke run (§5.1) and is not exported; the distillation
head and the SigLIP2 teacher are training-only as well. With vision out of V4, the shipped model
stays within ~0.1M of V3, so the PKM-shrink variant once kept for an exactly 157.2M model is not
needed.

### 4.2 Gated loop updates, input re-injection, loop-index embedding, R range

For core pass r = 1…R, with entry output e and x₀ = e:

- u_r = x_{r−1} + s_r ⊙ e + p_r, with s_r (passes ≥ 2) and the loop-index embedding p_r both
  zero-initialized;
- h_r = Core(u_r), the 10 shared core blocks;
- β_r = σ(w_r · RMSNorm(x_{r−1}) + b_r), per token;
- x_r = x_{r−1} + β_r (h_r − x_{r−1}).

With s_r = 0, p_r = 0 and β_r = 1 the update reduces to x_r = h_r, which is V3 exactly. We therefore
initialize b_r high (e.g. +5, σ ≈ 0.993) so the retrofit starts at V3's function; GLM-5.4's gate [1]
is used in a retrofit too, whereas Inkling 2 Mini's closed-start gate [15] suits loops introduced
from scratch. Re-injection follows Huginn, Dory1.0 and Inkling 2 Mini [4, 16, 15], and the loop-index
embedding follows ELR [8]. Training samples R ∈ {1, 2, 3, 4} with p ≈ (0.20, 0.45, 0.25, 0.10) (mean
2.4) on every forward call, with full backpropagation through all passes, because truncation lowers
φ from 0.46 to 0.38 [6]. Mean block executions rise from 30 to 34 per token (+13%). The two core
attention blocks keep a separate KV cache per pass: Nanbeige found shared KV hurt quality [17], and
Ouro found first-pass-only KV collapsed GSM8K to 18.73 while last-pass-only KV was nearly lossless at
decode [5]; last-pass KV is a later option only if CPU memory binds. Per-token adaptive exit is
deferred, since at batch size 1 on CPU each skipped pass still has to update its GLA state.

### 4.3 NoPE with log-length scaling in the attention layers

All five GQA layers drop RoPE and position interpolation and become NoPE, with attention logits
multiplied by a log-length factor such as 1 + α·log(max(1, n / n_short)) or a learned per-head
scale. The idea follows Llama 4 and Liu et al. [37, 30]; the exact form is our design choice. GLA
remains the order carrier, which reverses V3's arrangement (compressed RoPE in the only exact-lookup
layers) to the one supported by Kimi Linear, Liu et al. and Cohere [29, 30, 31]. A RoPE arm with a
raised base (~1e6 at 32k, after SmolLM3 [35]) and a QK-norm on/off comparison run as a pre-registered
A/B. For 64k–128k at inference only, sliding-window GLA (window ~4k) plus log scaling is the one
recipe with small-model evidence [30]; 128k is advertised only if multi-key NIAH holds. This is the
one text-path change that is not function-preserving at initialization; it needs continued training.

### 4.4 Attention retrofits: output gate, value residual, Canon convs

- **Output gate** [59]: o = SDPA(q, k, v) ⊙ σ(x W_g) per head, before the output projection, bias
  initialized high (+3 to +5) so the gate starts near identity.
- **Value residual** [60]: the first attention layer's values (block 3) mixed into later attention
  layers' values with zero-initialized λ. Applied to softmax layers only; untested with GLA or loops.
- **Canon convs** [61, 62]: identity-initialized depthwise convolutions (k = 4) on the inputs of the 5
  attention mixers and the 20 MLPs. The GLA mixers already have one, so the expected gain is smaller
  than at 8B.

All three are adopted only if the Phase 1 "attention package" arm beats seed noise without a domain
regression; following Canon 4.2's warning [62], the judgment uses synthetic probes and seed-
controlled loss, not benchmark noise.

### 4.5 Encoder-free vision stem (V4.x design; smoke test only in V4)

This is the design for V4.x. V4 runs only a feasibility smoke test of it (§5.1, Phase 1): the patch
stem, the 2-D embeddings and training-only SigLIP2 distillation, trained for ~20M tokens on the
retrofit-package arm. Its purpose is to tell whether the encoder-free design learns anything on this
GLA + looped backbone before V4.x spends ~150 G4 units (estimate) on ~1B multimodal tokens. The
stem is not exported; document mode, the PKM ablation and the fallback ladder are V4.x work.

- **Stem** (NEO-style [23]): conv 16×16, stride 16, 3 → 640; GELU; conv 2×2, stride 2, 640 → 640. One
  token per 32×32 px: 144 tokens at 384², 256 per 512² tile. Document mode uses 512² tiles plus a 256²
  global view (64 tokens), capped at ~1,100 image tokens.
- **2-D position:** learned row and column embeddings added in the stem. Because attention is NoPE
  (§4.3), no 2-D RoPE is needed; GLA receives position from the embeddings and from raster order.
- **Layout and masks:** `<img>`, rows of patch tokens each ended by `<row_end>`, `</img>`. Image spans
  attend bidirectionally within themselves in the 5 attention blocks (a prefix-style span mask), which
  Shukor et al. and NEO found helpful [18, 23]; GLA stays causal in raster order.
- **Where vision is learned:** the non-looped entry stack, since early layers act as implicit
  encoders [21]. The model starts fully shared; modality-specific FFN copies would cost ~3.44M per
  layer and work against dense sharing.
- **Training-only distillation** (EVE-style [27]): a cosine/MSE loss between a linear head on entry-
  stack image states and frozen SigLIP2-B/16 patch features pooled to the 32 px grid. Teacher features
  are precomputed once and cached on Drive, so the teacher adds zero inference parameters. This
  targets the layout deficit [20]. No source validates it at ~150M.
- **PKM and image tokens:** whether to mask PKM lookups for image tokens is an ablation; no source
  covers PKM with image tokens.

### 4.6 Tool-call format

Tools are declared as JSON Schema in the system turn. Calls are emitted as
`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`; results return in a `tool` turn
(`<tool_result>…</tool_result>`) whose tokens are masked from the loss. Every tool corpus (xLAM-60k,
ToolACE, When2Call, Hermes, Glaive; together well under 0.2B tokens) is converted to this one
format. Code-execution traces use real outputs, produced by running the code on a CPU runtime. The
C# engine constrains decoding to valid JSON inside `<tool_call>`. The targets are deliberately
narrow: single and parallel calls, abstention when no tool fits, and calling a code tool instead of
inventing output.

### 4.7 What V4 does not change, and why

GLA is not swapped for Gated DeltaNet (Canon 4.2 finds GLA + short conv matches GDN at 8B/1T [62];
a V5 candidate if retrieval probes fail). No attention layers are added (3:1 already matches Kimi
Linear's best ablation point [29]). No MoE, ternary weights, larger vocabulary, Differential
attention or MTP (§3.5; MTP already lost on Kestrel). The tokenizer stays (warm start, Roost
portability, comparability). Muon + AdamW and WSD stay.

---

## 5 Training plan

### 5.1 Phases

All phases start from a go decision by the project owner and run on Colab, on a G4, within a hard
cap of **249 compute units**. Token budgets and unit costs are **estimates**; Phase 0 replaces them
with measurements. If measured rates are worse than assumed, the token budgets shrink; the unit cap
does not grow.

| phase | work | new tokens | G4 units | gate |
|---|---|---|---|---|
| 0 Measure | G4 throughput/memory at seq 4k/16k/32k ± partial checkpointing; FLA-kernel trial (adopted only if ≥10% more tokens/unit with loss and logit parity); V3 baselines (passkey/NIAH/MQAR 1k–4k, R = 1–4 sweep, HellaSwag/ARC/PIQA, closed-book known/unknown, BFCL subset, PKM-off) | 0 | 8 | measured rates replace planning numbers |
| data prep | download/tokenize on a CPU runtime; small SigLIP2-B feature cache for the smoke test only | 0 | 4 | shards complete |
| 1 Smoke pilot | control vs full retrofit package, ~75M tokens each from V3; plus the ~20M-token vision smoke run (patch stem + 2-D embeddings + SigLIP2 distillation on the package arm; not exported) | ~0.17B | 24 | package within +0.3% val_mean of control, better on synthetic probes, R3 < R2. Vision smoke (informs V4.x only): distillation loss falls and VIG-global > 0 / captions beat a text-only baseline |
| 2 Knowledge, code, tools | quality mix at seq 4k; keep pre-decay checkpoint | ~0.80B | 108 | val_mean improves each 0.2B; no domain regression |
| 3 Long context | NoPE+log vs RoPE-ABF A/B (2 × 25M at 8k); ~0.24B at 16k; ~0.13B at 32k | ~0.42B | 80 | NIAH-single ≥ 90% at 16k; 32k reported; short regression ≤ 1–2% |
| 4 Decay, SFT, release | 0.05B decay; SFT with calibrated refusals, tool traces; Roost re-teach; GGUF; parity | ~0.08B | 11 | V3 chat counters no worse; BFCL simple/parallel and When2Call improve; f16 parity |
| evals + reserve | | — | 14 | |
| total | | ~1.47B (~1.4B in the final model) | **249** | ~25 G4-hours |

The G4 estimates assume ~135 units per 1B tokens at seq 4k (including evals and Drive saves), with
contingency multipliers of ×1.35 at 16k, ×1.6 at 32k and ×1.1 for image tokens (smoke run only).
Cumulative tokens at the end: ~6.1B (4.76B + ~1.4B), about 39 per parameter.

**Consequences of the cap.**
- **Knowledge:** the new-token count is close to V3 step 4's 1.49B, which lowered val_mean by 2.3%
  but did not move chat fact accuracy.
- **Long context:** 0.42B tokens is ~85% of the 0.5B lower bound used in the literature [30, 34], so
  the target remains 16k reliable, with 32k reported only.
- **Vision:** a 20-unit vision phase would have bought ~0.13B multimodal tokens, ~1/8 of the ~1B at
  which encoder-free models learned general image content [20]; the result was expected to be too
  weak to ship. V4 therefore ships text-only and keeps only the ~3-unit smoke test. Vision moves to
  V4.x with ~1B multimodal tokens (~150 G4 units, estimate), the same design (patch stem, SigLIP2
  distillation, one shared model) and the fallback ladder. The freed units (the vision phase's 20
  and ~1 of teacher precompute) go to long context, which rises from 59 to 80 units.
- **Pilot:** a single combined pilot cannot attribute gains to individual retrofits.
- **Deferred:** the unconstrained plan (~8.2–8.7B new tokens, ~1,400 G4 units, ~13B cumulative)
  becomes the V4.x continuation from the Phase 2 pre-decay checkpoint.

### 5.2 Data mixtures

| phase | mixture (starting point, adapted from [40, 46, 33, 25]; not Kestrel-validated) |
|---|---|
| 2 | edu web (FineWeb-Edu top tiers + DCLM 60/40) 35%; synthetic QA/rephrased web (Nemotron-CC HQ, Ultra-FineWeb-L3) 15%; Cosmopedia v2 8%; code (Stack-Edu, Python-Edu) 25%; FineMath 8%; Wikipedia 5%; replay 4% |
| 3 | ~60% long documents (per-repo code, books, long web/arXiv), ~38% short quality data, ~2% synthetic recall (MQAR, key-value, copy); cross-document masking; GLA state reset at document boundaries |
| 4 anneal | FineWeb-Edu ≥ 4 + Ultra-FineWeb-L3 QA 30%; Stack-Edu Python + OpenCoder anneal 25%; Cosmopedia + Wikipedia 15%; instruction/tool/code-exec formats 15%; FineMath-4+ 10%; replay 5% |
| 4 SFT | V3 SFT mix + refusals built from V4-base's own closed-book errors [52] + removal of facts the base cannot answer [53] + tool and code-exec traces (completion-only loss) |

The warm start re-warms the learning rate with ~5% replay [51]. UltraFeedback DPO is excluded. The
249-unit budget leaves no room for a preference or RL stage; if one is added in V4.x, it is
length-controlled SimPO/APO [54, 55].

### 5.3 Compute in units and FLOPs

**Units.** Measured V3 rates give 104–115 units per 1B tokens on an A100. Arithmetic from 22–23.5k
tok/s at ~10.05 units/hour gives 119–127 on a G4. The project owner fixed the V4 budget at the 249
units available, all on a G4: ~24.8 G4-hours, or ~1.47B tokens under the plan's rates (135 units/1B
at 4k, with the long-context multipliers). The G4
needs ~20–30% fewer hours per token but costs 13–21% more units per token. The same 249 units on an
A100 would have bought ~1.6–1.75B tokens. The G4's 96 GB may allow lighter checkpointing, which
could close that gap; this is unmeasured and is the first thing Phase 0 measures. Faster
(flash-linear-attention) GLA kernels are adopted only if a ~2-unit trial shows ≥10% more tokens per
unit with loss and logit parity.

**FLOPs.** Forward cost per token is ≈ (10 + 10R) × ~10.46 MFLOPs per block + ~63 MFLOPs for the tied
LM head: ~377 MFLOPs at R = 2 and ~403 MFLOPs at mean R = 2.25. Training at ~3× forward is
~1.21 GFLOP/token, so ~1.47B new tokens is **~1.8e18 FLOPs**, excluding attention-score FLOPs and
checkpoint recomputation. At 32k, attention scores add ~42 MFLOPs per attention execution per token
(~7.8 executions at mean R), comparable to the rest of the forward pass. The ~20M-token vision smoke
run is ~2.4e16 FLOPs by the same arithmetic, and the planned V4.x vision run (~1B multimodal tokens,
~1.2e18 FLOPs) would still sit nearly four orders of magnitude below the ~1e22-FLOP point where
encoder-free vision is projected to catch up with pretrained encoders [19].

---

## 6 Evaluation protocol

- **Text.** val_mean and per-domain loss at a matched sequence length; two-hop; 3-digit arithmetic;
  distinct-4grams; verbatim copy (memorization, lower is better); HellaSwag, ARC and PIQA against
  SmolLM2-135M; closed-book QA with known/unknown labels.
- **Looping.** `loop_gain` and math/reasoning/multi-hop at R = 1, 2, 3, 4 (per-modality loop gain
  moves to V4.x).
- **Synthetic probes** for ablations: MQAR, multi-hop, copy at controlled distances.
- **Long context.** Passkey; RULER-style NIAH (single, multi-key, multi-value) and variable tracking
  at 4k–64k; BABILong qa1–qa3 at 4k–32k; copy and two-hop at 0.5k–64k; per-position loss as a
  diagnostic only; short-context regression. Evaluated again after SFT, since some long-context
  gains appear only then [33]. (RULER, HELMET and BABILong are named in the notes, but their papers
  were not read for this work; no reference is given for them.)
- **Vision (smoke test only in V4).** During and at the end of the ~20M-token Phase 1 smoke run:
  distillation loss, VIG-global and VIG-layout [20], and COCO Karpathy CIDEr against a text-only
  baseline. The post-SFT vision benchmarks move to V4.x: POPE, VQAv2 subset, GQA, TextVQA, ChartQA,
  DocVQA-val, AI2D, OCRBench and held-out chat-with-image prompts, with VIG every ~0.5B tokens; MMMU
  would be reported but is near chance at this size (SmolVLM-256M: 29.0 [24]).
- **Tool use.** BFCL simple, multiple and parallel AST; When2Call [56]; JSON validity with and
  without constrained decoding. Multi-turn agentic BFCL is out of scope.
- **Chat.** The V3 counters (`scripts/eval_chat.py`) at temp 0.5, top-p 0.9, top-k 30.
- **Roost.** Self-facts recall and chat Q&A; frozen-suite regression; the 50-fact benchmark.
- **CPU speed and parity.** C# engine vs PyTorch at f32/f16/q8_0, at 4k and 32k, R = 1–4, text
  inputs (image inputs in V4.x, since V4 does not export the stem) (V3 gate: f16 max |Δlogit| ≤ ~0.017, argmax 100%); decode tok/s at R = 1–4; prefill
  time and memory at 4k, 32k and 128k; KV memory (~3.5 KiB/token at R = 2 and ~5.5 KiB/token at R = 4
  at fp16 by arithmetic, i.e. ~112 MiB and ~176 MiB at 32k).

---

## 7 Expected outcomes, stated as hypotheses

None of these has been tested on Kestrel. Each gives the evidence, a projection, and the result that
would falsify it.

| # | hypothesis | evidence | projection (not a result) | falsified if |
|---|---|---|---|---|
| H1 | The loop package makes R a quality dial at 157M | Huginn's "ignore the state" failure [4]; ELR's gated update and loop-index conditioning remove the one-loop tax [8]; GLM-5.4 needed a gate for stability [1]; Kestrel's R3 ≈ R2 today | loop_gain R3 < R2 and R4 ≤ R3 on reasoning probes; R=1 quality preserved | Phase 1 loop arm gives R3 ≥ R2 |
| H2 | Looping helps reasoning and multi-hop more than knowledge | ~2 bits/param looped or not [5]; GLM-5.4: +11.3 AIME25, +8.7 GPQA vs +3.4 MMLU-Pro [1] | gains concentrate in two-hop/multi-hop and math probes; closed-book QA moves little | knowledge QA gains exceed reasoning gains |
| H3 | NoPE + log scaling + 16k/32k training gives reliable single-needle retrieval to 16k | 776M GLA-NoPE hybrid 100% NIAH-SK1 4k–64k [30]; Kimi Linear NoPE 84.3 vs RoPE 78.8 [29]; Stuffed Mamba [32] | NIAH-single ≥ 90% at 16k (32k reported); multi-key weaker; short-context loss within 1–2% | NIAH-single < 90% at 16k after Phase 3, in both A/B arms |
| H4 | More quality tokens lower loss with diminishing returns but move chat facts little | Chinchilla-shaped fits [45]: ~0.15 nats for 4.76B → 10B with dense-transformer constants; V3 step 4 (−2.3% val_mean, facts flat) | val_mean falls each 0.5B in Phase 2; chat facts change little without tools and calibrated refusals | val_mean plateaus early (late-plateau risk at d = 640 [44]) |
| H5 | Smoke test: the encoder-free stem with SigLIP2 distillation learns some image content on the GLA + looped backbone within ~20M tokens | early fusion wins from scratch at small scale [18]; global image information appears within ~1B tokens in 158M–1.04B encoder-free decoders [20]; encoder-free lags pretrained encoders below ~1e22 FLOPs [19] | distillation loss falls and VIG-global > 0 (or captions beat a text-only baseline) by the end of the Phase 1 smoke run. V4.x expectations, not tested in V4: basic captioning/VQA, weak OCR, POPE ≥ 70, TextVQA in the 10–30 range (opinion from the notes) | VIG-global ≈ 0 at the end of the Phase 1 smoke run |
| H6 (V4.x) | SigLIP2 feature distillation raises layout information | EVE's training-only supervision [27]; the deficit is layout [20] | VIG-layout higher with distillation than without at equal tokens | no VIG-layout difference in a V4.x with/without-distillation comparison (the V4 smoke run has no no-distillation arm, so it cannot test this) |
| H7 | One tool format plus constrained decoding gives usable single and parallel calls | 1–1.5B models reach high single-call AST but 15.6–36.0% multi-turn [57, 58]; SmolLM2 dropped tool SFT at 135M [40] | BFCL simple/parallel AST and When2Call improve over V3; JSON validity near 100% with constraints | no BFCL or When2Call improvement over V3 |
| H8 | The attention retrofits help little on benchmarks but are visible on probes | differences "can all but disappear" at 1.3B/100B tokens [62]; gate, value residual and Canon gains measured at ≥1.7B [59, 60, 62] | small or no benchmark change; possible gains on MQAR and stability | probes and seed-controlled loss show no gain (then they are dropped) |
| H9 | CPU decode slows with R roughly in proportion to block reads | each loop re-reads ~half the non-embedding, non-PKM weights | R=2 ≈ 1.4–1.5× and R=3 ≈ 1.8–2× the R=1 time per token (estimate from the notes) | measured ratios differ substantially |

---

## 8 Limitations and risks

- **No V4 evidence exists.** Every V4 number here is a projection. No source tests these components
  on a looped GLA hybrid with PKM at ~150M; looping, n-gram tables and early fusion have no 2026
  evidence at 100–200M.
- **Compute.** Throughput at 16k–32k is unmeasured; budgets scale with it.
  `torch.compile` graph-breaks on the GLA chunk loop, and the only route to more tokens per unit (FLA
  kernels) conflicts with the project's "no custom kernels" rule.
- **Vision is deferred, not shown to work.** V4 ships text-only. The ~20M-token smoke run can show
  whether the encoder-free stem learns anything on this backbone, not whether V4.x vision will be
  usable; even V4.x's ~1B multimodal tokens (~150 G4 units, estimate) are expected to leave layout
  and OCR weak [20]. The fallback ladder moves to V4.x; its evidence-backed end (frozen SigLIP2-B +
  projector, +~86M parameters) breaks both user constraints.
- **Text regression from multimodal training** at 157M, which has little spare capacity, is a V4.x
  risk; the V4 smoke run is a branch that is not exported.
- **Long context** gets ~0.42B tokens, ~85% of the 0.5B lower bound in the literature [30, 34]; 16k
  may still fall short of the gate.
- **Knowledge.** More tokens may not move chat facts (they did not in V3 step 4); calibrated refusal
  and tool-backed retrieval are the planned mitigation.
- **NoPE conversion** of pretrained RoPE layers at this scale is untested; the RoPE-ABF arm is the
  hedge.
- **Measurement noise.** At this scale, architectural differences may be invisible on benchmarks;
  decisions rely on synthetic probes and seed-controlled loss.
- **Roost** must be re-taught and re-validated after any loop or PKM change; the 50-fact benchmark is
  still below its gate.
- **Data licensing** (Nemotron-CC-v2 is gated; Ultra-FineWeb and the vision datasets were not
  checked; the latter matter mainly for V4.x) may force substitutions. Stack-Edu requires a separate download.
- **Secondary sources.** Several 2026 model details come from a curator's gallery or trackers, not
  vendor model cards. GLM-5.4's pass-2 window size (128) is a likely reading of a small figure label.
- **Operations.** Each new Colab runtime needs a manual Drive-permission click; one V3 disconnect cost
  ~11 hours.

---

## 9 Conclusion

Kestrel-Nano V1–V3 showed that a 157M hybrid with a looped core and product-key memory can be
trained on a hobby budget, shipped as a native CPU app, and taught facts after release. They also
showed its limits: thin knowledge at ~30 tokens per parameter, a loop that does not use extra
depth, and no measured long-context, vision or tool ability. V4, as proposed, is a text-only release
that addresses the narrow gaps the evidence points to: a gate, an anchor and a depth signal for the
loop; position bias moved out of the retrieval layers and training at 16k–32k; ~1.5B more quality
tokens (the ~8B the evidence supports is deferred to V4.x); and one tool format, for ~0.1M added
parameters. Vision is the one place where the constraints and the evidence pull apart. Within 249
units it would have been too weak to ship, so V4 spends ~3 units on a smoke test of the encoder-free
stem, distilled from a teacher that never ships, and V4.x takes vision on with ~1B multimodal tokens
if the smoke test shows the backbone learns anything. The decisions will rest on capability probes
(loop gain at R = 3–4, needle retrieval at 16k–32k, tool-call accuracy, and visual information gain
for the smoke test) rather than loss curves, which already decoupled from chat behaviour once at
this size. **None of this has been trained yet.**

---

## References

Dates are publication or first-submission dates as recorded in the research notes; where the notes
give none, the month is read from the arXiv identifier. "Read 2026-12-07" marks vendor pages read on
that date.

1. Z.ai. "GLM-5.4: Toward Generalized Coding with Our First Loop Transformer." Blog, 2026-11-23. https://z.ai/blog/glm-5.4
2. Z.ai. GLM-5.4 developer documentation. Read 2026-12-07. https://docs.z.ai/guides/llm/glm-5.4
3. VentureBeat. Article on GLM-5.4. Undated in the notes; covers the 2026-11-23 launch. https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice (secondary; cited for the correction in §2.5)
4. Geiping et al. "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach" (Huginn). arXiv:2502.05171, 2025-02-07. https://arxiv.org/abs/2502.05171
5. Zhu et al. "Scaling Latent Reasoning via Looped Language Models" (Ouro). arXiv:2510.25741, 2025-10. https://arxiv.org/abs/2510.25741
6. Schwethelm, Rueckert, Kaissis. "How Much Is One Recurrence Worth?" (Iso-Depth Scaling Laws). arXiv:2604.21106, 2026-04-22 (v4 2026-10-28). https://arxiv.org/abs/2604.21106
7. Yang et al. "STARS: Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped LMs." arXiv:2605.26733, 2026-05-26. https://arxiv.org/abs/2605.26733
8. Ladhak et al. "One Model to Loop Them All" (Elastic Latent Recurrence). arXiv:2610.12582, 2026-10-08. https://arxiv.org/abs/2610.12582
9. Lin, Guo, Zhu, Ye, Eshraghian. "Allocating Recurrent Compute in Looped Language Models" (MixerLoop). arXiv:2608.18230, 2026-08-18. https://arxiv.org/abs/2608.18230
10. Bae et al. "Mixture-of-Recursions." arXiv:2507.10524, 2025-07-14. https://arxiv.org/abs/2507.10524
11. Wu et al. "Parallel Loop Transformer." arXiv:2510.24824, 2025-10-28. https://arxiv.org/abs/2510.24824
12. McLeish et al. "Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence." arXiv:2511.07384, 2025-11-10. https://arxiv.org/abs/2511.07384
13. Saunshi et al. "Reasoning with Latent Thoughts: On the Power of Looped Transformers." arXiv:2502.17416, 2025-02. https://arxiv.org/abs/2502.17416 (not re-fetched)
14. Dehghani et al. "Universal Transformer." arXiv:1807.03819, 2018-07. https://arxiv.org/abs/1807.03819 (not re-fetched)
15. Thinking Machines Lab. "Inkling 2 Mini." Blog, 2026-11-20. https://thinkingmachines.ai/news/inkling-2-mini/
16. S. Raschka. Looped Transformer explainer, LLM Architecture Gallery. Updated 2026-11-25. https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing.md
17. S. Raschka. Ahead of AI (GPT-6 "Astra", looped transformers). 2026-09-09. https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and
18. Shukor et al. "Scaling Laws for Native Multimodal Models." arXiv:2504.07951, 2025-04 (ICCV 2025). https://arxiv.org/abs/2504.07951
19. Chen et al. "How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining." arXiv:2609.35457, 2026-09-28. https://arxiv.org/abs/2609.35457
20. Ge, Li, Qiu. "What Does the Visual Encoder Buy?" arXiv:2611.26917, 2026-11-20. https://arxiv.org/abs/2611.26917
21. "Encoder-Free Multimodal LLMs Learn Implicit Encoders." arXiv:2610.24239, 2026-10-16. https://arxiv.org/abs/2610.24239
22. Gemma 4 Technical Report. arXiv:2607.02770, 2026-07-02. https://arxiv.org/html/2607.02770v1
23. "From Pixels to Words" (NEO). arXiv:2510.14979, 2025-10 (ICLR 2026). https://arxiv.org/html/2510.14979
24. SmolVLM. arXiv:2504.05299, 2025-04-07. https://arxiv.org/html/2504.05299v1
25. Liquid AI. LFM2-VL blog post. 2025-08-12. https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models
26. FineVision. arXiv:2510.17269, 2025-10-20. https://arxiv.org/abs/2510.17269v1
27. EVE. arXiv:2406.11832, 2024-06. https://arxiv.org/abs/2406.11832 (not re-fetched)
28. Liquid AI. "LFM3." Blog, 2026-10-27. https://www.liquid.ai/blog/lfm3
29. Kimi Team. "Kimi Linear." arXiv:2510.26692, 2025-10-30. https://arxiv.org/html/2510.26692
30. Liu, He, Qiu. "Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position." arXiv:2610.10114, 2026-10-07. https://arxiv.org/abs/2610.10114
31. Yang et al. (Cohere). "Rope to Nope and Back Again." arXiv:2501.18795, 2025-01-30. https://arxiv.org/html/2501.18795
32. Chen et al. "Stuffed Mamba." arXiv:2410.07145, 2024-10-09. https://arxiv.org/abs/2410.07145
33. Gao, Wettig, Yen, Chen. ProLong. arXiv:2410.02660, 2024-10-03. https://arxiv.org/html/2410.02660
34. Fu et al. "Data Engineering for Scaling LMs to 128K." arXiv:2402.10171, 2024-02-15. https://arxiv.org/abs/2402.10171
35. Hugging Face. "SmolLM3." Blog, 2025-07-08. https://huggingface.co/blog/smollm3
36. Yang, Kautz, Hatamizadeh. Gated DeltaNet. arXiv:2412.06464, 2024-12 (ICLR 2025). https://arxiv.org/html/2412.06464
37. Meta AI. Llama 4 blog post. 2025-04-05. https://ai.meta.com/blog/llama-4-multimodal-intelligence/
38. Jelassi et al. "Repeat After Me." arXiv:2402.01032, 2024-02-01. https://arxiv.org/abs/2402.01032
39. Arora et al. "Zoology." arXiv:2312.04927, 2023-12-08. https://arxiv.org/abs/2312.04927
40. SmolLM2. arXiv:2502.02737, 2025-02. https://arxiv.org/html/2502.02737v1
41. Google. "Introducing Gemma 3 270M." Blog, 2025-08. https://developers.googleblog.com/en/introducing-gemma-3-270m/
42. Muennighoff et al. Data repetition study. arXiv:2305.16264, 2023-05. https://arxiv.org/abs/2305.16264
43. Allen-Zhu, Li. "Physics of Language Models: Part 3.3." arXiv:2404.05405, 2024-04. https://arxiv.org/abs/2404.05405 (not re-fetched)
44. Godey et al. arXiv:2404.07647, 2024-04. https://arxiv.org/abs/2404.07647 (not re-fetched)
45. Hoffmann et al. (Chinchilla). arXiv:2203.15556, 2022-03. https://arxiv.org/abs/2203.15556 (not re-fetched)
46. Nemotron-CC. arXiv:2412.02595, 2024-12. https://arxiv.org/abs/2412.02595
47. OpenBMB. Ultra-FineWeb-L3 dataset card, dated 2026-05-28. https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3
48. MiniPLM. arXiv:2410.17215, 2024-10 (ICLR 2025). https://arxiv.org/abs/2410.17215
49. Busbridge et al. "Distillation Scaling Laws." arXiv:2502.08606, 2025-02 (ICML 2025). https://arxiv.org/abs/2502.08606
50. Wen, Hall, Ma, Liang. "Fantastic Pretraining Optimizers." arXiv:2509.02046, 2025-09 (ICLR 2026). https://arxiv.org/abs/2509.02046
51. Ibrahim et al. arXiv:2403.08763, 2024-03. https://arxiv.org/abs/2403.08763 (not re-fetched)
52. Zhang et al. "R-Tuning." arXiv:2311.09677, 2023-11. https://arxiv.org/abs/2311.09677 (not re-fetched)
53. Gekhman et al. arXiv:2405.05904, 2024-05. https://arxiv.org/abs/2405.05904 (not re-fetched)
54. SimPO. arXiv:2405.14734, 2024-05. https://arxiv.org/abs/2405.14734 (not re-fetched)
55. APO. arXiv:2408.06266, 2024-08. https://arxiv.org/abs/2408.06266 (not re-fetched)
56. When2Call. arXiv:2504.18851, 2025-04 (NAACL 2025). https://arxiv.org/abs/2504.18851 (not re-fetched)
57. benchmarklist. xLAM-2-1b-fc-r page. Read 2026-12-07. https://benchmarklist.com/models/xlam-2-1b-fc-r/ (secondary aggregator)
58. benchmarklist. Hammer2.1-1.5B page. Read 2026-12-07. https://benchmarklist.com/models/hammer2.1-1.5b/ (secondary aggregator)
59. Qiu et al. (Qwen). Gated attention: sigmoid gate after SDPA. arXiv:2505.06708, 2025-05-10. https://arxiv.org/abs/2505.06708
60. ResFormer (value residual learning). arXiv:2410.17897, 2024-10-23. https://arxiv.org/abs/2410.17897
61. Allen-Zhu. "Physics of Language Models: Part 4.1." arXiv:2512.17351, 2025-12-19. https://arxiv.org/abs/2512.17351v1
62. Allen-Zhu. "Physics of Language Models: Part 4.2." arXiv:2611.24963, 2026-11-12. https://arxiv.org/abs/2611.24963
63. DeepSeek and PKU. Engram / conditional memory. arXiv:2601.07372, 2026-01-12. https://arxiv.org/abs/2601.07372
64. Moonshot. "Attention Residuals." arXiv:2603.15031, 2026-03-16. https://arxiv.org/abs/2603.15031
65. DeepSeek. mHC (Manifold-Constrained Hyper-Connections). arXiv:2512.24880, 2025-12-31. https://arxiv.org/abs/2512.24880
66. Spectra. arXiv:2407.12327, 2024-07. https://arxiv.org/abs/2407.12327
67. Meta. "Memory Layers at Scale." arXiv:2412.09764, 2024-12-12. https://arxiv.org/abs/2412.09764
68. Liu et al. MobileLLM. arXiv:2402.14905, 2024-02-22. https://arxiv.org/abs/2402.14905
69. Gloeckle et al. Multi-token prediction. arXiv:2404.19737, 2024-04-30. https://arxiv.org/abs/2404.19737
70. S. Raschka. LLM Architecture Gallery; index "Last updated: 2026-12-07". https://sebastianraschka.com/llm-architecture-gallery/ (index: https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
71. S. Raschka. "The Big LLM Architecture Comparison." 2025-07-19, updated 2026-04-02. https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison
72. Olmicro 2.7B fact sheet, LLM Architecture Gallery. https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b.md (secondary)

**Project documents** (MalxTech, Project Kestrel; https://github.com/YoMosa2009/Kestrel)

- P1. [README.md](../../README.md)
- P2. [HANDOFF.md](../../HANDOFF.md)
- P3. [docs/09 — Nano v0.1 findings](../09-nano-v01-findings.md)
- P4. [docs/10 — Phase C plan](../10-phase-c-plan.md)
- P5. [docs/11 — V3 plan and results](../11-v3-plan.md)
- P6. [docs/12 — Roost V2](../12-roost-v2.md)
- P7. [NANO_RUNBOOK.md](../../NANO_RUNBOOK.md)
- P8. [docs/13 — V4 research survey](../13-v4-research.md)
- P9. [docs/14 — V4 plan](../14-v4-plan.md)
- P10. [reports/Kestrel V4 research roadmap.md](../../reports/Kestrel%20V4%20research%20roadmap.md) (2026-12-07)
- P11. [research_notes/Kestrel V4 research roadmap/](../../research_notes/Kestrel%20V4%20research%20roadmap/) (8 notes files, 2026-12-07)
