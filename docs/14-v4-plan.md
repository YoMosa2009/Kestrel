# 14 — Kestrel V4 plan (proposed, not started)

> **Status (2026-12-07): proposal only. Nothing in this plan has been trained, run or measured.**
> Per the user's rules: **nothing is trained or run until the user says go**, and **all compute
> (training, evals, inference) runs on Colab; none runs on the local PC.** Packaging, file
> conversion and app builds stay local as before.
>
> Evidence for every choice is in [docs/13](13-v4-research.md) (research survey), which condenses
> [reports/Kestrel V4 research roadmap.md](../reports/Kestrel%20V4%20research%20roadmap.md) and the notes in
> [research_notes/Kestrel V4 research roadmap/](../research_notes/Kestrel%20V4%20research%20roadmap/).
> The design paper is [papers/kestrel-v4-paper.md](papers/kestrel-v4-paper.md). Every V4 number
> below is an estimate or a design choice unless it is labelled "measured".

## In plain terms

**V4 keeps Kestrel-Nano at about 157M parameters and makes it better at four things:** thinking
harder per token (the looped core), reading long inputs (32k context), seeing images (one shared
model, no separate vision tower), and using tools. It does this mostly with **more and better
training data at longer sequence lengths**, plus a few cheap architecture changes that together
add about 2.3M parameters (+1.5%).

**What not to expect.** V4 will still hallucinate facts: knowledge at this size is capped near
~2 bits per parameter, and V3's lower val loss did not move chat facts. It will not read documents
or small text in images well. It will not do multi-turn agent work.

**Cost.** About 1,400 Colab units on a G4, roughly 7 months at 200 units/month, finishing around
June–July 2027 at ~13B cumulative tokens (4.76B + ~8.2–8.7B new; the report rounds to 12–13B). A text-only V4 can ship earlier (after Phase 3) if
vision fails its gate.

---

## 1. Goals and constraints

| goal | V4 target (hypothesis, to be gated) | why this target |
|---|---|---|
| reasoning per token | the looped core becomes a quality dial: R=3 beats R=2, R=4 does not collapse | V3's R=3 never beat R=2 |
| long context | NIAH-single ≥90% at 32k, multi-key reported, short-context regression ≤1–2% | no retrieval eval exists today; 4k via PI only |
| vision | captioning, simple VQA, screenshot gist; POPE ≥70 | encoder-free at ~1e19 FLOPs is weak on layout/OCR |
| tools and code | one `<tool_call>` format, parallel calls, abstention, code-exec tool; BFCL simple/parallel AST and When2Call improve | 1–1.5B models score only 15–36% on multi-turn BFCL |
| knowledge | ~13B cumulative tokens (~80 per parameter) on quality data; calibrated refusals | V3 is at ~30 tokens/param |

**Hard constraints** (user): parameter count kept ~157M; one densely shared model for text and
images; CPU inference in the C# engine; Colab only; Google AI Pro at 200 units/month (resets to
full each month, per the user); the user chose a **G4** runtime.

---

## 2. Target spec

| | V3 (released 2026-11-04, measured) | V4 (proposed) |
|---|---|---|
| params | 157.2M | **~159.5M** (+2.32M, +1.5%) |
| blocks | 5 entry + 10 core × R + 5 exit | same |
| mixers | 15 NoPE GLA + 5 RoPE GQA (PI ×4, QK-RMSNorm) | 15 NoPE GLA + 5 **NoPE** GQA with **log-length logit scale** (RoPE-ABF kept as A/B arm); QK-norm on/off decided by pilot |
| loop | R ∈ {1,2,3}, p = (.25,.5,.25), no gate, no re-injection | R ∈ {1,2,3,4}, p ≈ (.15,.45,.25,.15); **Damp Gate**, **re-injection**, **loop-index embedding** |
| attention extras | none | head-wise **output gate**, **value residual**, **Canon convs** on attention and MLP inputs |
| memory | 2 PKM sites, 16,384 slots each | unchanged (size change is an option, §2.2) |
| vocab | 49,152 tied byte-level BPE | 49,152 + 3 image tokens + 4 tool tokens = 49,159 (≤65,536 uint16 limit) |
| context | 4,096 | trained at **32,768**; 64k–128k only via SWLA + log scaling if multi-key NIAH holds |
| vision | none | encoder-free 2-conv patch stem, 1 token per 32×32 px, 2-D row/col embeddings |
| tokens | 4.76B | ~13B cumulative: ~8.2–8.7B new, of which ~2.5–3B is the multimodal Phase 4 (≥40% of it text) |

### 2.1 Every added parameter

Arithmetic at d_model 640, 10 query heads, R_max 4. Design choices are marked.

| # | component | formula | params |
|---|---|---|---|
| 1 | Damp Gate, scalar per pass (design choice: scalar; one gate per pass index, 4 passes) | 4 × (640 + 1) | 2,564 |
| 2 | Re-injection scale, per-channel, zero-init (passes 2–4) | 3 × 640 | 1,920 |
| 3 | Loop-index embedding, zero-init | 4 × 640 | 2,560 |
| 4 | Head-wise output gate on 5 GQA layers (640→10 + bias) | 5 × (6,400 + 10) | 32,050 |
| 5 | Value residual λ (design choice: 2 scalars per attention layer) | 5 × 2 | 10 |
| 6 | Canon depthwise conv k=4 on the 5 attention-mixer inputs and 20 MLP inputs | 25 × 640 × 4 | 64,000 |
| 7 | Learned per-head log-length scale (design choice; a fixed formula would be 0) | 5 × 10 | 50 |
| 8 | Patch stem conv1: 16×16×3 → 640, stride 16 (+bias) | 491,520 + 640 | 492,160 |
| 9 | Patch stem conv2: 2×2, 640 → 640, stride 2 (+bias) | 1,638,400 + 640 | 1,639,040 |
| 10 | 2-D row/column position tables (64 rows + 64 columns) | 128 × 640 | 81,920 |
| 11 | `<img>`, `</img>`, `<row_end>` embedding rows (tied) | 3 × 640 | 1,920 |
| 12 | Tool tokens (design choice: `<tool_call>`, `</tool_call>`, `<tool_result>`, `</tool_result>`) | 4 × 640 | 2,560 |
| | **Total added** | | **2,320,754 (≈2.32M, +1.48%)** |

Subtotals: loop 7,044; attention retrofits 96,110; vision 2,215,040; tool tokens 2,560.

**Not counted** (training only, never exported): the linear head that maps entry-stack image
states to SigLIP2-B features for distillation, and the frozen SigLIP2-B teacher itself.

### 2.2 Variants and the size rule

- **Vector Damp Gate** (640→640 per pass, as GLM-5.4's ⊙ implies) instead of scalar: +410,240 if
  shared across passes, +1,640,960 if one per pass. Run only if the Phase 1 scalar gate shows gain.
- **Exactly 157.2M**: shrinking each PKM site from 128² to 121² slots saves 2 × 1,743 × 640 =
  2,231,040 parameters, close to the 2.32M added. **Not recommended by default:** it breaks the warm
  start of the PKM tables, re-opens Roost tuning, and PKM's contribution has never been measured
  (Phase 0 measures it). The user decides whether ~159.5M counts as "~157M".

---

## 3. Architecture changes

### 3.1 Loop package (retrofit onto V3's working loop)

For core pass r = 1…R, with entry-stack output e and x₀ = e:

```
u_r   = x_{r-1} + s_r ⊙ e + p_r          # s_r zero-init (r ≥ 2 only), p_r zero-init loop-index embedding
h_r   = Core(u_r)                         # the 10 shared core blocks, as in V3
β_r   = sigmoid(w_r · RMSNorm(x_{r-1}) + b_r)   # per token; b_r initialised high (e.g. +5, σ ≈ 0.99)
x_r   = x_{r-1} + β_r · (h_r − x_{r-1})   # GLM-5.4 "Damp Gate"
```

With s_r = 0, p_r = 0 and β_r = 1 this is exactly V3 (x_r = h_r). With b_r = +5 it is V3 to
within σ(5) ≈ 0.993. This is why the bias starts high for a retrofit; Inkling 2 Mini's
"starts closed" gate suits a loop introduced from scratch.

- **R sampling:** per forward call (already per micro-batch), R ∈ {1,2,3,4} with p ≈ (0.15, 0.45,
  0.25, 0.15), mean ~2.4. Full backprop through all passes (truncation lowers φ to 0.38).
- **Block FLOPs:** 34 block executions per token at mean R vs 30 at V3's mean 2 (+13%).
- **KV:** per-pass caches for the 2 core attention blocks by default. Last-pass-only KV at decode
  is tested only if CPU memory at 128k binds. First-pass-only KV is not used (Ouro: GSM8K fell to
  18.73).
- **Stability:** watch `loop_gain` at R=4 vs R=3. If R=4 degrades, add post-norm on core outputs
  (sandwich) or STARS-style Jacobian regularization in a follow-up arm.
- **Deferred:** per-token adaptive exit, Coconut-style latent reasoning, MixerLoop.

### 3.2 Position scheme

- All 5 GQA layers: **NoPE**, with logits scaled by a log-length factor, e.g.
  `1 + α·log(max(1, n / n_short))` or a learned per-head scale. The exact form is a design choice;
  the idea is from Llama 4 and Liu, He & Qiu (2026). **Drop PI.**
- **A/B arm:** RoPE with a raised base (~1e6 at 32k, following SmolLM3), no PI.
- **QK-norm on vs off** tested in the same pilot (Cohere found QK-Norm hurt long-context retrieval).
- GLA stays NoPE and carries order. **Sliding-window GLA** (window ~4k) is an inference-time option
  for 64k–128k only.

### 3.3 Attention retrofits (Phase 1 "attention package")

- **Head-wise sigmoid output gate** after SDPA, before `wo`; bias initialized high (+3 to +5) so
  V3's function is roughly preserved.
- **Value residual**: first attention layer's V (block 3) mixed into later attention layers' V
  with zero-init λ. Softmax layers only; untested with GLA or loops.
- **Canon-style depthwise convs** (k=4, identity init, as GLAMixer already does) on the
  attention-mixer and MLP inputs. Expected gain is smaller than Canon 4.2's, because the 15 GLA
  mixers already have a conv.

### 3.4 Vision stem (Phase 1 feasibility, Phase 4 training)

- **Stem:** conv 16×16 stride 16 (3→640), GELU, conv 2×2 stride 2 (640→640): one token per 32×32 px.
  Add learned row and column embeddings in the stem (2-D position, since attention is NoPE).
- **Token layout:** `<img>` + rows of patch tokens each closed by `<row_end>` + `</img>`. 384² →
  144 tokens (default); 512² tile → 256; document mode = 512² tiles + 256² global (64 tokens),
  capped at ~1,100 image tokens.
- **Masks:** bidirectional within each image span in the 5 attention blocks (prefix-style span
  mask); GLA stays causal in raster order. Optional reverse GLA scan over image spans in 1–2 entry
  blocks is a later ablation.
- **Where vision is learned:** the non-looped entry stack (early layers act as implicit encoders).
  Start fully shared; no modality-specific FFN copies (~3.44M per layer).
- **Distillation (training only):** cosine/MSE loss between a linear head on entry-stack image
  states and frozen SigLIP2-B/16 patch features pooled to the 32 px grid. Teacher features are
  precomputed once on Colab and cached on the 5 TB Drive.
- **PKM and image tokens:** ablate masking PKM lookups for image tokens; log loop gain per modality.

### 3.5 Tool-call format

- Tools listed as JSON Schema in the system turn. Calls: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.
  Results return in a `tool` turn wrapped in `<tool_result>…</tool_result>`, **masked from the loss**.
- One format for every corpus (xLAM-60k, ToolACE, When2Call, Hermes, Glaive); all converted.
- Code-execution traces: the assistant emits code, calls a `python` tool, gets the real output in a
  masked tool turn, then answers. Real outputs are produced by running the code on a Colab CPU
  runtime (this is not model compute).
- The C# engine constrains decoding to valid JSON inside `<tool_call>`.

### 3.6 What stays

GLA mixers (Gated DeltaNet is a V5 candidate), PKM sites and sizes, the tied 49,152 BPE, Muon +
AdamW, WSD, assistant-only SFT loss, chat template, `--schedule-start` and WSD re-warm on resume.

---

## 4. Data mix and token budgets

Starting mixes are adapted from SmolLM2, Nemotron-CC, ProLong and LFM2-VL at larger scale. None is
Kestrel-validated; Phase 1's data arm tests the web/synthetic split. Warm start: V3 base
`runs/pretrain_v3/ckpt.pt` (4.76B tokens; whether a pre-decay V3 checkpoint exists is unchecked).

### 4.1 Phase 2 knowledge stable phase (~2.5B tokens, seq 4–8k)

| source | share | tokens |
|---|---|---|
| edu web: FineWeb-Edu score ≥3 + DCLM (60/40) and/or Ultra-FineWeb | 35% | ~0.88B |
| synthetic QA / rephrased web: Nemotron-CC HQ synthetic, Ultra-FineWeb-L3 | 15% | ~0.38B |
| Cosmopedia v2 (≤4 epochs total) | 8% | ~0.20B |
| code: Stack-Edu (Python ~half), Python-Edu repeats ≤4 epochs; OpenCoder/StarCoderData Python if Stack-Edu download is impractical | 25% | ~0.63B |
| math: FineMath-3+/4+ | 8% | ~0.20B |
| Wikipedia (2–3 epochs OK) | 5% | ~0.13B |
| replay of V1/V3 mix | 4% | ~0.10B |

### 4.2 Phase 3 long context (~1.8–2.0B tokens)

| stage | tokens | seq | mix |
|---|---|---|---|
| NoPE+log-scale vs RoPE-ABF (and QK-norm) A/B | ~0.2B | 8–16k | as below |
| 16k | ~0.8B | 16,384 | ~60% long (per-repo concatenated code, books, long web/arXiv), ~37–39% short quality (Phase 2 mix), 1–3% synthetic recall (MQAR, key-value, copy at 1k–seq) |
| 32k | ~1.0B | 32,768 | same, larger share of ≥32k documents |

Cross-document attention masking and GLA state reset at each document boundary. The report lists
the phase at ~1.8B; the stage budgets sum to 2.0B if the A/B tokens are not carried forward.

### 4.3 Phase 4 vision joint training (~2.5–3B tokens)

- Alignment top-up (stem + entry stack) on dense captions with ~30% text replay.
- Joint continued pretraining: **≥40% text** (including long documents), ~35% captions and
  OCR-heavy captions, ~15% interleaved (OBELICS subset), ~10% FineVision QA. Distillation on.
- Licenses and sizes of the image datasets must be checked on the dataset cards first.

### 4.4 Phase 5 anneal (~0.6B tokens) and SFT

| anneal source | share |
|---|---|
| FineWeb-Edu ≥4 and Ultra-FineWeb-L3 QA | 30% |
| Stack-Edu Python, OpenCoder annealing corpus | 25% |
| Cosmopedia v2 + Wikipedia | 15% |
| instruction format in the chat template: smol-smoltalk subset, tool calls in the one format, When2Call, code-exec traces (tool turns masked) | 15% |
| FineMath-4+ | 10% |
| replay | 5% |

**SFT:** V3's SFT mix (with its fixes) + R-Tuning-style calibrated refusals from V4-base's own
closed-book errors + removal of SFT facts the base cannot answer + tool and code-exec traces +
a FineVision subsample (completion-only loss, little CoT). Short-instruction SFT only (no long
synthetic SFT). No UltraFeedback DPO. If a preference stage is used: length-controlled SimPO/APO.
RLVR only on tool-call JSON validity and argument match.

---

## 5. Phased plan with go/no-go gates

Each phase starts only after the user says go. Units are G4 estimates at ~125 units/1B at seq 4k
(~135 with evals and Drive saves), +30% contingency on Phases 3–4 because long-sequence and
image-token throughput is unmeasured.

| phase (target month) | work | new tokens | G4 units (est.) | gate to continue |
|---|---|---|---|---|
| **0. Measure** (Dec 2026) | G4 matrix: tok/s, units/hour, peak memory at seq 4k/16k/32k, with and without partial checkpointing; FLA kernel trial against the C# parity harness (needs a rule decision, §11). V3 baselines: passkey/NIAH/MQAR at 1k–4k, loop sweep R=1–4, HellaSwag/ARC/PIQA vs SmolLM2-135M, closed-book known/unknown labelling, BFCL subset, PKM-off (inference only). Build data pipelines on Colab into Drive | ~0 | 20–30 | planning numbers replaced by measured tok/s and units/hour |
| **1. Pilots** (Dec 2026–Jan 2027) | ~100M-token arms from V3: control ×2 seeds; loop package; attention package; data arm (synthetic-heavy web). Vision feasibility: stem + 2-D embeddings + SigLIP2 distillation, ~0.3B caption tokens with 30% text replay | ~0.8B | 110–130 | adopt a package only if it beats seed noise with no domain regression; **loop package must give R3 < R2**. Vision: VIG-global > 0 and CIDEr clearly above a text-only baseline, else reshape vision before Phase 4 |
| **2. Knowledge stable** (Jan–Feb 2027) | adopted packages, §4.1 mix, seq 4–8k; keep the pre-decay checkpoint | ~2.5B | ~340 | val_mean and benchmarks improve each 0.5B; no late plateau |
| **3. Long context** (Mar 2027) | §4.2 | ~1.8B | ~320 | NIAH-single ≥90% at 32k, multi-key reported, short-context regression ≤1–2%. **A decayed "V4-text" branch can ship here if vision is cut** |
| **4. Vision joint** (Apr–May 2027) | §4.3 | ~2.5–3B | 440–530 | POPE ≥70, text regression within tolerance. If TextVQA <10 after SFT: raise distillation weight, then take the fallback |
| **5. Anneal, SFT, release** (Jun 2027) | §4.4; Roost re-teach; GGUF export; C# parity at 32k; CPU prefill and decode benchmarks | ~0.6B + SFT | ~120 | V3 chat counters no worse; BFCL simple/parallel and When2Call improve; f16 parity passes |
| **Total** | | ~8.2–8.7B new (~13B cumulative) | **~1,350–1,470 (≈1,400)** | ~7 months |

**Vision fallback ladder** (pre-registered): (1) heavier distillation weight; (2) a tiny 5–15M conv
encoder (no published VLM result at this scale; speculative); (3) frozen SigLIP2-B + projector
(+~86M params, +55%; a ViT pass per image on CPU), which breaks both user constraints and is chosen
only knowingly.

**After V4:** keep the Phase 2 pre-decay checkpoint. Each further month adds ~1.5B stable tokens on
a G4, so going from ~13B to 20B cumulative would take roughly 4–5 more months (arithmetic), plus a
short anneal for each release.

---

## 6. Colab budget: G4 vs A100

### 6.1 Measured rates (V3)

| | A100-SXM4-40GB | G4 (RTX PRO 6000 Blackwell, 96 GB) |
|---|---|---|
| tok/s at seq 4096 | 17,885 (bench); ~18k without pauses; 16.3k with evals and Drive saves | 22–23.5k |
| units/hour | ~6.73 | ~10.05 |
| units per 1B tokens | 104–115 | 119–127 (arithmetic) |
| hours per 1B tokens | ~15.4–17.0 | ~11.8–12.6 |
| tokens per 200 units | ~1.74–1.92B | ~1.57–1.68B (≈1.48B at the plan's 135 units/1B) |
| memory | 40 GB; lighter-than-every-block checkpointing OOMs | 96 GB; lighter checkpointing untested |
| availability | "No A100 was free the next day" once in V3 | used in V3 step 4 when no A100 was free |

### 6.2 The trade-off

- **The G4 buys wall-clock, not tokens.** Per token it costs 13–21% more than the A100. The same
  ~8.5B-token plan on A100 would cost roughly **1,150–1,350 units (~6 months)** instead of ~1,400
  (~7 months) on G4. Estimate, not measured.
- **The G4's case:** ~20–30% fewer hours per token (11.8–12.6 h vs 15.4–17.0 h per 1B), so fewer sessions, fewer Drive-permission
  clicks per new runtime, and less exposure to disconnects (one cost ~11 hours in V3). Its 96 GB may
  allow lighter checkpointing at 4k (more tok/s per unit) and comfortable 32k–image-token training.
  None of that is measured.
- **Phase 0 decides with data:** it measures tok/s, units/hour and peak memory on the G4 at
  4k/16k/32k with and without partial checkpointing. An optional ~5-unit A100 run at 32k would give
  the same row for the A100. If the G4 with lighter checkpointing reaches ≤115 units/1B, it is
  cheaper per token as well as faster; if not, the user can keep the G4 for speed or switch bulk
  phases (2 and 4) to A100 for ~15% more tokens.

### 6.3 Monthly fit

Google AI Pro grants 200 units/month; per the user the balance resets to full each month. The last
recorded balance was ~36 units after V3 step 4 (2026-11-04, before step 5's ~7); the next refill was
expected ~2026-12-16 (HANDOFF). **Check the balance before Phase 0.** The phase estimates already
include eval and Drive-save overhead (135 vs 125 units/1B), but not reruns; V3 kept a ~25-unit
reserve, and a similar reserve would stretch the schedule by a few weeks.

### 6.4 FLOPs (for scale)

Forward cost per token ≈ (10 + 10R) × ~10.46M FLOPs per block + ~63M for the tied LM head: ~377M
at R=2, ~419M at mean R 2.4. Training ≈ 3× forward ≈ 1.26 GFLOP/token, so ~8B new tokens ≈ **1.0e19
FLOPs**, excluding attention-score FLOPs and checkpoint recomputation. At 32k, attention-score
FLOPs add ~42M per attention execution per token (~7.8 executions at mean R), comparable to the
rest of the forward pass, which is why Phase 3 carries contingency. Arithmetic, not measured.

---

## 7. Evaluation suite

All evals run on Colab. Text scores are compared at a matched `--seq` (docs/10 rule).

| group | evals | when |
|---|---|---|
| text core | val_mean and per-domain val (data_5b val + new `val_q*` shards); two-hop; 3-digit arithmetic; distinct-4grams; verbatim copy (**memorization; lower is better**) | every phase |
| text benchmarks | HellaSwag, ARC, PIQA vs SmolLM2-135M; closed-book QA (TriviaQA/NQ-open/PopQA-style) with known/unknown labels | Phase 0 baseline, then each phase |
| looping | `loop_gain` probe and math/reasoning/multi-hop at R=1,2,3,4; per-modality loop gain | Phase 0, 1, 2, 5 |
| synthetic probes | MQAR, multi-hop, copy at controlled distances (judge ablations here, not on benchmark noise) | Phase 1 arms, then each phase |
| long context | passkey; RULER-style NIAH single/multi-key/multi-value and variable tracking at 4k–64k; BABILong qa1–qa3 at 4k–32k; copy/two-hop at 0.5k–64k; per-position loss on held-out books/repos (diagnostic only); short-context regression | Phase 0 (1k–4k), Phase 3, Phase 5 after SFT |
| vision (pretraining) | VIG-global and VIG-layout on held-out caption and document sets every ~0.5B tokens; COCO Karpathy CIDEr | Phase 1, 4 |
| vision (post-SFT) | POPE, VQAv2 subset, GQA, TextVQA, ChartQA, DocVQA-val, AI2D, OCRBench; held-out Kestrel chat-with-image prompts. MMMU is near chance at this size | Phase 5 |
| tool use | BFCL simple, multiple and parallel AST; When2Call; JSON validity rate with and without constrained decoding | Phase 0 subset, Phase 5 |
| chat | `scripts/eval_chat.py` counters (greeting refusals, facts, echoes, XSTest, harmful refused, fake output comments, recovery) at temp 0.5, top-p 0.9, top-k 30 | Phase 5 |
| Roost | self-facts recall and chat Q&A; regression on the frozen suite; 50-fact benchmark (one fact per row) | Phase 5 |
| engine | f32/f16/q8_0 parity vs PyTorch at 4k and 32k, at R=1–4, text and image inputs; decode tok/s at R=1–4; prefill time and memory at 4k/32k/128k; KV memory | Phase 5 (and a Phase 0 smoke test of any kernel change) |

RULER, HELMET and BABILong were named in the notes but their papers were not read; the long-context
suite follows `long_context.md` §Q4.

---

## 8. C# engine, GGUF and Studio changes

**Kestrel.Engine**
- Loop: Damp Gate per pass, re-injection of the entry output, loop-index embeddings, R up to 4,
  per-pass KV caches (and a last-pass-KV option behind a flag).
- Attention: NoPE with log-length scaling (identical formula to PyTorch), head-wise output gate,
  value residual, Canon conv caches on attention and MLP inputs (new per-site conv state for decode).
- Long context: chunked prefill (2–4k chunks), optional q8 KV, sliding-window GLA for >32k.
- Vision: image preprocessor (resize, tiling, global thumbnail), the 2-conv stem, 2-D embeddings,
  `<img>`/`<row_end>`/`</img>` layout, span-aware bidirectional mask in attention prefill.
- Tools: constrained JSON decoding inside `<tool_call>`; tool-turn handling.
- Parity harness extended to 32k, R=1–4 and image inputs; f16 gate as in V3.

**GGUF** (`scripts/export_gguf.py`): new tensors (gates, re-injection scales, loop embeddings,
output gates, value-residual λ, Canon convs, stem convs, position tables) and metadata keys (NoPE
flag, log-scale parameters, R_max, image token ids, tool token ids, patch size). The `kestrel` arch
tag stays custom; llama.cpp / LM Studio / Ollama still will not load it.

**Tokenizer:** add the 3 image and 4 tool special tokens; C# tokenizer re-checked against Hugging
Face (V3: 319/319).

**Sessions:** the `.kses` session file must hold the new conv caches and per-pass state for R up to 4.

**Kestrel Studio:** image input (paste/drop), tool-call display and an opt-in tool runner, thinking
depth R=1–4, a context-length setting up to 32k, prefill progress for long inputs, label "V4". Older
saved settings get the new defaults once (the V3 pattern).

---

## 9. Roost implications

- **Any change to PKM or looping re-opens Roost.** V3 had to re-teach the self-facts after step 4
  (~7 units). V4 changes the loop (gates, re-injection, R_max 4) and keeps training the PKM values,
  so Phase 5 re-teaches the self-facts and re-runs the gate (recall ≥60%, regression ≤2%).
- **Slot capture across loops:** docs/12 fixed a bug where only the last loop's slot reads were
  captured; capture must record every call at the new `r_max` = 4.
- **Fact steps at R=2** (V2 recipe) should be re-checked against the new R distribution.
- **Episodic store** embeddings come from Kestrel's own hidden states, so V4 changes them; the store
  must be re-embedded on upgrade.
- **Image tokens and PKM:** if PKM lookups are masked for image tokens (Phase 1 ablation), Roost
  stays text-only. If not, image tokens can activate slots, and slot selection must exclude them.
- **Option to shrink PKM** (§2.2) would change slot counts and invalidate V3's stored slots.
- **Still open from V2/V3:** the 50-fact benchmark (40% vs 60% gate) and chat-question recall
  (V3 self-facts chat Q&A 71.4%).

---

## 10. Risks

| risk | effect | mitigation |
|---|---|---|
| G4 throughput at 16k–32k or with image tokens worse than assumed | every budget scales with it | Phase 0 measures; 30% contingency in Phases 3–4 |
| loop package does not make R a quality dial at 157M on a GLA core | no reasoning gain from looping | Phase 1 gate (R3 < R2); stop adding loop features if it fails |
| NoPE conversion of pretrained RoPE layers does not adapt in ~0.2–1B tokens | long-context gate fails | RoPE-ABF arm in the Phase 3 A/B |
| encoder-free vision learns almost no layout at ~1e19 FLOPs | weak or useless image answers | captioning/VQA target only; distillation; fallback ladder; ship V4-text after Phase 3 |
| image training regresses text | V4 worse than V3 at text | ≥40% text; text evals after every 0.5B; gate on regression |
| more tokens do not move chat facts (as in V3 step 4) | knowledge goal missed | calibrated refusals + tool-backed retrieval; closed-book QA each phase |
| late plateau at d=640 (Pythia-style) | returns from overtraining stop | watch the loss slope through Phase 2 |
| ablation differences lost in benchmark noise | wrong adopt/reject decisions | seed-controlled control ×2; judge on synthetic probes |
| CPU prefill at 32k–128k too slow | long context unusable in Studio | chunked prefill; measure in Phase 5; advertise only measured lengths |
| dataset licenses (Nemotron-CC-v2 gated; Ultra-FineWeb and vision sets unchecked); Stack-Edu download | substitutions | check cards before Phase 2; OpenCoder/StarCoderData fallback |
| Colab friction: Drive permission popup per runtime, disconnects (~11 h lost once in V3) | lost wall-clock | checkpoint often; the user clicks the popup |
| ~7 months is long | priorities may change | text-only release point after Phase 3; every phase ends with a usable checkpoint |

---

## 11. Open uncertainties and decisions

**Uncertainties** (from the report; resolved by the phase shown):

| uncertainty | resolved by |
|---|---|
| G4 tok/s at 16k–32k and with image tokens; whether 96 GB allows lighter checkpointing | Phase 0 |
| whether FLA kernels can replace the Python GLA chunk loop with exact parity | Phase 0 trial |
| whether gates and re-injection turn R into a quality dial at 157M on a GLA core (no study below ~1B on GLA with PKM) | Phase 1 loop arm |
| whether NoPE conversion adapts within ~0.2–1B tokens at 157M (no study at this scale) | Phase 3 A/B |
| whether encoder-free vision at ~1e19 FLOPs learns useful layout, and whether SigLIP2 distillation helps at 157M | Phase 1 pilot, Phase 4 gates |
| how image tokens interact with PKM and looping (no sources) | Phase 1 ablation; per-modality loop gain |
| how much PKM contributes at all (never ablated) | Phase 0 gate-off test |
| whether more tokens move chat facts | closed-book QA each phase |
| late-plateau risk at d=640 for this architecture | Phase 2 loss slope |
| dataset licensing; Stack-Edu practicality | before Phase 2 |
| GLM-5.4's 128-token pass-2 window reading; when its weights open | not on the critical path |

**Decisions needed from the user before go:**
1. Go for Phase 0 (20–30 units) and the balance check.
2. Whether to revisit README ground rule 1 ("no custom kernels") for the FLA kernel trial. It is
   the only route to more tokens per unit rather than faster spending.
3. Whether ~159.5M counts as "~157M", or the exact-157.2M PKM trim (§2.2) is wanted.
4. Whether vision stays in V4 as a gated branch with a text-only release point after Phase 3.
5. G4 for every phase, or A100 for the bulk phases if Phase 0 shows the G4 is still dearer per token.
