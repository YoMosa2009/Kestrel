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
>
> **User decisions (2026-12-07):**
> - V4 trains **entirely on the 249 Colab units available now, on a G4** (§5, §6).
> - **~159.5M parameters is accepted** (§2.2).
> - **Custom kernels are used only if they show an actual benefit**, under the criteria in §5.1.
> - **Vision is dropped from V4.** V4 ships text-only. A ~3-unit vision smoke test in Phase 1 checks
>   whether the encoder-free design learns anything on this backbone, and vision training moves to
>   V4.x (§12). The freed units go to long context.
> - **Size:** with vision gone, V4 is **~157.3M** parameters (+0.1M over V3). The earlier ~159.5M
>   was accepted, so this is within the decision.

## In plain terms

**V4 keeps Kestrel-Nano at V3's size (~157.3M, +0.1M) and makes it better at three things:**
- thinking harder per token (the looped core);
- reading long inputs (16k reliable, trained to 32k);
- using tools.

It does this mostly with **more and better training data at longer sequence lengths**, plus a few
cheap architecture changes that together add about 0.1M parameters. Vision (one shared model, no
separate vision tower) is deferred to V4.x. V4 only runs a small smoke test of it.

**What not to expect.** V4 will still hallucinate facts: knowledge at this size is capped near
~2 bits per parameter, and V3's lower val loss did not move chat facts. It will not take image
input. It will not do multi-turn agent work.

**Cost.** V4 fits in the **249 Colab units available now, all on a G4**: about 25 G4-hours for
~1.5B new tokens (~6.1B cumulative).

- **Scale:** that is about one-sixth of the ~1,400-unit plan the research proposed. V4 gets every
  architecture change but only a first slice of the extra data.
- **Knowledge:** expect gains on the order of V3 step 4, which used 1.49B tokens.
- **Context:** 16k reliably; 32k is a stretch. Long context gets the units freed by dropping vision
  (0.42B tokens).
- **Vision:** not in V4. A ~3-unit smoke test informs V4.x.
- **The larger data plan** continues as V4.x (§12).

---

## 1. Goals and constraints

| goal | V4 target (hypothesis, to be gated) | why this target |
|---|---|---|
| reasoning per token | the looped core becomes a quality dial: R=3 beats R=2, R=4 does not collapse | V3's R=3 never beat R=2 |
| long context | NIAH-single ≥90% at 16k; 32k and multi-key reported; short-context regression ≤1–2% | no retrieval eval exists today; 4k via PI only; 0.42B long tokens is ~85% of the literature's 0.5B lower bound |
| vision | **not in V4.** Phase 1 smoke test only: distillation loss falls and VIG-global > 0 within ~20M tokens | 0.13B multimodal tokens would be ~1/8 of the ~1B where encoder-free models learned general image content; deferred to V4.x |
| tools and code | one `<tool_call>` format, parallel calls, abstention, code-exec tool; BFCL simple/parallel AST and When2Call improve | 1–1.5B models score only 15–36% on multi-turn BFCL |
| knowledge | ~6.1B cumulative tokens (~39 per parameter), ~1.4B new on quality data; calibrated refusals | V3 is at ~30 tokens/param |

**Hard constraints** (user):
- Size: about V3's (~159.5M was accepted; V4 is ~157.3M).
- Vision: when it comes (V4.x), one densely shared model for text and images. Not in V4.
- Inference: on CPU in the C# engine.
- Compute: Colab only. **The whole of V4 is trained within the 249 units available now, on a G4.**
- Runtime: none is started until the user says so.

---

## 2. Target spec

| | V3 (released 2026-11-04, measured) | V4 (proposed) |
|---|---|---|
| params | 157.2M | **~157.3M** (+105,714, +0.07%) |
| blocks | 5 entry + 10 core × R + 5 exit | same |
| mixers | 15 NoPE GLA + 5 RoPE GQA (PI ×4, QK-RMSNorm) | 15 NoPE GLA + 5 **NoPE** GQA with **log-length logit scale** (RoPE-ABF kept as A/B arm); QK-norm on/off decided by pilot |
| loop | R ∈ {1,2,3}, p = (.25,.5,.25), no gate, no re-injection | R ∈ {1,2,3,4}, p ≈ (.20,.45,.25,.10); **Damp Gate**, **re-injection**, **loop-index embedding** |
| attention extras | none | head-wise **output gate**, **value residual**, **Canon convs** on attention and MLP inputs |
| memory | 2 PKM sites, 16,384 slots each | unchanged (size change is an option, §2.2) |
| vocab | 49,152 tied byte-level BPE | 49,152 + 4 tool tokens = 49,156 (≤65,536 uint16 limit); the 3 image tokens exist only in the smoke run |
| context | 4,096 | trained to **32,768**; advertised only at lengths that pass NIAH (target 16k); 64k–128k only via SWLA + log scaling if multi-key NIAH holds |
| vision | none | none shipped. Phase 1 smoke test of the encoder-free 2-conv stem (§3.4), not exported |
| tokens | 4.76B | ~6.1B cumulative: ~1.4B new in the final model (0.80B knowledge/code, 0.42B long context, 0.08B decay+SFT, plus the adopted pilot arm) |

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
| 8 | Tool tokens (design choice: `<tool_call>`, `</tool_call>`, `<tool_result>`, `</tool_result>`) | 4 × 640 | 2,560 |
| | **Total added (shipped)** | | **105,714 (≈0.11M, +0.07%) → ~157.3M** |

Subtotals: loop 7,044; attention retrofits 96,110; tool tokens 2,560.

**Smoke test only, not exported:** the vision stem would add 2,215,040 parameters in V4.x. That is
conv1 492,160 + conv2 1,639,040 + 2-D position tables 81,920 + `<img>`/`</img>`/`<row_end>` rows
1,920. With it, the total would be the earlier ~159.5M.

**Not counted** (training only, never exported): the distillation head and the frozen SigLIP2-B
teacher used in the smoke test.

### 2.2 Variants and the size rule

- **Vector Damp Gate** (640→640 per pass, as GLM-5.4's ⊙ implies) instead of scalar: +410,240 if
  shared across passes, +1,640,960 if one per pass. Run only if the Phase 1 scalar gate shows gain.
- **Exactly 157.2M**: shrinking each PKM site from 128² to 121² slots saves 2 × 1,743 × 640 =
  2,231,040 parameters, close to the 2.32M added. **Not recommended by default:** it breaks the warm
  start of the PKM tables, re-opens Roost tuning, and PKM's contribution has never been measured
  (Phase 0 measures it). **Decided (user, 2026-12-07): ~159.5M is fine; no PKM trim.** With
  vision dropped, V4 is ~157.3M anyway.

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

- **R sampling:** per forward call (already per micro-batch), R ∈ {1,2,3,4} with p ≈ (0.20, 0.45,
  0.25, 0.10), mean 2.25. This is trimmed from the research's mean 2.4 to fit the 249-unit budget.
  Full backprop through all passes (truncation lowers φ to 0.38).
- **Block FLOPs:** 32.5 block executions per token at mean R vs 30 at V3's mean 2 (+8%).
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

### 3.4 Vision stem (V4: Phase 1 smoke test only; training is V4.x)

**In V4 this stem is trained only in the ~20M-token Phase 1 smoke run and is not exported.** The
design below is the V4.x design that the smoke test checks.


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

## 4. Data mix and token budgets (sized to the 249-unit budget)

Starting mixes are adapted from SmolLM2, Nemotron-CC, ProLong and LFM2-VL at larger scale. None is
Kestrel-validated. Warm start: V3 base `runs/pretrain_v3/ckpt.pt` (4.76B tokens; whether a
pre-decay V3 checkpoint exists is unchecked). Every budget below is sized to the **249 units on a
G4** decided on 2026-12-07 (§5). The larger budgets the research proposed are kept in §12 as the
post-V4 continuation. At these sizes every source is seen well under one epoch, so use the
highest-quality tier each source offers.

### 4.1 Phase 2 knowledge, code and tools (~0.80B tokens, seq 4,096)

| source | share | tokens |
|---|---|---|
| edu web: FineWeb-Edu (top score tiers) + DCLM (60/40) and/or Ultra-FineWeb | 35% | ~0.28B |
| synthetic QA / rephrased web: Nemotron-CC HQ synthetic, Ultra-FineWeb-L3 | 15% | ~0.12B |
| Cosmopedia v2 | 8% | ~0.06B |
| code: Stack-Edu (Python ~half), Python-Edu; OpenCoder/StarCoderData Python if Stack-Edu download is impractical | 25% | ~0.20B |
| math: FineMath-4+ | 8% | ~0.06B |
| Wikipedia | 5% | ~0.04B |
| replay of V1/V3 mix | 4% | ~0.03B |

### 4.2 Vision smoke-test data (inside Phase 1, ~20M tokens)

- ~70% dense captions (including OCR-heavy captions) and ~30% text replay. Images are at 384² and
  144 tokens each, about 70k images.
- SigLIP2-B/16 teacher features for those images are precomputed once and cached on Drive. That is
  well under 1 unit (estimate).
- Full vision data (captions, FineVision QA, interleaved; ~1B multimodal tokens) is V4.x (§12).
  Check the dataset licenses then.

### 4.3 Phase 3 long context (~0.42B tokens)

| stage | tokens | seq | mix |
|---|---|---|---|
| NoPE+log-scale vs RoPE-ABF A/B (2 arms) | 2 × ~0.025B | 8,192 | as below |
| 16k | ~0.24B | 16,384 | ~60% long (per-repo concatenated code, books, long web/arXiv), ~38% short quality (§4.1 mix), ~2% synthetic recall (MQAR, key-value, copy at 1k–seq) |
| 32k | ~0.13B | 32,768 | same, with a larger share of ≥32k documents |

- Mask attention across document boundaries and reset GLA state at each boundary.
- **Expectation:** 0.42B tokens is ~85% of the 0.5B lower bound of the range the literature used
  (0.5–5B: Fu et al. at 7B; Liu, He & Qiu used 5B at 376M–1B). Target **16k reliably**; report
  32k, but do not claim it.

### 4.4 Phase 4 decay (~0.05B tokens) and SFT (~0.03B tokens)

| decay source | share |
|---|---|
| FineWeb-Edu ≥4 and Ultra-FineWeb-L3 QA | 30% |
| Stack-Edu Python, OpenCoder annealing corpus | 25% |
| Cosmopedia v2 + Wikipedia | 15% |
| instruction format in the chat template: smol-smoltalk subset, tool calls in the one format, When2Call, code-exec traces (tool turns masked) | 15% |
| FineMath-4+ | 10% |
| replay | 5% |

**SFT:**
- Start from V3's SFT mix, with its fixes.
- Add R-Tuning-style calibrated refusals built from V4-base's own closed-book errors.
- Remove SFT facts the base model cannot answer.
- Add tool and code-exec traces.
- Completion-only loss. Little chain-of-thought data. Short-instruction SFT only.
- No UltraFeedback DPO and no RL stage: there is no budget for one.

---

## 5. Phased plan with go/no-go gates (249 units, all on a G4)

**Budget decision (user, 2026-12-07):** V4 is trained **entirely on the 249 compute units
available now, on a G4**. At ~10.05 units/hour that is **~24.8 G4-hours**.

How the estimates are built:
- **4k cost:** ~135 units per 1B tokens at seq 4k, including evals and Drive saves.
- **Long-context contingency** (throughput unmeasured): ×1.35 at 16k and ×1.6 at 32k.
- **Phase 0 replaces all of these with measured rates.** If a measured rate is worse than assumed,
  the token budgets shrink in proportion; the unit budgets do not grow.
- **Go rule:** each phase starts only after the user says go.

| phase | work | new tokens | G4 units (est.) | gate to continue |
|---|---|---|---|---|
| **0. Measure** (~0.8 h) | G4 matrix: tok/s, units/hour and peak memory at seq 4k/16k/32k, with every-block vs partial checkpointing. FLA kernel trial (§5.1). V3 baselines: passkey/NIAH/MQAR at 1k–4k, loop sweep R=1–4, HellaSwag/ARC/PIQA, closed-book known/unknown labelling, BFCL subset, PKM-off (inference only) | 0 | 8 | measured rates replace the estimates; re-cut this table if 4k costs >145 units/1B |
| **Data prep** | download and tokenize on a CPU runtime into Drive; small SigLIP2-B feature cache for the smoke test | 0 | 4 | shards and FILES.json complete |
| **1. Smoke pilot** | 2 arms × ~75M tokens at 4k, both from V3: (a) control, (b) the full retrofit package (§3.1 loop + §3.3 attention, all initialised to V3's function). Plus a ~20M-token **vision smoke run** (~3 units) branched from arm (b): stem + 2-D embeddings + distillation; not carried forward | ~0.17B | 24 | **adopt the package** if val_mean is within +0.3% of control, it is better on the synthetic probes, and R3 < R2 on `loop_gain`; otherwise drop the pieces that diverge. **Vision smoke** (informs V4.x only): distillation loss falls, VIG-global > 0, captions beat a text-only baseline |
| **2. Knowledge, code, tools** | §4.1 at 4k; keep the pre-decay checkpoint | ~0.80B | 108 | val_mean improves at each 0.2B; no per-domain regression |
| **3. Long context** | §4.3 | ~0.42B | 80 | NIAH-single ≥90% at 16k; 32k reported; short-context regression ≤1–2% |
| **4. Decay, SFT, release** | §4.4; Roost re-teach; GGUF export; C# parity; CPU prefill/decode benchmarks | ~0.08B | 11 | V3 chat counters no worse; BFCL simple/parallel and When2Call improve; f16 parity passes |
| **Evals** | phase-end evals beyond the inline ones (§7) | — | 6 | |
| **Reserve** | reruns, disconnects (one cost ~11 h in V3) | — | 8 | |
| **Total** | | **~1.47B new** (~1.4B in the final model; **~6.1B cumulative**) | **249** | ~25 G4-hours |

**What the 249-unit cap means:**
- **Knowledge:** ~1.4B new tokens is about the size of V3 step 4 (1.49B tokens). That step lowered
  val_mean by 2.3% but left chat fact accuracy at 48.3%. Expect gains of that order from data. Any
  larger change must come from the retrofits, the code/math/tool share, and the SFT fixes.
- **Pilots:** one combined package against one control, with no second seed. Individual retrofits
  cannot be attributed, and small differences sit inside seed noise. Decisions lean on the
  synthetic probes.
- **Long context** is trained just below its literature budget (§4.3), so it is gated and
  advertised only at the length that passes.
- **Vision** is out of V4. Its ~21 units (the 20-unit vision phase plus ~1 unit of feature precompute) moved to
  long context: 0.30B → 0.42B.
- **Loop compute:** R ∈ {1,2,3,4} with p ≈ (0.20, 0.45, 0.25, 0.10) (mean 2.25). That is 32.5 block
  executions per token vs 30 for V3 (+8%), which is cheaper than the research's p (mean 2.4, +13%).

The vision fallback ladder moved to §12 with vision.

### 5.1 Custom kernels: adopt only with a measured benefit (user decision, 2026-12-07)

README ground rule 1 says "no custom kernels". The user's ruling: use faster kernels **only if they
have an actual benefit**. Phase 0 runs a ~2-unit trial of the open-source flash-linear-attention
(Triton) GLA kernels against the current PyTorch chunk loop. They are **adopted only if all four
conditions hold**:

1. **Speed:** ≥10% more tokens per unit, end to end on the G4, at 4k and at 16k.
2. **Training match:** from the same checkpoint and seed, the loss over 200 steps stays within 0.5%
   of the PyTorch path.
3. **Forward parity:** f32 max|Δlogit| ≤1e-3 vs the PyTorch path at 4k and 16k.
4. **No engine change:** the C# engine and GGUF format are unaffected (training-only kernels).

**Break-even:** 10% of the ~190 training units is ~19 units, or ~0.14B tokens, against a ~2-unit
trial. If any condition fails, V4 trains on the current PyTorch path and the rule stands. If the
kernels are adopted, README ground rule 1 gets a dated exception that names them.

---

## 6. Colab budget: G4

### 6.1 Measured rates (V3)

| | A100-SXM4-40GB | G4 (RTX PRO 6000 Blackwell, 96 GB) |
|---|---|---|
| tok/s at seq 4096 | 17,885 (bench); ~18k without pauses; 16.3k with evals and Drive saves | 22–23.5k |
| units/hour | ~6.73 | ~10.05 |
| units per 1B tokens | 104–115 | 119–127 (arithmetic) |
| hours per 1B tokens | ~15.4–17.0 | ~11.8–12.6 |
| memory | 40 GB; lighter-than-every-block checkpointing OOMs | 96 GB; lighter checkpointing untested |

### 6.2 The decision and its cost

- **Decided (user, 2026-12-07): every V4 phase runs on the G4, within 249 units.**
- **Cost of the choice:** by the estimates above, the G4 costs 13–21% more per token than an A100.
  At these estimates, the same 249 units on an A100 would buy roughly 1.6–1.75B new tokens instead of
  ~1.48B. Recorded, not reopened.
- **The lever that can close most of the gap:** with 96 GB, the G4 may train with lighter gradient
  checkpointing than the A100 allowed. If that lifts 4k throughput enough to reach ≤115 units/1B,
  the G4 is cheaper per token as well as faster. Phase 0 measures this first.
- **The other lever:** the kernel trial (§5.1).

### 6.3 Budget fit

- **Units:** 249 available now (user, 2026-12-07). V4 must fit entirely inside them.
- **Wall-clock:** ~25 G4-hours across ~4–6 sessions, plus CPU-runtime data prep.
- **Check the balance in Colab** (command palette → "View resources") before Phase 0.
- **Runtime rules:**
  - Start a runtime only on the user's say-so.
  - "Disconnect and delete runtime" at the end of every job.
  - The user grants the Drive permission popup by hand on each new runtime.

### 6.4 FLOPs (for scale)

- **Forward cost per token** ≈ (10 + 10R) × ~10.46M FLOPs per block + ~63M for the tied LM head.
  That is ~403M at mean R 2.25.
- **Training** ≈ 3× forward ≈ 1.21 GFLOP/token. So ~1.47B new tokens ≈ **1.8e18 FLOPs**, excluding
  attention-score FLOPs and checkpoint recomputation.
- **At 32k**, attention-score FLOPs add ~42M per attention execution per token. That is comparable
  to the rest of the forward pass, which is why the 32k stage carries ×1.6 contingency.
- Arithmetic, not measured.

---

## 7. Evaluation suite

All evals run on Colab. Text scores are compared at a matched `--seq` (docs/10 rule).

| group | evals | when |
|---|---|---|
| text core | val_mean and per-domain val (data_5b val + new `val_q*` shards); two-hop; 3-digit arithmetic; distinct-4grams; verbatim copy (**memorization; lower is better**) | every phase |
| text benchmarks | HellaSwag, ARC, PIQA vs SmolLM2-135M; closed-book QA (TriviaQA/NQ-open/PopQA-style) with known/unknown labels | Phase 0 baseline, then each phase |
| looping | `loop_gain` probe and math/reasoning/multi-hop at R=1,2,3,4 | Phase 0, 1, 2, 4 |
| synthetic probes | MQAR, multi-hop, copy at controlled distances (judge ablations here, not on benchmark noise) | Phase 1 arms, then each phase |
| long context | passkey; RULER-style NIAH single/multi-key/multi-value and variable tracking at 4k–64k; BABILong qa1–qa3 at 4k–32k; copy/two-hop at 0.5k–64k; per-position loss on held-out books/repos (diagnostic only); short-context regression | Phase 0 (1k–4k), Phase 3, Phase 4 after SFT |
| vision smoke | distillation loss; VIG-global and VIG-layout on held-out caption sets; COCO Karpathy CIDEr vs a text-only baseline | Phase 1 only |
| vision (V4.x) | POPE, VQAv2 subset, GQA, TextVQA, ChartQA, DocVQA-val, AI2D, OCRBench; held-out chat-with-image prompts. MMMU is near chance at this size | V4.x |
| tool use | BFCL simple, multiple and parallel AST; When2Call; JSON validity rate with and without constrained decoding | Phase 0 subset, Phase 4 |
| chat | `scripts/eval_chat.py` counters (greeting refusals, facts, echoes, XSTest, harmful refused, fake output comments, recovery) at temp 0.5, top-p 0.9, top-k 30 | Phase 4 |
| Roost | self-facts recall and chat Q&A; regression on the frozen suite; 50-fact benchmark (one fact per row) | Phase 4 |
| engine | f32/f16/q8_0 parity vs PyTorch at 4k and 32k, at R=1–4; decode tok/s at R=1–4; prefill time and memory at 4k/32k/128k; KV memory | Phase 4 (and a Phase 0 smoke test of any kernel change) |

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
- Vision: **none in V4** (image preprocessor, stem, 2-D embeddings and span masks come with V4.x).
- Tools: constrained JSON decoding inside `<tool_call>`; tool-turn handling.
- Parity harness extended to 32k and R=1–4; f16 gate as in V3.

**GGUF** (`scripts/export_gguf.py`): new tensors (gates, re-injection scales, loop embeddings,
output gates, value-residual λ, Canon convs) and metadata keys (NoPE flag, log-scale parameters,
R_max, tool token ids). The `kestrel` arch
tag stays custom; llama.cpp / LM Studio / Ollama still will not load it.

**Tokenizer:** add the 4 tool special tokens; C# tokenizer re-checked against Hugging
Face (V3: 319/319).

**Sessions:** the `.kses` session file must hold the new conv caches and per-pass state for R up to 4.

**Kestrel Studio:** tool-call display and an opt-in tool runner, thinking
depth R=1–4, a context-length setting up to 32k, prefill progress for long inputs, label "V4". Older
saved settings get the new defaults once (the V3 pattern).

---

## 9. Roost implications

- **Any change to PKM or looping re-opens Roost.** V3 had to re-teach the self-facts after step 4
  (~7 units). V4 changes the loop (gates, re-injection, R_max 4) and keeps training the PKM values,
  so Phase 4 re-teaches the self-facts and re-runs the gate (recall ≥60%, regression ≤2%).
- **Slot capture across loops:** docs/12 fixed a bug where only the last loop's slot reads were
  captured; capture must record every call at the new `r_max` = 4.
- **Fact steps at R=2** (V2 recipe) should be re-checked against the new R distribution.
- **Episodic store** embeddings come from Kestrel's own hidden states, so V4 changes them; the store
  must be re-embedded on upgrade.
- **Image tokens and PKM:** a V4.x question; V4 stays text-only.
- **Option to shrink PKM** (§2.2) would change slot counts and invalidate V3's stored slots.
- **Still open from V2/V3:** the 50-fact benchmark (40% vs 60% gate) and chat-question recall
  (V3 self-facts chat Q&A 71.4%).

---

## 10. Risks

| risk | effect | mitigation |
|---|---|---|
| G4 throughput at 16k–32k worse than assumed | token budgets shrink (units are capped at 249) | Phase 0 measures; ×1.35/×1.6 contingency; re-cut §5 after Phase 0 |
| the 249-unit cap is overrun by reruns or disconnects | a phase is cut short | 8-unit reserve; checkpoint often; the 32k stage is the first cut |
| loop package does not make R a quality dial at 157M on a GLA core | no reasoning gain from looping | Phase 1 gate (R3 < R2); stop adding loop features if it fails |
| NoPE conversion of pretrained RoPE layers does not adapt in ~0.4B tokens | long-context gate fails | RoPE-ABF arm in the Phase 3 A/B |
| the vision smoke test shows no learning (VIG-global ≈ 0) | the V4.x vision design is in doubt | reshape the V4.x design (heavier distillation, tiny encoder) before spending ~150 units on it |
| ~1.4B new tokens do not move chat facts (as in V3 step 4, 1.49B) | knowledge goal missed | calibrated refusals + tool-backed retrieval; closed-book QA each phase; more data in V4.x (§12) |
| late plateau at d=640 (Pythia-style) | returns from overtraining stop | watch the loss slope through Phase 2 |
| ablation differences lost in benchmark noise (one control, one seed, one combined package) | wrong adopt/reject decisions | judge on synthetic probes; retrofits are initialised to V3's function, so a wrong "adopt" costs little |
| CPU prefill at 32k–128k too slow | long context unusable in Studio | chunked prefill; measure in Phase 4; advertise only measured lengths |
| dataset licenses (Nemotron-CC-v2 gated; Ultra-FineWeb and caption sets unchecked); Stack-Edu download | substitutions | check cards before Phase 2; OpenCoder/StarCoderData fallback |
| Colab friction: Drive permission popup per runtime, disconnects (~11 h lost once in V3) | lost wall-clock | checkpoint often; the user clicks the popup |
| long context trained just below its literature budget | 32k fails its gate | gated; advertise only what passes; more tokens in V4.x |

---

## 11. Open uncertainties and decisions

**Uncertainties** (from the report; resolved by the phase shown):

| uncertainty | resolved by |
|---|---|
| G4 tok/s at 16k–32k; whether 96 GB allows lighter checkpointing | Phase 0 |
| whether FLA kernels can replace the Python GLA chunk loop with exact parity | Phase 0 trial |
| whether gates and re-injection turn R into a quality dial at 157M on a GLA core (no study below ~1B on GLA with PKM) | Phase 1 loop arm |
| whether NoPE conversion adapts within ~0.4B tokens at 157M (no study at this scale) | Phase 3 A/B |
| whether the encoder-free stem learns anything on this GLA + looped backbone, and whether SigLIP2 distillation helps at 157M | Phase 1 smoke test (informs V4.x) |
| how image tokens interact with PKM and looping (no sources) | V4.x |
| how much PKM contributes at all (never ablated) | Phase 0 gate-off test |
| whether more tokens move chat facts | closed-book QA each phase |
| late-plateau risk at d=640 for this architecture | Phase 2 loss slope |
| dataset licensing; Stack-Edu practicality | before Phase 2 |
| GLM-5.4's 128-token pass-2 window reading; when its weights open | not on the critical path |

**Decided by the user (2026-12-07):**
1. V4 is trained entirely within the **249 units available now, on a G4** (§5, §6).
2. **~159.5M parameters is accepted**; no PKM trim (§2.2).
3. **Custom kernels only with a measured benefit**, under the four criteria in §5.1.
4. **No runtime is started until the user says so.**
5. **Vision is dropped from V4**, with a ~3-unit Phase 1 smoke test kept. The freed units go to long
   context, and vision training moves to V4.x.

**Still needed from the user:**
1. Go for Phase 0 (~8 units) and data prep (~5 units).
2. Each later phase's go, after the previous gate.

---

## 12. After V4: the continuation plan (V4.x)

The research's unconstrained plan stays the route to more knowledge. It is ~8.2–8.7B new tokens and
~1,400 G4 units (~1,150–1,350 on an A100), and it is kept in
[reports/Kestrel V4 research roadmap.md](../reports/Kestrel%20V4%20research%20roadmap.md).

- **Start point:** the Phase 2 pre-decay checkpoint, kept on Drive.
- **Rate:** each further 200-unit month adds ~1.5B stable tokens on a G4.
- **Release:** each V4.x release ends with a short decay + SFT (~10–15 units).
- **Order:**
  1. More knowledge/code data.
  2. A longer 32k–64k stage (toward the 0.5–5B range).
  3. **Vision** (moved here from V4):
     - **Budget:** ~1B multimodal tokens with ≥50% text, ≈ **~150 G4 units** (estimate), roughly
       one monthly refill.
     - **Design:** the §3.4 design, one shared model; the encoder-free stem adds 2.2M params
       (→ ~159.5M).
     - **Gate:** POPE ≥70, with text regression within tolerance.
     - **Fallback ladder** (pre-registered):
       1. Heavier distillation weight.
       2. A tiny 5–15M conv encoder. No published VLM result exists at this scale, so this is
          speculative.
       3. Frozen SigLIP2-B + projector: about +86M params (+55%) and a ViT pass per image on CPU.
          This breaks both user constraints and is chosen only knowingly.
     - **Precondition:** if the V4 smoke test showed no learning, reshape the design before
       spending.
