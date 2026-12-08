# Looped / Recurrent-Depth / Parameter-Shared Transformers for Kestrel V4 (survey 2018 - Dec 2026)

Notes compiled 2026-12-07. Verification levels used below:
- **[fetched]**: read on the primary page (arXiv abstract/HTML or official docs) in this session.
- **[recalled]**: from prior knowledge of the paper; the URL is the paper, but the specific number was NOT re-fetched this session. Re-check before quoting externally.
- **[search-only]**: title/claim seen only in a search-result listing; contents not verified.

Kestrel facts below come from the repo (`S:/AI Architecture/kestrel/config.py`, `model.py`, `train.py`, `HANDOFF.md`), read 2026-12-07.

## Q1. Does "GLM 5.4" exist, does it use a looped transformer ("thinks twice"), and is there a paper?

### Takeaway
Yes, the core claim checks out. GLM-5.4 exists. Z.ai announced it on 2026-11-23 as its "first Loop Transformer": 28 layers of the GLM-5 base run twice per token, adapted from the pretrained base by continued training. The "research paper" is a technical blog post (z.ai/blog/glm-5.4), mirrored on alphaXiv under a non-arXiv ID ("2611.glm-5"). I found no arXiv ID. No source used the phrase "thinks twice"; that is the user's paraphrase of "two iterations".

### Cited Findings
- Official Z.ai developer docs: GLM-5.4 loops "a group of 28 layers of the GLM-5 base model across two iterations", with each pass refining the previous pass's hidden states. It adds depth without adding parameters and was adapted from the pretrained base by continued training rather than pretrained looped from scratch. **[fetched]** — [Z.ai docs: GLM-5.4](https://docs.z.ai/guides/llm/glm-5.4)
- The docs name three modifications. **[fetched]** — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4)
  - **Gated progressive updates:** per-token gates control how much each iteration writes back to the residual stream, which keeps activation norms stable.
  - **Hybrid KV cache:** the second pass reuses the first pass's sparse KV selection plus a local sliding window, so the extra loop costs about one sliding window of cache, not a full-context cache.
  - **Sparse attention index reuse:** the second pass reuses the first pass's indexer output.
- Specs from the docs: 1M-token context, 128K max output, video/image/text/file input, text output. Available to GLM Coding Plan users and via API model code `glm-5.4`. **[fetched]** — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4)
- Scale: the docs refer to the base as "750B scale" and claim intelligence "comparable to 2T-3T parameter models". They give no exact parameter count. **[fetched]** — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4)
- Ablation in the docs: a **30B iso-parameter** model (same architecture as the 750B base, ~10% more training compute) gained most on math, scientific reasoning and long-context tasks. Average output length dropped 10-14% on benchmarks such as GPQA-Diamond and MMLU-Pro. The docs give no headline benchmark numbers. **[fetched]** — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4)
- alphaXiv hosts "GLM-5.4: Toward Generalized Coding with Our First Loop Transformer" (Z.ai), dated 23 Nov 2026. Its identifier is "2611.glm-5", which is not an arXiv ID. **[fetched]** — [alphaXiv page](https://www.alphaxiv.org/abs/2611.glm-5)
- Press coverage dated Nov 23, 2026 says Z.ai skipped popular benchmarks and compared against competitors directly. It also reports planned smaller models (1B, 4B, 30B) and that weights and API pricing were not yet released at writing. The article does not contain the phrase "thinks twice". **[fetched]** — [Wccftech, 2026-11-23](https://wccftech.com/z-ai-debuts-glm-5-4-with-a-novel-looped-transformer-architecture-skipping-ai-benchmarks-entirely/)
- Other coverage, not read: [technology.org, 2026-11-25](https://www.technology.org/2026/11/25/zhipu-glm-5-4-loop-transformer-vision-1m-context/), [TestingCatalog](https://www.testingcatalog.com/z-ai-launches-glm-5-4-its-first-loop-transformer-model/), [DataCamp explainer](https://www.datacamp.com/blog/glm-5-4). **[search-only]**
- Sources conflict on availability. The docs say API code `glm-5.4` exists; Wccftech says API pricing and weights were not yet released. Both may be true at different dates. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4); [Wccftech](https://wccftech.com/z-ai-debuts-glm-5-4-with-a-novel-looped-transformer-architecture-skipping-ai-benchmarks-entirely/)

### Inferences
- The GLM-5.4 recipe is the frontier-scale validation of three ideas from the 2025 literature: retrofitting loops into a pretrained model (McLeish et al. 2025), first-loop KV reuse plus a sliding window (ByteDance PLT, Oct 2025), and gated loop updates. Its design lines up closely with V4's goals (vision + long context + looping at fixed params).
- The 30B iso-param ablation is the most transferable evidence in the release: gains concentrate in math, science and long-context. It used only ~10% more training compute, which suggests a 2-loop retrofit is cheap relative to pretraining.
- The 1M-context hybrid KV design (loop 2 costs only a sliding window) is the most directly reusable idea for V4's longer-context goal.

### Gaps
- z.ai/blog/glm-5.4 returned no text to the fetcher. The total layer count (28 of how many?), gate formula, sliding-window size, continued-training token count and per-benchmark ablation numbers could not be extracted.
- No peer-reviewed or arXiv paper found. Treat claims as vendor claims.

## Q2. Key papers and their numbers (2018 - Dec 2026)

### Takeaway
The field moved through four phases:
- **2018-2023:** weight sharing (UT, ALBERT) and theory showing loops add expressivity.
- **2024-2025:** recipes that work at 1-4B scale: Huginn, Ouro, MoR, Relaxed Recursive, PLT, retrofitted recurrence.
- **2025:** tiny recursive reasoners (HRM, TRM) on puzzles.
- **2026:** scaling laws, stability, elastic depth, linear-attention loops, and the first frontier deployment (GLM-5.4).

### Cited Findings
**Foundations (2018-2023)**
- **Universal Transformer** (Dehghani et al., Jul 2018): one shared transformer block applied recurrently, with per-position ACT halting. **[recalled]** — [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
- **ACT** (Graves 2016) and **PonderNet** (Banino et al. 2021): learned halting. These are the antecedents of Ouro's exit gate. **[recalled]** — [arXiv:1603.08983](https://arxiv.org/abs/1603.08983); [arXiv:2107.05407](https://arxiv.org/abs/2107.05407)
- **ALBERT** (Lan et al., Sep 2019): all-layer parameter sharing. ALBERT-large has ~18M params vs BERT-large's 334M, at some quality cost. Sharing saves parameters, not FLOPs. **[recalled]** — [arXiv:1909.11942](https://arxiv.org/abs/1909.11942)
- **Looped Transformers as Programmable Computers** (Giannou et al., Jan 2023, ICML 2023): a constant-depth transformer run in a loop can emulate a simple instruction-set computer. This is a theory result on expressivity, not a training recipe. **[recalled]** — [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)
- **CoTFormer** (Mohtashami, Pagliardini, Jaggi, Oct 2023): repeated passes whose tokens can attend to earlier-pass representations, framed as implicit CoT, with adaptive per-token depth. **[recalled]** — [arXiv:2310.10845](https://arxiv.org/abs/2310.10845)

**2024**
- **Relaxed Recursive Transformers** (Bae et al., Oct 2024, ICLR 2025): **[recalled]** — [arXiv:2410.20672](https://arxiv.org/abs/2410.20672)
  - Converts pretrained LLMs (e.g., Gemma 2B to a ~1B recursive model) by tying layer blocks and adding depth-wise LoRA ("relaxation").
  - The recursive Gemma 1B beat similar-size vanilla models (TinyLlama 1.1B, Pythia 1B) and recovered most of Gemma 2B's quality.
  - Proposes continuous depth-wise batching with early exit for 2-3x throughput.
- **Coconut** (Hao et al., Meta, Dec 2024): feeds the last hidden state back as the next input embedding ("continuous thought"). It helps planning/search-like logic tasks (ProsQA) with fewer tokens, but trails CoT on GSM8K. **[recalled]** — [arXiv:2412.06769](https://arxiv.org/abs/2412.06769)

**2025**
- **Huginn-3.5B**, "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach" (Geiping et al., 7 Feb 2025). All details below **[fetched]** from [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) and [HTML v2](https://arxiv.org/html/2502.05171v2).
  - Scale: 3.5B params, 800B tokens. Gains continue up to a compute load equivalent to 50B params.
  - Layout: prelude 2 / core 4 / coda 2 layers, h=5280. At r=32 the effective depth is 132.
  - Input injection at every iteration: s_i = R(e, s_{i-1}). Concat + learned adapter works best at scale; plain addition works for smaller models.
  - Random initial state (truncated normal, variance 2/5).
  - Sandwich norm is "required" at scale. Training samples r from a log-normal Poisson with mean r̄=32 (σ=1/2) and backprops only the last k=8 iterations.
  - Two failed runs: one had hidden-state collapse; the other learned to ignore the recurrent state, so perplexity was identical at r=1 and r=32. Fixed with sandwich norm and peak LR lowered to 4e-5.
  - KV-cache sharing at inference: entry i mod k. On MTBench, budget 4 scored 5.86 vs 5.63 baseline.
  - Per-token exit when KL between successive steps < 5e-4: MTBench 5.56 vs 5.63.
  - ARC-E: 49.07 (r=4) to 69.91 (r=32). OpenBookQA: 26.8 (r=1) to 38.8 (r=32). GSM8K CoT at r=32: 34.8 flexible / 42.1 strict; r=1 scored 0.
  - The authors say the largest gains are on reasoning and that the model has less capacity to memorize facts.
- **Saunshi et al., "Reasoning with Latent Thoughts: On the Power of Looped Transformers"** (Feb 2025, ICLR 2025). **[recalled]** — [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)
  - A k-layer model looped L times nearly matches a kL-layer non-looped model on synthetic reasoning tasks.
  - Looped models show an inductive bias toward reasoning: worse perplexity than iso-FLOP non-looped models, but comparable or better on reasoning-heavy downstream tasks.
  - T loops can simulate T steps of CoT.
- **Hierarchical Reasoning Model (HRM)** (Wang et al., Sapient, Jun 2025): a 27M-param two-timescale recurrent model trained on ~1,000 examples, strong on Sudoku-Extreme, Maze-Hard and ARC-AGI. **[recalled]**; the 27M size and ~1k examples are confirmed by the TRM abstract **[fetched]**. — [arXiv:2506.21734](https://arxiv.org/abs/2506.21734)
- **Mixture-of-Recursions (MoR)** (Bae et al., 14 Jul 2025, revised Oct 2025). **[fetched]** at abstract level; per-table numbers not retrieved. — [arXiv:2507.10524](https://arxiv.org/abs/2507.10524)
  - A shared layer stack with lightweight routers assigns per-token recursion depth.
  - KV is cached only for tokens still active at a depth. A KV-sharing variant reuses first-recursion KV.
  - Studied at 135M-1.7B. At equal training FLOPs and smaller size, claims lower perplexity, better few-shot accuracy and higher throughput than vanilla and recursive baselines.
- **TRM, "Less is More: Recursive Reasoning with Tiny Networks"** (Jolicoeur-Martineau, 6 Oct 2025): 7M params, one 2-layer network. Scores 45% on ARC-AGI-1 and 8% on ARC-AGI-2, with "significantly higher generalization than HRM". **[fetched]** — [arXiv:2510.04871](https://arxiv.org/abs/2510.04871). The Samsung SAIL Montreal affiliation is not on the abstract page **[recalled]**.
- **Parallel Loop Transformer (PLT)** (Wu et al., ByteDance Seed, 28 Oct 2025). **[fetched]**; no numbers in abstract. — [arXiv:2510.24824](https://arxiv.org/abs/2510.24824)
  - Cross-Loop Parallelism computes different loops for different tokens in one pass, removing the sequential latency of loops.
  - The first loop's KV cache is shared with all later loops, and Gated Sliding-Window Attention adds local information.
  - Claims looped-model accuracy at almost no extra latency or memory over a standard transformer.
- **Ouro / LoopLM, "Scaling Latent Reasoning via Looped Language Models"** (Zhu et al., ByteDance Seed et al., Oct 2025). All details **[fetched]** from [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) and [HTML v2](https://arxiv.org/html/2510.25741v2).
  - Models: 1.4B (24 layers) and 2.6B (48 layers, upcycled by duplicating the 24), trained on 7.7T tokens with 4 recurrent steps. Training with 8 steps caused loss spikes, so they reduced to 4.
  - Exit gate, Stage I: trained jointly with an entropy-regularized objective and a uniform prior over exit steps, to avoid collapse to the deepest step.
  - Exit gate, Stage II: LM frozen, gate trained on a loss-improvement signal. MMLU ~66% at an average of 2.5 rounds vs ~64% for the untrained gate.
  - Benchmarks:
    - Ouro-1.4B vs Qwen3-4B base: MMLU 67.35 vs 73.19, GSM8K 78.92 vs 72.86, MATH500 82.40 vs 59.60.
    - Ouro-2.6B vs Qwen3-8B base: MMLU-Pro 55.73 vs 53.72, BBH 80.46 vs 77.65.
  - Beyond the trained depth, scores peak at 4 steps and degrade at 5-8 (1.4B MMLU: 67.45 to 64.49 at 8).
- **Retrofitted recurrence, "Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence"** (McLeish, ..., Geiping, Goldstein, Goldblum; 10 Nov 2025). **[fetched]** — [arXiv:2511.07384](https://arxiv.org/abs/2511.07384)
  - Converts pretrained non-recurrent LMs to depth-recurrent ones with a curriculum that increases recurrences over training.
  - On math, beats post-training the original model at equal compute.

**2026**
- **Iso-Depth Scaling Laws, "How Much Is One Recurrence Worth?"** (Schwethelm, Rueckert, Kaissis; v1 22 Apr 2026, v4 28 Oct 2026). **[fetched]** — [arXiv:2604.21106](https://arxiv.org/abs/2604.21106)
  - Sweeps r ∈ {1,2,4,8} and fits L = E + A(N_once + r^φ·N_rec)^-α + B·D^-β, with **φ = 0.46**.
  - Shared recurrences raise validation loss at matched training compute.
  - A 410M model at r=4 matches a 580M non-looped model but costs about as much to train as a 1B model.
  - Truncated BPTT lowers φ to 0.38; hyperconnections raise it to 0.65.
- **STARS, "Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped LMs"** (Yang et al., 26 May 2026, ICML 2026). **[fetched]** — [arXiv:2605.26733](https://arxiv.org/abs/2605.26733)
  - Looped LMs often peak at some depth and then collapse with more recurrence.
  - Fix: Jacobian spectral-radius regularization plus random loop sampling. Gives reliable test-time scaling on arithmetic, mitigates degradation on math, and improves peak performance. No numbers in the abstract.
- **LT2: Linear-Time Looped Transformers** (May 2026). **[search-only]** — [arXiv:2605.20670](https://arxiv.org/html/2605.20670); [HF summary](https://huggingface.co/papers/2605.20670.md)
  - Replaces softmax attention in a looped transformer with linear or sparse attention.
  - A Full+GDN hybrid reportedly scores 61.4% vs 59.3% average zero-shot over the standard looped transformer, at ~5x decode throughput.
- **Looped State-Space LMs with Adaptive Exit-State Selection** (Jul 2026): Looped Mamba and Looped hybrid Mamba-Transformer with an Ouro-style exit gate. All steps are still executed, so the exit picks prediction depth and does not save wall-clock compute. **[search-only]** — [alphaXiv 2607.10110](https://www.alphaxiv.org/abs/2607.10110v1)
- **MixerLoop, "Allocating Recurrent Compute in Looped Language Models"** (Lin, Guo, Zhu, Ye, Eshraghian; 18 Aug 2026, v2 12 Nov 2026). **[fetched]** — [arXiv:2608.18230](https://arxiv.org/abs/2608.18230)
  - Repeats only the **Gated DeltaNet mixer**; the dense FFN runs once.
  - At 15M params, MixerLoop beats full-block looping on CORE.
  - At 110M, it retains 41.5% of full-loop's CORE gain with 45.9% fewer recurrent-backbone projection FLOPs.
- **Elastic Latent Recurrence (ELR), "One Model to Loop Them All"** (Ladhak, ..., Ginsburg, Puvvada; 8 Oct 2026). **[fetched]** — [arXiv:2610.12582](https://arxiv.org/abs/2610.12582)
  - Removes the "one-loop tax" with three components: a gated state update with learned step size, loop counts mixed within each optimizer update, and conditioning on loop index and compute budget.
  - Mixed depth can be introduced late in pretraining. Zero-init conditioning at the switch beat mixed-depth training from scratch.
  - Keeping only the last loop's KV keeps attention memory at the 1-loop level while retaining most of the gains.
  - Results (ten-task average):
    - 4B dense: 0.52 below baseline at 1 loop, +7.25 at 4 loops.
    - 30B-A3B MoE hybrid: +1.04 at 1 loop, +4.75 at 4 loops.
- Other 2026 titles found in search only (contents not verified) **[search-only]**:
  - "Loop the Loopies!": [arXiv:2607.16051](https://arxiv.org/pdf/2607.16051)
  - "Agreement rather than normalisation keeps depth reusable in looped LMs": [arXiv:2610.31943](https://arxiv.org/pdf/2610.31943)
  - "Towards Looped Models Done Right, Part II: Rethinking at Fixed Points": [arXiv:2610.06833](https://arxiv.org/pdf/2610.06833)
  - "Improving Test-Time Scaling with Adaptive Looped Transformers": [arXiv:2609.35748](https://arxiv.org/pdf/2609.35748)
  - "Learning from Recurrence: Internalizing Depth-Induced Preferences in Looped LMs" (OLMo-2-1B retrofit): [arXiv:2611.33468](https://arxiv.org/abs/2611.33468)
  - "A Pipeline-Parallel System for Depth-Recurrent Models": [arXiv:2611.30581](https://arxiv.org/pdf/2611.30581)
  - LoopFormer (2602.11451), "Retrofitting Recurrent Depth into a Pretrained LM" (2608.11233), SMELT (2609.01343), LoopMoE (2606.04438) and Loopspec (2609.17184) were named only in a search summary with no link verified.

### Inferences
- For a 100-300M model, the most relevant papers are:
  - MoR (135M-1.7B): per-token depth and KV handling.
  - MixerLoop (15M/110M, Gated DeltaNet, close to Kestrel's GLA).
  - Iso-depth scaling (sweeps include ~400M).
  - ELR: the training recipe, although tested at 4B/30B.
- Huginn's hyperparameters (r̄=32, truncated BPTT k=8) are tuned for test-time scaling at 3.5B and are not a template for a 157M model on ~2B tokens.

### Gaps
- Per-table numbers for MoR, PLT, Relaxed Recursive, Saunshi and retrofitted recurrence were not retrieved. Only abstract-level claims are confirmed.
- LoopFormer and several 2026 titles are unverified.

## Q3. Scaling: looped vs non-looped at equal params / equal FLOPs; optimal loop count; knowledge vs reasoning

### Takeaway
- **At equal parameters**, looping reliably helps, and helps reasoning and composition most.
- **At equal training compute**, unique layers win: each recurrence is worth about r^0.46 of a unique block.
- **Knowledge storage does not grow with loops** (~2 bits/param). Knowledge manipulation does.
- **Trained-depth sweet spots are small:** Ouro 4, GLM-5.4 2. Extrapolating past the trained depth usually degrades unless stability measures are used.

### Cited Findings
- Matched training compute: replacing unique blocks with shared recurrences increases validation loss (φ=0.46). Example: at r=4, 410M looped ≈ 580M non-looped in loss, but at ≈1B non-looped training cost. — [Iso-Depth Scaling Laws, arXiv:2604.21106](https://arxiv.org/abs/2604.21106) **[fetched]**
- At equal parameters, Ouro 1.4B/2.6B (4 loops) match or beat Qwen3 4B/8B base on reasoning and math (e.g., MATH500 82.40 vs 59.60). On MMLU they trail (67.35 vs 73.19 for 1.4B vs Qwen3-4B). — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**
- Ouro's synthetic tests: looped and non-looped models both store ~2 bits of knowledge per parameter, but looping improves knowledge manipulation (fact composition, multi-hop). — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**
- Huginn: largest gains on reasoning (ARC-C, GSM8K) and "less capacity to memorize facts". OpenBookQA still rose 26.8 to 38.8 with r. Closed-book OBQA is 38.2 vs 49.2 when the relevant fact is given. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
- Saunshi et al.: looped models have worse perplexity than iso-FLOP non-looped models but match or beat them on reasoning. — [arXiv:2502.17416](https://arxiv.org/abs/2502.17416) **[recalled]**
- GLM-5.4's 30B iso-param ablation: gains concentrated in math, scientific reasoning and long-context. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4) **[fetched]**
- Optimal and trained depth:
  - Ouro peaks at the trained 4 steps and degrades at 5-8; 8-step training was unstable. — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**
  - Looped LMs often collapse beyond some depth. — [STARS](https://arxiv.org/abs/2605.26733) **[fetched]**
  - Huginn, trained with heavy-tailed r (mean 32), keeps improving to r≈32 on ARC-E. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
- One-loop tax: at 1 loop, looped models usually trail a non-recurrent model of equal size. ELR closes this to -0.52 points (4B dense). — [ELR](https://arxiv.org/abs/2610.12582) **[fetched]**

### Inferences
- Applying the fitted law to Kestrel is a rough extrapolation; the law was fit on transformer stacks, not GLA hybrids. Kestrel has 10 once-blocks + 10 recurrent blocks.
  - With φ=0.46: R=2 ≈ 10 + 10·2^0.46 ≈ 23.8 block-equivalents, and R=3 ≈ 26.6, vs 20 at R=1.
  - With hyperconnections (φ=0.65): ≈ 25.7 at R=2 and ≈ 30.4 at R=3.
- Under the fixed-parameter constraint, looping is the right lever. Under a fixed training budget (~1.5-2B tokens/month), each extra mean loop is paid in tokens. Kestrel should not raise mean R much above ~2 during pretraining. Use variable R so that R=3 or 4 at inference is usable.
- Expect V4 looping changes to move math, reasoning and multi-hop scores more than knowledge or trivia scores. Knowledge capacity is set by parameters plus the PKM slots.

### Gaps
- No source gives a measured optimal R for a ~150M GLA hybrid.
- The iso-depth paper's φ for linear-attention cores is unknown.

## Q4. Training recipes: depth sampling, BPTT, input injection, normalization, halting, KV-cache, CPU inference

### Takeaway
The converging 2025-26 recipe:
1. Sample loop counts per micro-batch (mixed within each optimizer update), with full or minimally truncated backprop.
2. Inject the prelude output at every loop, or use a gated or learned-step residual update.
3. Use a stabilizing norm (sandwich) or Jacobian control.
4. Condition each pass on the loop index.
5. Keep only one loop's attention KV at decode, with first-loop KV plus a sliding window if it was trained for.
6. Add an optional exit gate trained in a cheap second stage.

### Cited Findings
- **Depth sampling:**
  - Huginn: log-normal Poisson, mean 32, σ=1/2, heavy tail. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
  - ELR: loop counts mixed *within each optimizer update*, plus zero-init loop-index and budget conditioning; can start late in pretraining. — [ELR](https://arxiv.org/abs/2610.12582) **[fetched]**
  - STARS: random loop sampling plus Jacobian spectral-radius regularization for stable extrapolation. — [STARS](https://arxiv.org/abs/2605.26733) **[fetched]**
- **Truncated BPTT:**
  - Huginn backprops only the last 8 iterations. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
  - Truncation lowers the recurrence-equivalence exponent φ from 0.46 to 0.38; "the loop is poorly trained even though validation loss improves". — [Iso-Depth](https://arxiv.org/abs/2604.21106) **[fetched]**
- **Input injection:** Huginn uses s_i = R(e, s_{i-1}). Concat + adapter is best at scale; addition suffices for smaller models. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
- **Gated updates:**
  - GLM-5.4 uses per-token gates on the residual write-back. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4) **[fetched]**
  - ELR uses a gated state update with learned step size. — [ELR](https://arxiv.org/abs/2610.12582) **[fetched]**
- **Normalization:** Huginn says sandwich norm is required at scale. Its pre-norm run learned to ignore the recurrent state (perplexity equal at r=1 and r=32), and a lower LR was needed. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
- **Hyperconnections:** raise φ to 0.65. — [Iso-Depth](https://arxiv.org/abs/2604.21106) **[fetched]**
- **Halting / early exit:**
  - Ouro's two-stage exit gate: entropy-regularized with a uniform prior, then a frozen-LM gate trained on loss improvement. MMLU ~66% at 2.5 average rounds. — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**
  - Huginn's zero-shot KL-threshold exit: MTBench 5.56 vs 5.63. — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
  - MoR uses token-level routers. — [MoR](https://arxiv.org/abs/2507.10524) **[fetched]**
- **KV cache across loops:**
  - Ouro: prefill needs per-step caches; reusing caches there costs >10 GSM8K points. In decoding, last-step-only or averaged KV cuts memory 4x within ~0.3 GSM8K points. First-step-only collapses GSM8K to 18.73. — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**
  - ELR: last-loop KV only keeps memory at the 1-loop level with most gains retained. — [ELR](https://arxiv.org/abs/2610.12582) **[fetched]**
  - PLT and GLM-5.4: first-loop KV shared plus a gated or local sliding window, trained in. — [PLT](https://arxiv.org/abs/2510.24824); [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4) **[fetched]**
  - Huginn: modular cache budget (i mod k). — [Huginn HTML](https://arxiv.org/html/2502.05171v2) **[fetched]**
  - MoR: caches only active tokens, with a first-recursion KV-sharing variant. — [MoR](https://arxiv.org/abs/2507.10524) **[fetched]**
- **Latency:** loops add sequential latency proportional to R. PLT's cross-loop parallelism targets this. — [PLT](https://arxiv.org/abs/2510.24824) **[fetched]**
- **Retrofitting:** a curriculum that increases recurrences over training preserves performance. — [McLeish et al. 2025](https://arxiv.org/abs/2511.07384) **[fetched]**. GLM-5.4 did continued training from a non-looped base. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4) **[fetched]**

### Inferences
- On CPU (memory-bandwidth-bound decode), each extra loop re-reads the core weights: ~10 of 20 blocks, or about half the non-embedding, non-PKM weights. Decode tokens/s should therefore fall roughly by (5+10R+5)/(5+10+5), plus LM-head cost.
  - Rough figures: R=2 ≈ 1.4-1.5x the R=1 time per token; R=3 ≈ 1.8-2x.
  - These are estimates, not measurements. Kestrel's `scripts/bench_throughput.py` should measure them.
- Per-token early exit saves little on CPU at batch size 1 when GLA layers carry per-loop recurrent states. Skipped loops still need their state updated for future tokens, or a state-copy rule, as MoR does with KV. This matches the Looped-SSM finding that all steps are executed. **[search-only basis]**

### Gaps
- No public measurement of looped-model CPU decode speed at ~150M was found.
- Ouro's and ELR's exact gate and step-size formulas were not extracted.

## Q5. Interaction with linear attention / GLA / SSM layers and with memory layers

### Takeaway
2026 work shows that looping works with linear-attention and SSM mixers:
- MixerLoop (Gated DeltaNet, 110M): looping only the mixer keeps 41.5% of the gain for ~46% fewer projection FLOPs.
- LT2: linear and sparse loops at ~5x decode throughput.
- Looped Mamba hybrids.

I found no paper that combines looping with product-key memory layers.

### Cited Findings
- MixerLoop: repeats each Gated DeltaNet mixer while applying the FFN once. At 15M it beats full-block looping on CORE. At 110M it retains 41.5% of full-loop's CORE gain with 45.9% fewer recurrent-backbone projection FLOPs. — [arXiv:2608.18230](https://arxiv.org/abs/2608.18230) **[fetched]**
- LT2: a Full+GDN looped hybrid scores 61.4% vs 59.3% average zero-shot over a standard looped transformer, at ~5x decode throughput. — [arXiv:2605.20670](https://huggingface.co/papers/2605.20670.md) **[search-only]**
- Looped Mamba / hybrid Mamba-Transformer with an Ouro-style exit gate; all recurrent steps are executed. — [alphaXiv 2607.10110](https://www.alphaxiv.org/abs/2607.10110v1) **[search-only]**
- ELR's 30B-A3B "MoE hybrid" gains +4.75 at 4 loops, so looping transfers to hybrid (non-pure-attention) stacks at scale. — [ELR](https://arxiv.org/abs/2610.12582) **[fetched]**
- Ouro: knowledge capacity (~2 bits/param) does not grow with loops. — [Ouro HTML](https://arxiv.org/html/2510.25741v2) **[fetched]**

### Inferences
- **Kestrel's current wiring (repo):**
  - Separate GLA recurrent states (and attention KV) per loop: state keys `c{r}.` in `model.py`.
  - No input injection; the core simply re-runs on its own output.
  - The 157M config `kestrel_nano()` has 20 blocks: entry 0-4, core 5-14, exit 15-19.
  - Attention blocks sit at indices 3, 7, 11, 15, 19, so the core holds 2 GQA plus 8 GLA blocks.
  - PKM sites (7, 14) are both inside the core, so each PKM lookup runs R times per token.
- **GLA state cost:** per-loop states are O(1) in sequence length, so loop-separate GLA states are cheap. The KV-growth problem applies only to the 2 core attention blocks. At V4's longer context, per-loop KV for those 2 blocks is (R-1)×2 extra full caches, which is where last-loop or first-loop+SWA sharing pays off.
- **PKM:** since looping does not add storage, running a PKM site R times mainly adds re-query cost. It may help multi-hop retrieval, but no source tests this. Moving one PKM site out of the core is a testable hypothesis, not an established result.

### Gaps
- No published study of looping plus product-key memory.
- No study of GLA (vs Gated DeltaNet or Mamba) inside loops specifically.
- The LT2 and Looped-SSM contents were not fetched.

## Q6. Actionable recommendations for Kestrel V4 (fixed ~157M params, ~1.5-2B tokens/month, vision + longer context)

### Takeaway
Correction to the premise: Kestrel does not train at a fixed R=2. The repo samples R ∈ {1,2,3} with p = (0.25, 0.5, 0.25) once per training step (mean 2). The highest-value V4 changes:
1. Mixed-depth sampling within each optimizer step, with untruncated backprop, extended to R ≤ 4.
2. Cheap input injection plus a gated or learned-step loop update and zero-init loop-index embeddings.
3. Trained KV sharing for the 2 core attention blocks, to keep long-context memory flat.

Treat per-token adaptive depth, Coconut-style latent reasoning, and MixerLoop as ablations, not defaults.

### Cited Findings
- Repo: `r_train_probs = (0.25, 0.50, 0.25)` in `S:/AI Architecture/kestrel/config.py`. `train.py` calls `model(x, targets=y, loss_mask=lm)` with the comment "R sampled per step", and `model.sample_loops()` draws one R per forward. `HANDOFF.md` describes it as "trained R=2". It is unverified whether a Colab notebook overrides `r_train_probs`.
- Evidence base for each recommendation is listed in Q2-Q5. Mixed depth: ELR, STARS, Huginn. Untruncated BPTT: Iso-Depth. Injection: Huginn. Gates: GLM-5.4, ELR. KV sharing: Ouro, ELR, PLT, GLM-5.4. Hyperconnections: Iso-Depth. Exit gate: Ouro. — [ELR](https://arxiv.org/abs/2610.12582); [Iso-Depth](https://arxiv.org/abs/2604.21106); [Huginn](https://arxiv.org/html/2502.05171v2); [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4); [Ouro](https://arxiv.org/html/2510.25741v2); [PLT](https://arxiv.org/abs/2510.24824); [STARS](https://arxiv.org/abs/2605.26733)

### Inferences
These are my recommendations; the expected-gain statements are inference, not measured on Kestrel.

1. **Mixed-depth within each optimizer step (do first).** Sample R per micro-batch inside gradient accumulation instead of once per step; ELR attributes part of removing the one-loop tax to this. Widen support to R ∈ {1,2,3,4} with p ≈ (0.15, 0.45, 0.25, 0.15), mean ≈2.4, and keep full backprop because R ≤ 4.
   - Cost: ~+10-15% block FLOPs per token vs mean 2. Rough estimate: ~10.4M FLOPs per block pass per token plus a ~63M-FLOP LM head.
   - Expected: R=3-4 becomes usable at inference instead of degrading (Ouro, STARS), and the R=1 fallback quality is preserved.
2. **Input injection plus gated loop update (cheap, high prior).** Before each loop r ≥ 2, use x ← x + g_r ⊙ (core(x + W_inj·e) − x), where e is the entry-stack output. Use additive injection (Huginn: addition suffices at small scale) and a per-channel or per-token gate g_r initialized near 1 or a learned step size (GLM-5.4, ELR).
   - Add zero-init loop-index embeddings (R×640 params, ~2.6K).
   - A full W_inj (640×640 ≈ 0.41M, 0.26% of params) can be offset by trimming PKM slots to hold the parameter count exactly. Alternatively, use parameter-free addition.
   - Expected: a better-used loop (avoids Huginn's "ignore the state" failure mode) and stability at higher R.
3. **No truncated BPTT.** Truncation lowered φ to 0.38. At R ≤ 4 and 157M, activation memory on an A100 is affordable, especially with the existing partial checkpointing.
4. **KV policy for the 2 core GQA blocks at long context.** Train with first-loop KV plus a gated sliding window on loops ≥ 2 (PLT/GLM-5.4 style), or adopt last-loop-only KV at decode (Ouro, ELR: near-lossless without special training). Keep per-loop GLA states (O(1) cost).
   - Do NOT use first-loop-only KV without training for it (Ouro: GSM8K fell to 18.73).
   - Expected: core-attention KV memory flat in R, which matters for V4's longer context.
5. **Retrofit, don't restart (budget fit).** If V4 starts from V3 weights, follow ELR and McLeish et al. Introduce mixed depth, injection and gates with zero-init late (continued pretraining), and ramp the R-distribution as a curriculum. GLM-5.4 used ~10% extra compute for its 30B ablation.
6. **Hyperconnections (optional ablation).** φ rose 0.46 → 0.65. At d=640 with a small expansion rate the parameter cost is small, but they add activation memory and complexity. Test on kestrel_s first.
7. **Stability.** Kestrel's blocks are pre-norm. If R > 3 is used, add post-norm on core-block outputs (sandwich) or STARS-style Jacobian regularization, and watch loop_gain at R=4 vs 3. Kestrel already has a `loop_gain` probe in `train.py`.
8. **PKM placement (ablation).** Both PKM sites are in the core and are re-queried R times. Test moving one to the exit stack, since loops don't add storage capacity (Ouro).
9. **Adaptive depth: defer per-token routing.** MoR-style routing is validated at 135M+, but at batch size 1 on CPU with per-loop GLA states it saves little and complicates state handling. Prefer request-level R (Studio setting) or an Ouro-style Stage-II exit gate trained cheaply on a frozen model, used per turn rather than per token.
10. **MixerLoop: speed ablation only.** Looping only the GLA mixers cut ~46% of recurrent projection FLOPs but kept only 41.5% of the gain at 110M. Use it only if CPU decode speed becomes binding.
11. **Latent CoT (Coconut): defer.** Small-scale evidence is mixed: it trails CoT on GSM8K. It adds a training pipeline. Looping already provides latent compute, and Ouro reports its traces align with outputs better than explicit CoT.
12. **Expected magnitude.** There is no transferable number for a 157M GLA hybrid. Literature gains are on the order of several points on reasoning or math averages at 1-4B (ELR +7.25 at 4 loops, 4B), with smaller or no knowledge gains. Measure with Kestrel's own `loop_gain` probe and math/reasoning evals at R=1..4.

### Gaps
- No Kestrel-scale (100-300M, GLA, PKM) ablation exists in the literature. All magnitude estimates are extrapolations.
- Whether the V3 Colab run overrode `r_train_probs` (i.e., truly fixed R=2) should be confirmed from the notebook or logs.
- The CPU decode slowdown per loop should be measured, not estimated.
