# Data and training recipes for Kestrel-Nano V4 (157M params, fixed Colab budget)

Compiled 2026-12-07. Notation:
- **[V]** means the claim was checked this session against the cited page (search snippet or fetched text).
- **[K]** means the claim is cited from prior knowledge of a well-known paper and was **not re-fetched this session**. Check [K] numbers before using them in anything load-bearing.

Repo facts used below (from `S:\AI Architecture\docs`):
- Kestrel uses its **own 49,152-entry SuperBPE-style "superword" tokenizer** (docs/04 line 65, docs/05 line 40). It is not the SmolLM2 tokenizer, even though the vocab size is the same. This decides which distillation methods are possible (see Q4).
- The tokenizer gate was ">=18% fewer tokens than standard BPE". So 1 Kestrel token covers more text than 1 SmolLM token, and token counts are not directly comparable to other models.

Budget arithmetic, derived from the brief's numbers:
- A100: 1B tokens at seq 4096 costs ~105-115 units, about 16.4 h at 6.7 units/h. 200 units/month buys **~1.75-1.9B tokens/month** if all of it goes to pretraining.
- G4: if "~30% faster" means 1.3x throughput, 1B tokens takes ~12.6 h at 10 units/h, about **~126 units**. That is roughly 15% more expensive per token than A100. Use G4 only when wall-clock time matters.
- Reaching 10B total tokens means ~5.2B new tokens, about 550-600 units (~3 months). Reaching 20B total means ~15.2B new tokens, about 1,600-1,750 units (~8-9 months).

---

## Q1. How far can tiny models be overtrained, and what does Kestrel gain from 5B -> 10B -> 20B tokens?

### Takeaway
Every strong sub-400M model in 2025-2026 was trained on 2T-6T tokens. That is 10,000-20,000+ tokens per parameter, and published curves keep improving far past Chinchilla's ~20 tokens/param. Kestrel is at ~30 tokens/param, so it is nowhere near saturation. Fitted scaling laws predict a smaller but still useful loss drop for each doubling (5B -> 10B -> 20B). Data quality, not token count, is the lever with the larger measured gains per token.

### Cited Findings
- **SmolLM2-135M:** 2T tokens; SmolLM2-360M: 4T tokens [V]. Both used a single-stage mix: DCLM filtered with the FineWeb-Edu classifier (score-0 docs removed, scores 1-2 downsampled), plus Stack-Edu, InfiMM-WebMath, FineMath and Cosmopedia from the start. Schedule was WSD with 20% decay and peak LR 3e-3 [V]. — [SmolLM2 paper, arXiv 2502.02737, Feb 2025](https://arxiv.org/html/2502.02737v1)
- SmolLM2-135M scores 43.9 ARC (avg) vs 42.4 for SmolLM-135M [V]. — [HF model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- **Gemma 3 270M** (Aug 2025): 270M params, of which ~170M are embeddings (262k vocab) and ~100M are transformer blocks. Trained on 6T tokens [V]. The Register calls the 6T figure "claimed" [V]. — [Google Developers Blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/); [The Register, 2025-08-15](https://www.theregister.com/2025/08/15/little_llm_on_the_ram/); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m/)
- **MobileLLM-R1** (Meta, arXiv 2509.24945, Sep 2025; ICLR 2026):
  - About 2T tokens of high-quality data, resampled to 4.2T pretraining tokens, is enough [V].
  - The 950M model used ~11.7% of Qwen3's 36T tokens and matches or beats Qwen3-0.6B on reasoning benchmarks; AIME 15.5 vs 0.3 for SmolLM2-1.7B [V].
  - — [arXiv 2509.24945](https://arxiv.org/html/2509.24945v3)
- **MobileLLM-Pro** (Meta Reality Labs, 1B, arXiv 2511.06719, 2025-11-10):
  - Pretraining used logit distillation from Llama 4-Scout plus model merging [V].
  - Under 2T open tokens; the model card lists ~1,640B tokens [V].
  - 128k context via "implicit positional distillation"; 4-bit QAT [V].
  - Reports beating Gemma 3-1B and Llama 3.2-1B on 11 benchmarks [V, authors' claim].
  - FAIR non-commercial license [V].
  - — [arXiv 2511.06719](https://arxiv.org/pdf/2511.06719); [model card](https://huggingface.co/facebook/MobileLLM-Pro/blob/main/README.md)
- **Qwen3:** all sizes, including 0.6B, pretrained on ~36T tokens [V via MobileLLM-R1 text]. Small Qwen3 models got their reasoning through "strong-to-weak" distillation from larger models rather than their own RL [K]. — [Qwen3 tech report, arXiv 2505.09388](https://arxiv.org/abs/2505.09388)
- **Data repetition** (Muennighoff et al., NeurIPS 2023 / JMLR 2025): up to ~4 epochs of repeated data gives negligible loss change vs unique data at fixed compute. Beyond that, returns from more compute "eventually decay to zero". Fit covers 10M-9B params [V]. — [arXiv 2305.16264](https://arxiv.org/abs/2305.16264)
- **Inference-aware scaling** (Sardana et al., "Beyond Chinchilla-Optimal", 2023/ICML 2024): once inference demand is counted, optimal models are smaller and trained much longer than Chinchilla. Their runs at extreme tokens/param kept improving [K]. — [arXiv 2401.00448](https://arxiv.org/abs/2401.00448)
- **Chinchilla loss fit** L = E + A/N^alpha + B/D^beta. Original constants: E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28 [K]. — [Hoffmann et al., arXiv 2203.15556](https://arxiv.org/abs/2203.15556). The Epoch AI replication re-fit it (E~1.82, A~482, B~2085, alpha~0.35, beta~0.37) [K]. — [Besiroglu et al., arXiv 2404.10102](https://arxiv.org/abs/2404.10102)
- **Saturation risk:** Pythia models with hidden size below ~1000 (the 160M class) showed late-training performance degradation ("saturation"), which the authors attribute to the softmax bottleneck [K]. Kestrel's hidden size is 640. — [Godey et al., arXiv 2404.07647](https://arxiv.org/abs/2404.07647)
- **Knowledge capacity:** LMs store ~2 bits of factual knowledge per parameter when each fact is seen ~1,000 times, and ~1 bit/param at ~100 exposures [K]. — [Allen-Zhu & Li, Physics of LMs 3.3, arXiv 2404.05405](https://arxiv.org/abs/2404.05405)

### Inferences
- **Where Kestrel sits:**

  | Total tokens | Tokens/param |
  |---|---|
  | 4.76B | ~30 |
  | 10B | ~64 |
  | 20B | ~127 |

  SmolLM2-135M trained at ~14,800 tokens/param. All three of Kestrel's points are far below where any published small model saturates. Pythia-160M degradation appeared only around ~1,900 tokens/param (300B tokens).
- **Expected size of the gain** (directional only: different data, tokenizer and loss scale). Using beta = 0.28 (Chinchilla) or ~0.37 (Epoch), the data term B/D^beta shrinks by a factor of 0.82-0.78 per doubling of D.

  | Step | Chinchilla constants | Epoch constants |
  |---|---|---|
  | 4.76B -> 10B | ~0.15 nats | ~0.14 nats |
  | 10B -> 20B | ~0.12 nats | ~0.10 nats |

  Kestrel's own val loss uses a different tokenizer and data, so the absolute numbers will not transfer. The shape should: each doubling buys about 75-80% as much loss reduction as the previous one.
- **Benchmark gains** will be smaller than loss gains on knowledge-heavy tasks. With ~126M non-embedding params, the 2 bits/param result caps stored facts at very roughly 30-40 MB of "bits" at best, and only for facts seen many times.
- "Thin knowledge" will improve with more tokens and repeated encyclopedic data, but cannot reach 1B-class levels. The highest-return fix for factual QA is tool use (retrieval) plus calibrated refusal, not memorization.
- **Repetition is not a constraint at 10-20B tokens.** FineWeb-Edu alone is ~1.3T tokens [K]. Only small premium sets (FineMath-4+, Python-Edu, Cosmopedia) would ever be repeated, and up to ~4 epochs costs almost nothing per Muennighoff.

### Gaps
- No published scaling curve exists for a GLA-hybrid + looped + product-key-memory 150M model. The Chinchilla extrapolation above assumes dense-transformer behaviour.
- No public per-checkpoint benchmark curve for SmolLM2-135M at 5B/10B/20B tokens was found. Intermediate checkpoints may exist on HF but were not checked.

---

## Q2. Which open pretraining datasets give the best per-token gains for small models (as of late 2026)?

### Takeaway
At tiny scale, these sources have the strongest per-token ablation evidence:
- educational-classifier-filtered web (FineWeb-Edu / DCLM mix, Ultra-FineWeb)
- LLM-rephrased or synthetic web (Nemotron-CC synthetic, BeyondWeb-style, Ultra-FineWeb-L3 QA and rewrites)
- Cosmopedia-style textbooks
- Stack-Edu for code
- FineMath-4+ / MegaMath for math

New in 2026: Ultra-FineWeb-L3 (2026-05-28; 400B+ English tokens of QA and rewritten data) and the continuing line of rephrasing papers.

### Cited Findings
- **FineWeb-Edu vs DCLM (SmolLM2, 1.7B ablations, 350B tokens):** a 60% FineWeb-Edu / 40% DCLM mix was chosen.

  | Mix | MMLU | ARC | HellaSwag | CSQA | PIQA |
  |---|---|---|---|---|---|
  | 60/40 mix | 37.0 | 56.0 | 62.2 | 38.5 | 76.4 |
  | FineWeb-Edu only | 37.5 | 57.5 | 60.1 | 36.2 | 76.2 |
  | DCLM only | — | — | 62.3 | 40.1 | 76.9 |

  FineWeb-Edu wins knowledge/reasoning tasks; DCLM wins commonsense tasks [V]. — [SmolLM2 paper](https://arxiv.org/html/2502.02737v1)
- **FineMath-4+:** ~2x GSM8K and ~6x MATH vs InfiMM-WebMath. OWM and InfiMM-WebMath peak at ~10% and 14% GSM8K. FineMath-4+ does not plateau the way Infi-WebMath-4+ does after ~80B tokens [V]. — [SmolLM2 paper](https://arxiv.org/html/2502.02737v1)
- **Stack-Edu:** ~125B tokens, 15 languages; a StarEncoder classifier with Llama-3.1-70B labels, threshold 3 (Java: 2). MultiPL-E gains after filtering, in an anneal from a 3T checkpoint over 200B tokens [V]:

  | Language | Before | After |
  |---|---|---|
  | Python | 20.7 | 25.6 |
  | C++ | 16.7 | 24.8 |
  | JavaScript | 18.2 | 22.4 |
  | Java | 17.6 | 22.7 |

  — [SmolLM2 paper](https://arxiv.org/pdf/2502.02737); [stack-edu-classifier card](https://huggingface.co/HuggingFaceTB/stack-edu-classifier-cpp)
- **Nemotron-CC (v1):** 8B model, 1T tokens. The HQ subset gives +5.6 MMLU over DCLM (59.0 vs 53.4) [V]. — [arXiv 2412.02595](https://arxiv.org/abs/2412.02595)
- **Nemotron-CC-v2:** 8 extra CC snapshots (2024-2025), global dedup, and synthetic rephrasing with Qwen3-30B-A3B. Part of the 6.6T-token Nemotron-Pretraining-Dataset-v1. Gated on HF (contact-info agreement) [V]. No small-model ablation isolating v2 was found [V]. — [HF dataset](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2); [Nemotron Nano 2 page](https://research.nvidia.com/labs/adlr/NVIDIA-Nemotron-Nano-2)
- **BeyondWeb** (DatologyAI, arXiv 2508.10975, Aug 2025). All figures are the authors' claims [V]:
  - A 3B model on 180B BeyondWeb tokens beats an 8B on Cosmopedia.
  - +3.1 / +2.0 / +2.6 pp over Nemotron-Synth at 1B / 3B / 8B.
  - Up to 7.7x faster training than open web and 2.7x faster than Nemotron-Synth.
  - Rephrasing high- vs low-quality source text: 49.2% vs 48.6%.
  - Generator-model quality did not predict synthetic-data quality.
  - The dataset itself is proprietary [K].
  - — [arXiv 2508.10975](https://arxiv.org/abs/2508.10975); [Datology blog](https://www.datologyai.com/blog/beyondweb)
- **Structured rephrasing formats:** an April 2026 follow-up (arXiv 2604.13977) reports that tables and FAQs consistently beat curated web baselines and earlier synthetic methods [V, snippet only]. — [arXiv 2604.13977](https://arxiv.org/html/2604.13977v1)
- **Ultra-FineWeb (OpenBMB)** [V]:
  - L1: 1T+ tokens from six 2025 CC snapshots.
  - L2: ~1T English + 120B Chinese tokens, selected subset.
  - L3 (card dated 2026-05-28): 400B+ English + 200B+ Chinese tokens built by QA-pair generation and multi-style rewriting.
  - Core web data for MiniCPM5-1B (May 2026).
  - The card dates appear out of order, so verify them on HF.
  - — [Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3); [Ultra-FineWeb-L1](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L1)
- **WRAP ("Rephrasing the Web"):** rephrasing C4 into Wikipedia-style and QA styles gave ~3x pretraining speedup and >10% perplexity improvement [K]. — [Maini et al., arXiv 2401.16380](https://arxiv.org/abs/2401.16380)
- **Other sets in the brief** (all [K], not re-checked):
  - [DCLM, arXiv 2406.11794](https://arxiv.org/abs/2406.11794)
  - [FineWeb/FineWeb-Edu, arXiv 2406.17557](https://arxiv.org/abs/2406.17557)
  - [OpenCoder annealing corpus, arXiv 2411.04905](https://arxiv.org/abs/2411.04905)
  - [MegaMath, arXiv 2504.02807](https://arxiv.org/abs/2504.02807)
  - [REWIRE, arXiv 2506.04689](https://arxiv.org/abs/2506.04689)
  - [Common Pile v0.1, arXiv 2506.05209](https://arxiv.org/abs/2506.05209). Openly licensed only; its per-token quality was reported to be competitive with but not above FineWeb-Edu-class data [K].
- **Late-2026 web-crawling and refinement papers** seen but not read: "Host-Aware Web Crawling for LLM Pretraining Data" (arXiv 2610.13321) and "UltraX: adaptive programmatic editing" (arXiv 2607.08646) [V titles only]. — [2610.13321](https://arxiv.org/pdf/2610.13321); [2607.08646](https://arxiv.org/pdf/2607.08646)
- **FineWeb size:** a community wiki says the FineWeb card now lists >18.5T tokens; this is not an official source [V]. — [ground-truth wiki](https://github.com/ground-truth-wiki/ground-truth/blob/main/content/03-building-llms/open-pretraining-datasets.md)

### Inferences
- For a 157M model at ~10B tokens, **dense, explanatory text** gives the most knowledge per token: FineWeb-Edu score >=3 (prefer >=4), Cosmopedia v2, Nemotron-CC HQ synthetic (diverse-QA, knowledge-list, distill subsets), and Ultra-FineWeb-L3 QA and rewrites.
- QA-formatted synthetic data also directly targets the "echoes the question" problem: it teaches the question -> answer pattern during pretraining.
- **Do not rephrase data ourselves on Colab.** Generating billions of synthetic tokens with a 1-8B generator would cost more units than the pretraining it feeds. Use the already-released synthetic sets (Nemotron-CC synthetic, Ultra-FineWeb-L3, Cosmopedia v2).
- **Licensing:** Nemotron-CC-v2 is gated, and its terms should be read before redistribution or commercial use. Nemotron-CC v1 and Ultra-FineWeb are on HF; their licenses were not checked this session.

### Gaps
- No 2026 head-to-head ablation of Ultra-FineWeb-L3 vs Nemotron-CC-v2 vs FineWeb-Edu at the ~150M / ~10B-token scale was found.
- Whether superword tokenization changes the relative value of these sources is unknown.

---

## Q3. Code and tool/function calling: data, formats, and what is realistic at 150M

### Takeaway
No public BFCL score for a sub-300M model was found. Published 0.5-1.5B function-callers reach high single-call AST accuracy but weak multi-turn accuracy.

For a 157M model the realistic targets are:
- single and parallel calls in one fixed JSON format, ideally with constrained/grammar decoding
- abstaining when no tool fits
- calling a code-execution tool instead of inventing outputs

Code data at the anneal (Stack-Edu Python, OpenCoder annealing data) has the clearest measured gain.

### Cited Findings
- **BFCL scores for small models** (third-party aggregator, versions mixed, treat with caution) [V]:

  | Model | Overall | Non-live AST | Live | Multi-turn |
  |---|---|---|---|---|
  | xLAM-2-1b-fc-r (BFCL-V4) | 30.4% | 69.0% | 55.1% | 36.0% |
  | Hammer2.1-1.5B (BFCL-v3) | 27.9% | 83.0% | 69.5% | 15.6% |

  The same page also lists 58.2% for xLAM-2-1b on BFCL-v3. Hammer2.1 comes in 0.5B / 1.5B / 3B / 7B sizes (no 1B). — [benchmarklist xLAM-2-1b](https://benchmarklist.com/models/xlam-2-1b-fc-r/); [benchmarklist Hammer2.1-1.5b](https://benchmarklist.com/models/hammer2.1-1.5b/); [Hammer paper, arXiv 2410.04587](https://arxiv.org/abs/2410.04587)
- **APIGen / xLAM function-calling-60k:** 60k execution-verified samples covering ~3,673 APIs in 21 categories. The authors report that their 1B model trained on it beat GPT-3.5-Turbo on BFCL (v1, 2024) [K]. — [APIGen, arXiv 2406.18518](https://arxiv.org/abs/2406.18518); [xLAM, arXiv 2409.03215](https://arxiv.org/abs/2409.03215)
- **Hammer** uses "function masking" (randomized function and parameter names) to make small models robust to naming [V]. — [arXiv 2410.04587](https://arxiv.org/abs/2410.04587)
- **When2Call** (NVIDIA, NAACL 2025) is a benchmark and training set for *when not to call* a tool: ask a follow-up question, or say the tool can't help [K]. — [arXiv 2504.18851](https://arxiv.org/abs/2504.18851)
- **ToolACE:** synthetic API pool plus verified dialogs [K]. — [arXiv 2409.00920](https://arxiv.org/abs/2409.00920)
- **Code instruction data** [K]: [Magicoder / OSS-Instruct, arXiv 2312.02120](https://arxiv.org/abs/2312.02120); [OpenCodeInstruct, arXiv 2504.04030](https://arxiv.org/abs/2504.04030)
- **What small code models have reached** [K]:
  - phi-1-small (350M) reached ~45% HumanEval pass@1 using "textbook-quality" synthetic Python data plus exercise fine-tuning. Python-only, and contamination has been debated.
  - CodeGen-350M-mono reached ~12.8% HumanEval.
  - — [Gunasekar et al., arXiv 2306.11644](https://arxiv.org/abs/2306.11644); [Nijkamp et al., arXiv 2203.13474](https://arxiv.org/abs/2203.13474)
- **SmolLM2 post-training:** the 135M/360M SFT set (smol-smoltalk) deliberately *removed* function-calling tasks and hard MagPie-Ultra examples [V]. This suggests HF judged those too hard for the sizes. — [SmolLM2 paper](https://arxiv.org/html/2502.02737v1)

### Inferences
- **Tool-call format:** use one schema everywhere, from mid-training through SFT. Tools are listed as JSON Schema in the system turn, and calls are emitted as `<tool_call>{"name":..., "arguments":{...}}</tool_call>` (the Hermes / Qwen-style convention). Tool results come back in a separate `tool` role whose tokens are **masked from the loss**.
  - Mixing the xLAM, Glaive, ToolACE and Hermes datasets in their native formats would waste a tiny model's capacity. Convert them all to one format.
  - At inference, a JSON grammar or constrained decoder (supported by llama.cpp GBNF) removes most syntax failures at 157M.
- **Fake code outputs:** this follows from SFT data where assistants show program output inline. Fix it in the data:
  1. Rewrite such examples so the assistant emits code, calls a `python` tool, receives the real output in a loss-masked tool turn, then summarizes.
  2. Remove or rewrite remaining examples where the assistant "prints" outputs it never ran.
  - Real outputs can be produced cheaply by running the code on CPU locally; no model compute is needed.
- **Realistic V4 targets** for a 157M model: BFCL *simple / multiple / parallel AST* categories and When2Call-style abstention. Multi-turn agentic BFCL is unrealistic. The 1-1.5B models above score only 15-36% there.
- **Data sizes:** the full tool corpora (xLAM-60k, ToolACE ~11k, When2Call train, Hermes FC v1, Glaive FC v2 subsets) together come to well under 0.2B tokens [inference from sample counts]. Cost is negligible; the constraint is format cleaning.

### Gaps
- No verified BFCL number for any model under ~500M. Current BFCL V4 leaderboard rows were not fetched directly.
- No source found giving HumanEval or MBPP for SmolLM2-135M or Gemma 3 270M.

---

## Q4. Knowledge distillation: what is feasible for Kestrel on Colab?

### Takeaway
Logit distillation is the strongest published lever for small models: Gemma 2/3, MobileLLM-Pro, and the distillation scaling laws all point that way. **Kestrel's custom SuperBPE tokenizer blocks standard same-vocab top-k logit KD from any off-the-shelf teacher.**

Feasible options, in order:
1. Data-level distillation: teacher-written synthetic corpora, plus MiniPLM-style teacher-guided reweighting, which needs no tokenizer match.
2. Sequence-level / on-policy distillation in post-training.
3. Cross-tokenizer logit losses (ULD-style), which is riskier.

### Cited Findings
- **Distillation scaling laws** (Busbridge et al., Apple; ICML 2025) [V]:
  - Distillation beats supervised pretraining *only* when a teacher already exists (or many students will be made), and only up to a compute level that grows predictably with student size.
  - If the teacher must also be trained for a single student, use supervised learning.
  - A teacher that is too strong can produce a worse student (the capacity gap).
  - Slides claim recipes up to ~3x more efficient than supervised learning, with the gap vanishing at large compute.
  - — [arXiv 2502.08606](https://arxiv.org/abs/2502.08606); [Apple ML page](https://machinelearning.apple.com/research/distillation-scaling-laws)
- **MiniPLM** (ICLR 2025) [V]:
  - Offline teacher inference; "Difference Sampling" reweights the pretraining corpus by teacher-vs-small-reference probability differences, and the student then pretrains normally.
  - Works across tokenizers (Qwen teacher -> Llama3.1 / Mamba students). Students of 200M / 500M / 1.2B with a 1.8B teacher.
  - The paper's Fig. 2 notes that at matched FLOPs, standard KD variants performed similar to or worse than plain pretraining.
  - — [arXiv 2410.17215](https://arxiv.org/abs/2410.17215); [code](https://github.com/thu-coai/MiniPLM)
- **MobileLLM-Pro:** logit KD from Llama 4-Scout during pretraining, plus positional distillation for long context [V]. — [arXiv 2511.06719](https://arxiv.org/pdf/2511.06719)
- **Gemma 2:** small models were trained with KD from a larger teacher instead of next-token CE. The report's ablation shows a 2B model distilled from a 7B beating the same 2B trained from scratch over 500B tokens [K]. — [Gemma 2 report, arXiv 2408.00118](https://arxiv.org/abs/2408.00118)
- **On-policy distillation** (Thinking Machines, Oct 2025) [V]:
  - The student samples; the teacher grades every token via per-token reverse KL.
  - Replicates Qwen3's reasoning result at "a fraction of the cost of RL". The ~10x-cheaper-than-RL figure comes from secondary sources.
  - Reverse KL is mode-seeking and can reduce diversity.
  - — [Thinking Machines blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- **Other KD methods** [K]:
  - [MiniLLM (reverse-KL), arXiv 2306.08543](https://arxiv.org/abs/2306.08543)
  - [DistiLLM (skew KL), arXiv 2402.03898](https://arxiv.org/abs/2402.03898)
  - [Universal Logit Distillation (cross-tokenizer), arXiv 2402.12030](https://arxiv.org/abs/2402.12030)

### Inferences
- **Online logit KD is a poor trade on this budget.** A 1.7B teacher forward pass costs ~2 x 1.7B = 3.4 GFLOP/token. A 157M student training step costs ~6 x 157M ~ 0.94 GFLOP/token (more with the R=2 loop). Online KD would therefore cut tokens per unit roughly 3-4x. Per the scaling law, that only pays if per-token gains exceed the lost tokens. That is unproven at this scale and inconsistent with the "many more tokens" goal.
- **Offline top-k logit storage** is cheap on disk if the tokenizer matched:
  - With vocab < 65,536, a uint16 index plus an fp16 value is 4 bytes per entry.
  - Top-32 is ~128 B/token, about 128 GB per 1B tokens; top-8 is ~32 GB per 1B tokens. This fits the 5 TB Drive.
  - But the teacher pass costs as much compute as online KD, and **no public teacher uses Kestrel's tokenizer**.
  - The only same-tokenizer teacher would be a larger in-house Kestrel (K-Mini), and training that is outside the budget. Defer.
- **Recommended distillation for V4:**
  - (a) Spend the token budget on teacher-generated corpora that already exist: Cosmopedia v2, Nemotron-CC synthetic, Ultra-FineWeb-L3, smoltalk, and the OpenCoder SFT/annealing data. This is sequence-level distillation from 7B-70B teachers at zero generation cost.
  - (b) Optionally, MiniPLM-style reweighting. One teacher pass (e.g., Qwen3-1.7B) plus a reference-model pass over a candidate pool scores documents, and the top fraction is kept. This needs no tokenizer match. Cost: a teacher forward pass over the pool, roughly 0.5-1 unit-month per ~1-2B scored tokens (estimate). Only do it if the pilot in Q8 shows gains.
  - (c) In post-training, on-policy distillation is the most promising preference-free method. Cross-tokenizer on-policy distillation requires re-tokenizing student samples into teacher text, which is workable because it operates on decoded text. A sequence-level approximation (teacher rewrites or scores student samples) is simpler.

### Gaps
- No published result for cross-tokenizer KD at the ~150M scale with SuperBPE students.
- MiniPLM's exact downstream numbers were not retrieved.

---

## Q5. Optimizers, schedules, and midtraining

### Takeaway
- **Schedule:** keep AdamW and WSD as the base. WSD is what makes a budget-limited, open-ended run workable: release a decayed branch at ~10B tokens, keep training the stable branch, and decay again at ~15-20B.
- **Optimizer:** Muon's speedup over a well-tuned AdamW is real but modest at 0.1B, and it is not consistently ahead when heavily overtrained. It is worth a matched A/B, not a blind switch.
- **Anneal:** do it on the highest-quality data mix. SmolLM2 and many others report outsized benchmark gains from this phase.

### Cited Findings
- **Wen, Hall, Ma, Liang, "Fantastic Pretraining Optimizers"** (arXiv 2509.02046; ICLR 2026) [V]:
  - 10 optimizers, 0.1B-1.2B params, 1-8x Chinchilla data.
  - Matrix optimizers (Muon, Soap) give ~1.3-1.4x over a *well-tuned* AdamW at 0.1B, shrinking to ~1.1x at 1.2B (the 1.2B figure is extrapolated).
  - Many claimed 2x speedups come from weak baselines.
  - At 130M and 16x Chinchilla, Muon was beaten by Nesterov AdamW, and Soap took over when heavily overtrained.
  - — [arXiv 2509.02046](https://arxiv.org/abs/2509.02046); [Marin W&B report](https://wandb.ai/marin-community/marin/reports/Fantastic-Optimizers-and-Where-to-Find-Them--VmlldzoxMjgzMzQ2NQ)
- **Moonlight (Moonshot):** Muon with weight decay and per-shape update scaling; ~2x compute efficiency vs AdamW (authors' claim) [K]. **Kimi K2:** MuonClip (QK-clip) for stability at scale [K]. — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982); [arXiv 2507.20534](https://arxiv.org/abs/2507.20534)
- **SmolLM3 / Smol Training Playbook** (HF, 2025-10-30) [V, mostly via secondary reading notes]:
  - Kept AdamW even though Muon and AdeMaMix reached lower loss in small ablations, because of divergence risk at 3B.
  - WSD with 2,000 warmup steps and linear decay over the final 10%; peak LR 2e-4 (3B).
  - Several small-scale ablations did not transfer to full scale.
  - — [SmolLM3 blog](https://huggingface.co/blog/smollm3); [Playbook](https://huggingfacetb-smol-training-playbook.hf.space/); [reading note](https://jianyuh.github.io/training/2025/11/29/Smol-Train.html)
- **SmolLM2-135M/360M:** WSD, 20% decay, peak LR 3e-3 [V]. — [SmolLM2 paper](https://arxiv.org/html/2502.02737v1)
- **WSD vs cosine:** WSD with a 10-20% cooldown matches cosine and allows checkpoint-and-continue [K]. — [Hägele et al., arXiv 2405.18392](https://arxiv.org/abs/2405.18392); [MiniCPM, arXiv 2404.06395](https://arxiv.org/abs/2404.06395)
- **Continued pretraining:** LR re-warming plus a small replay fraction of old data recovers from-scratch-equivalent performance [K]. — [Ibrahim et al., arXiv 2403.08763](https://arxiv.org/abs/2403.08763)

### Inferences
- **Warm-start V4 from the V3 pre-decay (stable) checkpoint** if one was saved; otherwise from V3 final with LR re-warmed. Same params and same architecture make this legal under the "same parameter count" rule, and it saves the 4.76B tokens already spent.
  - Keep ~5-10% replay of the V1/V3 distribution in the stable phase (per Ibrahim et al.).
- **Muon:** test it only as a matched-units A/B on the warm-start: ~150-200M tokens each arm, ~20 units each.
  - Apply Muon only to 2D hidden matrices. Embeddings, LM head, norms, gates, and **product-key-memory value tables** (sparse row updates) stay on AdamW.
  - Kestrel is at 3-6x Chinchilla and 0.16B params, where Wen et al. saw at most ~1.3-1.4x and sometimes no win. Switching optimizers mid-life adds risk. Adopt only if it wins by more than seed noise.
- **Decay phase length:** 10-20% of the tokens in each run segment, decaying linearly or 1-sqrt to near zero, on the anneal mix (Q8).

### Gaps
- No published Muon results for GLA / linear-attention hybrids or looped (weight-shared) cores at this scale.
- No source on how PKM memory layers interact with Muon.

---

## Q6. Post-training for tiny models: SFT, preferences, RL, reasoning, refusals

### Takeaway
At 135-360M, the published recipe is SFT on a filtered, simplified smoltalk (smol-smoltalk) plus light DPO. Kestrel's DPO result (longer answers, facts 48% -> 38%) matches the known length-exploitation failure of DPO.

Priorities for V4:
1. Better SFT data: concise answers, no unknown-fact answers, real tool outputs.
2. Refusal calibration built from the model's *own* errors.
3. On-policy distillation, or a length-normalized preference method, instead of vanilla DPO.

RL with verifiable rewards and long reasoning traces are not supported by evidence at 157M.

### Cited Findings
- **SmolLM2-135M/360M:** SFT on filtered smol-smoltalk (function calling and hard MagPie-Ultra removed), then DPO on UltraFeedback [V]. — [SmolLM2 paper](https://arxiv.org/html/2502.02737v1)
- **MobileLLM-R1-950M** reaches AIME 15.5 after reasoning post-training, at 950M params on 4.2T tokens [V]. — [arXiv 2509.24945](https://arxiv.org/html/2509.24945v3)
- **On-policy distillation** reproduced Qwen3's reasoning results at a fraction of RL cost [V]. One study found OPD followed by RL beat either alone; a 2026 preprint questions its scaling to long horizons [V, snippets]. — [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)
- **DPO length bias:** DPO increases verbosity and exploits length [K]. — [Park et al., arXiv 2403.19159](https://arxiv.org/abs/2403.19159)
- **Alternatives** [K]:
  - [SimPO, arXiv 2405.14734](https://arxiv.org/abs/2405.14734): length-normalized, reference-free.
  - [APO, arXiv 2408.06266](https://arxiv.org/abs/2408.06266): anchored objectives for controlled preference pairs.
- **SFT mixes** [K]: [Tulu 3, arXiv 2411.15124](https://arxiv.org/abs/2411.15124); smoltalk / smol-smoltalk ([SmolLM2](https://arxiv.org/html/2502.02737v1)); OpenHermes 2.5.
- **Hallucination from SFT** [K]:
  - Fine-tuning on facts the model doesn't already know is learned slowly and *increases* hallucination.
  - Unfamiliar fine-tuning examples steer models toward confident fabrication.
  - — [Gekhman et al., arXiv 2405.05904](https://arxiv.org/abs/2405.05904); [Kang et al., arXiv 2403.05612](https://arxiv.org/abs/2403.05612)
- **R-Tuning:** build a refusal set from questions the model answers wrong and train "I'm not sure" on those [K]. — [Zhang et al., arXiv 2311.09677](https://arxiv.org/abs/2311.09677)

### Inferences
- **Refusals (unsolved) and facts drop:**
  1. Run V4-base on a large closed-book QA pool (e.g., TriviaQA / NQ-open / PopQA-style questions in chat format) with greedy decoding.
  2. Label each question known / unknown.
  3. SFT on known ones with correct short answers, and on unknown ones with a calibrated refusal ("I don't know that reliably" plus an offer to search with a tool).
  4. Remove SFT examples whose factual content the base model fails on (Gekhman et al.).

  This costs base-model inference only, which is cheap at 157M.
- **Echoing questions:** typical causes are template or loss-mask errors and SFT answers that restate the question. Add a data filter: reject or trim responses whose first sentence has high n-gram overlap with the user turn. Also add Nemotron / Ultra-FineWeb QA data in pretraining (Q2).
- **Preference stage:** drop UltraFeedback DPO. If a preference stage is kept, use SimPO or APO with length-controlled pairs (chosen not longer than rejected), or on-policy distillation from a strong instruct teacher via text.
- **Small RLVR stage:** only for formats with verifiable rewards where the base model already has a non-zero pass rate: tool-call JSON validity and argument match on xLAM/When2Call items, and simple arithmetic. Rewards for chain-of-thought math at 157M will likely be too sparse.
- **Reasoning traces:** skip long thinking traces. MobileLLM-R1 needed 950M params and trillions of tokens. Short scratchpads for arithmetic or tool planning are fine.

### Gaps
- No published RLVR result for models under ~300M was found.
- No published APO / SimPO ablation at the 100-200M scale.

---

## Q7. Tokenizer and embedding share at 150M

### Takeaway
Keep the existing 49,152 SuperBPE tokenizer and tied embeddings for V4:
- The "same parameter count" rule and the warm-start both depend on it.
- ~20% of parameters in embeddings is in line with peers. SmolLM2-135M is in the same range, and Gemma 3 270M is ~63%.

### Cited Findings
- **Gemma 3 270M:** ~170M of 270M params are embeddings (262k vocab) [V]. — [Google blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- **MobileLLM:** at 125M, embedding sharing saved ~16M params at ~0.2 points average accuracy cost, and re-investing the savings in depth was a net gain. Deep-and-thin beats wide-and-shallow at sub-billion scale [K]. — [Liu et al., arXiv 2402.14905](https://arxiv.org/abs/2402.14905)
- **SuperBPE:** up to 33% fewer tokens at the same vocab, and +8.2% MMLU at 8B with matched compute [K, also summarized in repo docs/02]. — [arXiv 2503.13423](https://arxiv.org/abs/2503.13423)

### Inferences
- 49,152 x 640 ~ 31.5M params (~20% of 157M). Shrinking the vocab to reclaim parameters would break the warm start, the Roost memory store's portability, and every token-count comparison. The gain (a few M params into layers) is too small to justify that in V4.
- Confirm that the input embedding and LM head are tied. If they are not, tying frees ~31M params that can go back into layers while keeping the total fixed, but that is an architecture change for another researcher's scope.

### Gaps
- No ablation of SuperBPE at the 150M scale.

---

## Q8. Prioritized, budget-aware V4 data + training plan (synthesis)

### Takeaway
Warm-start from V3, then train within ~200 units/month:
1. **~4.5B stable-phase tokens** on a quality-weighted mix.
2. **~0.6B anneal tokens** on premium data plus instruction / tool / QA formats.
3. **~0.2B long-context tokens.**
4. A rebuilt SFT with calibrated refusals and tool-execution traces.

That reaches ~10B total in ~3.5 months. WSD lets the stable branch continue to ~15-20B in later months without restarting.

Expected gains from published ablations:
- ~0.1-0.15 nats per token doubling (Chinchilla-style fits).
- Stack-Edu-class code anneal: roughly +5 MultiPL-E points at 1.7B.
- FineMath-4+: ~2x GSM8K vs older math web.
- Edu or synthetic web: several-x token efficiency vs raw web.

All gain figures come from larger models and are directional for Kestrel.

### Cited Findings
- The source evidence for each choice is cited in Q1-Q7 above. Key anchors: [SmolLM2](https://arxiv.org/html/2502.02737v1), [Muennighoff](https://arxiv.org/abs/2305.16264), [BeyondWeb](https://arxiv.org/abs/2508.10975), [Nemotron-CC](https://arxiv.org/abs/2412.02595), [Wen et al.](https://arxiv.org/abs/2509.02046), [Distillation scaling laws](https://arxiv.org/abs/2502.08606).

### Inferences (the plan)

**Phase 0 — pilots** (~60 units, ~1 week; G4 is acceptable if wall-clock matters). Each pilot runs ~150M tokens on the warm-start, scored on val and a probe set:
- (a) Mix A (below) vs Mix A with web replaced by Nemotron-CC-HQ synthetic plus Ultra-FineWeb-L3.
- (b) AdamW vs Muon (2D matrices only).
- (c) Peak re-warm LR at 1x vs 0.5x of the V3 peak.

Adopt a change only if it beats seed noise. Run two seeds of the baseline.

**Phase 1 — stable WSD** (~4.5B tokens, ~500 units, ~2.5 months). Re-warm over ~1% of tokens, then constant LR. Token shares (Mix A):

| Source | Share | Tokens |
|---|---|---|
| Edu web: FineWeb-Edu score >=3 + DCLM-baseline (60/40 per SmolLM2) and/or Ultra-FineWeb-L2 | 35% | ~1.6B |
| Synthetic rephrased / QA web: Nemotron-CC HQ synthetic subsets, Ultra-FineWeb-L3 | 15% | ~0.7B |
| Cosmopedia v2 textbooks (V3 already used it; <=4 epochs total) | 8% | ~0.35B |
| Code: Stack-Edu (Python ~50% of code, then JS/TS, C/C++, Java, SQL, Shell), plus Python-Edu repeats <=4 epochs | 25% | ~1.1B |
| Math: FineMath-3+/4+, MegaMath-web-pro | 8% | ~0.35B |
| Encyclopedic: Wikipedia, 2-3 epochs OK — highest fact density for "thin knowledge" | 5% | ~0.2B |
| Replay of V1/V3 mix | 4% | ~0.2B |

Practical note on Stack-Edu: The Stack v2 / Stack-Edu releases on HF index files by Software Heritage blob ID, so the content must be downloaded separately (S3) [K]. If that is impractical from Colab, substitute the OpenCoder `opc-fineweb-code` / annealing corpora and StarCoderData Python.

**Phase 2 — decay / anneal** (~0.6B tokens, ~70 units). Linear decay to ~0. Mix:

| Source | Share |
|---|---|
| Highest-score edu web (FineWeb-Edu >=4) and Ultra-FineWeb-L3 QA | 30% |
| Stack-Edu Python, OpenCoder annealing corpus (algorithmic + synthetic QA) | 25% |
| FineMath-4+ | 10% |
| Cosmopedia v2 + Wikipedia | 15% |
| Instruction-formatted data in the final chat template: smol-smoltalk subset, tool-call data in the single `<tool_call>` format, When2Call, code-exec traces (tool turns masked) | 15% |
| Replay | 5% |

**Phase 3 — long context** (~0.2B tokens, ~25 units): long documents (books, code repos concatenated by file) mixed with short data. Details belong to the long-context researcher's notes.

**Phase 4 — post-training** (~20-30 units total):
1. Calibration-filtered SFT with R-Tuning-style refusals (Q6) and real tool outputs (Q3).
2. Optionally SimPO / APO with length-controlled pairs, or text-level on-policy distillation.
3. A small RLVR pass only on tool-call JSON or argument correctness.

**Budget and schedule:**
- Phases 0-4 total about 675-700 units, roughly **3.5 months at 200 units/month**. Final total is about 4.76B + 5.3B ~ **10B tokens**.
- Reserve ~10-15% of each month for evals, reruns and vision (vision is not costed here).
- **Path to ~20B:** keep the pre-decay Phase 1 checkpoint. Each further month adds ~1.7B stable tokens. Repeat a short ~0.5B anneal whenever a release is wanted (WSD branch). 20B total arrives at about month 9 (~Aug-Sep 2027).
- Expected marginal return on the 10 -> 20B step is ~0.10-0.12 nats (Chinchilla-style estimate). Most visible benchmark gains are expected from the data quality and anneal changes, not the extra tokens.
- **Use A100, not G4**, for bulk tokens: ~110 vs ~126 units per 1B tokens.

**Explicitly not recommended for V4:**
- Online logit KD (3-4x fewer tokens per unit, and no same-tokenizer teacher).
- Generating our own synthetic corpora on Colab.
- UltraFeedback DPO.
- Long chain-of-thought reasoning traces.
- Multi-token prediction (lost in V3).
- Changing the tokenizer.

### Gaps
- None of the mix percentages above come from a Kestrel-specific ablation. They are adapted from SmolLM2, MobileLLM-R1 and Nemotron-CC findings at larger scales, and should be validated by the Phase 0 pilots.
- Whether a V3 pre-decay checkpoint exists was not checked in the repo.
- The licenses of Nemotron-CC-v2 (gated) and Ultra-FineWeb-L3 were not checked.
