# Modern LLM architecture components for quality per parameter: Raschka gallery review and component survey for Kestrel V4

Compiled 2026-12-07. Sources were fetched the same day. Primary sources: the gallery's machine-readable index ([llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt), "Last updated: 2026-12-07"), the per-model and per-concept `.md` pages on the same site, arXiv abstracts fetched from export.arxiv.org, and Hugging Face `config.json` files. The Kestrel baseline facts come from the local repo (`S:/AI Architecture/kestrel/config.py`, `kestrel/model.py`, at HEAD 842fc2a "V3 released as v3.0.0").

Notes on reliability:
- The gallery URL in the assignment (`sebastianraschka.com/llm-architecture`) returns HTTP 404. The live gallery is at https://sebastianraschka.com/llm-architecture-gallery/.
- Many gallery models are dated after the assistant's training cutoff (June 2026), for example Qwen4, DeepSeek V4.1, Kimi K3, Olmicro, Dory1.0 and Inkling. They are reported here as the gallery describes them. They were not independently verified against vendor model cards, except where a Hugging Face config was fetched.
- Keyword counts over the gallery come from the one-line index summaries. Some summaries leave out features (for example, the Qwen3 0.6B entry says only "GQA", although Qwen3 dense models are generally described as using QK-Norm), so treat the counts as lower bounds.

### Preamble: Kestrel V3 baseline (verified from local code, referenced by all three sections)

- `kestrel_nano()` preset: d_model 640, 5 entry + 10 core + 5 exit blocks, 10 heads, 2 KV heads (head_dim 64), d_ff 1792 (SwiGLU), PKM at block indices 7 and 14 with `pkm_n_keys=128` (16,384 slots each, values of width 640, top-k 8, tanh-gated, "born near-inert" gate 0.05), vocab 49,152, `tie_embeddings=True`. Source: `kestrel/config.py`.
- Attention placement: `is_attention_block(i) = (i+1) % 4 == 0`, so the attention blocks are indices 3, 7, 11, 15 and 19. Block 3 is in the entry stack, 7 and 11 are in the looped core, and 15 and 19 are in the exit stack. PKM sites 7 and 14 are both inside the looped core.
- GLA mixer (`GLAMixer`) already has:
  - a causal depthwise short conv (kernel 4, identity init, SiLU) before the QKV projection;
  - L2-normalized Q and K with a learned per-head q scale;
  - a per-head scalar data-dependent decay (`wg: d -> h`), which is not the per-channel gating of the original GLA;
  - a per-head output RMSNorm and a SiLU output gate (`wog`).
  It has no delta rule and is NoPE.
- Attention mixer (`AttnMixer`): GQA with parameter-free QK-RMSNorm and RoPE. It has no output gate, no sink and no bias.
- Blocks are plain Pre-Norm (RMSNorm before the mixer, MLP and PKM). There is no post-norm or sandwich norm.
- The loop has no input re-injection. The core is re-run R times, and R is sampled during training from {1,2,3} with p = (0.25, 0.5, 0.25). Each pass keeps its own recurrent state keys (`c{r}.i`). An optional MTP head exists in the config (`mtp: False`, "ablation A6").
- Parameter breakdown (inference: hand-computed from the code; it sums to about 157.4M, which matches the stated 157M):

| Part | Parameters | Share of total |
|---|---|---|
| Tied embedding (49,152 x 640) | 31.46M | 20.0% |
| 2 PKM sites (mostly 2 x 16,384 x 640 value tables) | about 21.2M | 13.5% |
| 15 GLA mixers (about 2.06M each) | 30.9M | 19.6% |
| 5 GQA mixers (983K each) | 4.9M | 3.1% |
| 20 SwiGLU MLPs (3.44M each) | 68.8M | 43.7% |

- KV cache (inference). With R=2, the attention applications per token are 1 (entry) + 2 x 2 (core) + 2 (exit) = 7. At 2 KV heads x 64 dims x K,V x 2 bytes, that is about 3.5 KiB/token in bf16 if each pass keeps its own cache. This is far smaller than any dense model in the gallery. For comparison, Gemma 3 270M is listed at 18 KiB/token and LFM2.5 350M at 12 KiB/token.

## Q1. What the Raschka gallery covers: the models, their features, and the trends, especially for small models

### Takeaway
The gallery, updated 2026-12-07, has 142 model fact sheets from GPT-2 XL (2019-11-05) to Qwen4 35B-A3B and MiniMax M4 (2026-12-03), plus 28 concept explainers.

The main 2025-2026 trends are:
- MoE at large scale.
- Hybrid stacks with a 3:1 ratio of linear-recurrent layers (Gated DeltaNet, Kimi Delta Attention, Mamba-2) to attention layers.
- Gated attention: an output sigmoid gate, in 35 of 142 models and about half of the models from the second half of 2026.
- Sliding-window plus global attention at ratios from 3:1 to 6:1, with RoPE on local layers and NoPE on global layers.
- QK-Norm.
- New in 2026:
  - KV sharing and compression;
  - sparse attention indexers;
  - widened residual streams (mHC, Gated Residuals, Attention Residuals);
  - embedding-side lookup capacity (PLE, Engram/n-gram embeddings);
  - looped depth at small scale (Nanbeige 4.2 3B, Ouro 2.6B, NVIDIA Dory1.0 4B).

Small models (4B parameters or fewer) mostly avoid MoE. They converge on conv-or-linear hybrids with only a few attention layers (LFM2/2.5/3, Granite-4.0-H, Olmicro, Nemotron 3 Nano 4B), or on dense GQA, sometimes looped.

### Cited Findings

**Gallery scope and structure**
- The gallery index lists 142 model architecture fact sheets, 28 concept explainers, a memory calculator, an active-parameter-ratio table, an attention-mechanism distribution page and a dated changelog, "Last updated: 2026-12-07" — [Gallery llms.txt index](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Each fact sheet records:
  - organization, release date and scale;
  - decoder type (dense, sparse, hybrid);
  - attention type and layer mix;
  - context window and vocabulary;
  - KV cache per token (bf16) and license;
  - a "distinctive highlight";
  - Artificial Analysis Intelligence Index scores where available;
  - pretraining token counts and post-training methods;
  - links to config.json, the tech report and a from-scratch implementation.
  Sources: [Gemma 3 270M fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m.md); [Inside the LLM Architecture Gallery, 2026-03-14](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)
- The gallery started with 93 model cards from 42 source articles when it was announced on 2026-03-14. By 2026-12-07 it had grown to 142 — [Inside the LLM Architecture Gallery](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html); [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- The 28 concept explainers cover:
  - Attention: GQA, MHA, MLA, SWA, NoPE, QK-Norm, gated attention, hybrid attention, ShortConv, cross-layer KV sharing, compressed convolutional attention, layer-wise attention budgeting.
  - Sparse attention and compression: CSA/HCA (DeepSeek V4), DeepSeek Sparse Attention, IndexShare, Qwen Sparse Attention.
  - Residual paths: Attention Residuals, Gated Residuals, mHC.
  - Other: MoE, Latent MoE, looped transformers, MTP, per-layer embeddings, PolyNorm, KV-cache math, and the AA Intelligence Index (v5.0.2 and archived v4.3.2).
  Source: [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Attention-mechanism distribution across the 142 cards** (categories overlap; per the gallery's own page; the gallery notes that it counts cards, not unique families) — [Attention Mechanism Distribution](https://sebastianraschka.com/llm-architecture-gallery/attention-mechanism-distribution/)

| Category | Cards | Share |
|---|---|---|
| GQA-family | 100 | 70.4% |
| MLA-family | 36 | 25.4% |
| Sliding-window/global patterns | 47 | 33.1% |
| DeltaNet / Lightning / Kimi Delta hybrids | 24 | 16.9% |
| DeepSeek Sparse Attention | 14 | 9.9% |
| Mamba / mLSTM recurrent layers | 9 | 6.3% |
| Cross-layer index reuse | 6 | 4.2% |
| MHA-family | 4 | 2.8% |
| CSA/HCA/CSA2 | 4 | 2.8% |
| MiniMax Sparse Attention | 3 | 2.1% |
| Qwen Sparse Attention | 2 | 1.4% |
| CCA, XSA, DiffTPA, LongCat Sparse Attention, StepFun Sparse GQA, no self-attention | 1 each | 0.7% each |

**Keyword counts over the index summaries** (my count; lower bounds) — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

| Keyword | Models (of 142) |
|---|---|
| QK-Norm / Q-K RMSNorm / Q-K L2 | 45 |
| Gated attention (gated GQA, gated MLA) | 35 |
| "sliding" | 44 |
| NoPE | 20 |
| MTP | 14 |
| Gated DeltaNet | 13 |
| Kimi Delta Attention | 9 |
| Mamba | 8 |
| Engram / n-gram embeddings | 4 |
| Short conv / LIV conv | 4 |
| Looped / shared passes | 3 |
| mHC / Gated Residuals | 2 |
| Learned sinks | 2 |

Among the 58 models dated 2026-07 to 2026-12, 29 mention gated attention, 18 mention QK-Norm and 12 mention NoPE.

**Trends Raschka draws in "The Big LLM Architecture Comparison"** (published 2025-07-19, last updated 2026-04-02 with Gemma 4 added; the WebFetch read covered sections 1-16) — [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **Core structure:** still close to GPT-2. The main changes are RoPE, GQA and SwiGLU.
- **MLA vs GQA:** DeepSeek V3/R1 uses MLA. The article cites DeepSeek-V2 ablations in which GQA underperformed MHA while MLA slightly outperformed MHA. DeepSeek V3 has 671B total parameters, 37B active and 61 blocks.
- **Normalization:**
  - OLMo 2 uses Post-Norm (RMSNorm after the attention and FFN, inside the residual) plus QK-Norm, and OLMo 3 keeps Post-Norm.
  - Gemma 3 places RMSNorm both before and after attention (pre plus post). The article notes that the ablation showed little impact on perplexity.
- **Sliding window:**
  - Gemma 3 moved from Gemma 2's 1:1 ratio to 5:1 local:global, and shrank the window from 4,096 to 1,024 tokens.
  - gpt-oss uses SWA in every other layer.
  - OLMo 3 uses 3:1 with YaRN on the global layers for 64k context.
- **NoPE:** SmolLM3 omits RoPE in every 4th layer, based on a 2023 paper that tested about 100M-parameter models. Kimi Linear uses NoPE in its MLA layers.
- **MoE and shared experts:**
  - DeepSeek V3 has 256 experts with 1 shared plus 8 routed active.
  - Qwen3 dropped Qwen2.5-MoE's shared expert; the Qwen developer reported no significant gain from it plus inference concerns.
  - gpt-oss has no shared expert (32 experts, 4 active).
  - GLM-4.5, Grok 2.5 and Qwen3-Next have one. The article calls shared experts "inconsistent".
- **gpt-oss details:** attention bias units and learned per-head attention sinks. On width vs depth, it cites a Gemma 2 9B ablation in which wider was slightly better (52.0 vs 50.8 average).
- **Small models:** Qwen3 0.6B is deeper and narrower than Llama 3 1B.
- **Gemma 3n:** adds Per-Layer Embeddings (PLE) and MatFormer for on-device use (5.44B vs 4B reported parameters).
- **Qwen3-Next (80B-A3B):** 3:1 Gated DeltaNet : gated attention. The gated attention adds an output gate, zero-centered QK-Norm and partial RoPE. Native 262k context and MTP.
- **Kimi Linear (48B-A3B):** 3:1 Kimi Delta Attention (channel-wise gating) : MLA with NoPE.
- **MiniMax-M2:** returned to full attention from M1's lightning attention, which shows the linear-vs-full trade-off is unsettled.
- **Overall:** MoE popularity rose sharply in 2025, and hybrid and linear attention are the main efficiency direction.

**Raschka's dated follow-up articles** — [Raschka LLM topic index](https://www.sebastianraschka.com/topics/large-language-models/)
- 2025-08-09: "From GPT-2 to gpt-oss".
- 2025-11-03: "Beyond Standard LLMs".
- 2025-12-02: "From DeepSeek V3 to V3.2".
- 2026-02-25: "A Dream of Spring for Open-Weight LLMs".
- 2026-03-22: "A Visual Guide to Attention Variants".
- 2026-05-16: "Recent Developments in LLM Architectures: KV Sharing, mHC, and Compressed Attention".
- 2026-06-18: "GLM-5.2 and IndexShare".
- 2026-09-02 and 2026-09-09: two pieces on OpenAI Astra and looped transformers.
- 2026-11-03: "Open October LLM Architecture Roundup".
- 2026-11-10: "From Full to Hybrid Attention in LLMs".
- 2026-11-15: "Understanding Positional Embeddings in Modern LLMs".
- 2026-11-21: "The US-China Open-Weight Feedback Loop".
- 2026-12-02: "Amazon Ergo 1.1T Architecture Notes".

**Concept explainers relevant to Kestrel**
- **Gated attention:** a sigmoid gate after SDPA and before the output projection. It does not change the KV cache or the attention complexity.
  - Used in Qwen3-Next, Qwen3.5, Trinity Large (inside a 45 local + 15 global stack with NoPE in the global layers) and Tencent Hy4.
  - The original study compared 30 variants and found the post-SDPA gate best, with fewer attention sinks, better long-context extrapolation and more stable training. It reported less than 2% extra wall-clock latency.
  - Source: [Gated Attention explainer, updated 2026-11-25](https://sebastianraschka.com/llm-architecture-gallery/gated-attention.md)
- **Looped transformers:** in the gallery, the shared layers each keep their own weights and reuse them on every pass, as in Kestrel's looped core. Source: [Looped Transformer explainer, updated 2026-11-25](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing.md)
  - Nanbeige 4.2 3B runs one 22-layer stack twice (44 applications). Its tech report says 2 passes gave the best trade-off and retained "about 75% of the token efficiency of a standard architecture". More passes added little and made training slower.
  - Ouro 2.6B has 48 shared layers x 4 passes with a learned exit gate. Its released HF code computes all passes. Reusing only the final pass's KV cache during decoding cut KV memory 4x with little loss.
  - NVIDIA Dory1.0 4B has 8 input blocks, a 20-block shared core run twice, and 8 output blocks. It re-injects the input-stack output and L2-normalizes before each pass, uses nGPT-style normalized residual updates and gated GQA, and lets the loop count change at inference.
  - Inkling 2 Mini runs layers 7-18 three times. GLM-5.4 runs layers 27-54 twice.
- **mHC:** four parallel residual streams with a doubly stochastic mixing matrix (20 Sinkhorn iterations in the V4 configs).
  - Adopted in DeepSeek V4-Pro and V4-Flash (`hc_mult=4`). V4.1 uses "Single-Pass mHC".
  - The mHC paper reports 6.7% training-time overhead at n=4 with an optimized implementation.
  - In the original hyper-connections paper, the 7B OLMo FLOPs went from 13.36G to 13.38G per token.
  - Source: [mHC explainer](https://sebastianraschka.com/llm-architecture-gallery/mhc.md)
- **Attention Residuals (Moonshot):** softmax attention over earlier sublayer outputs, using a learned pseudo-query per destination sublayer. The Block version uses about 8 blocks. It costs about 4% in training and 2% at inference. With Kimi Linear 48B-A3B trained on 1T + 400B tokens, Block AttnRes matched or beat the baseline on every reported benchmark. Source: [AttnRes explainer](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals.md)
- **Gated Residuals (Qwen3.8-Flash-Next, Qwen4):** four residual streams. "GR Read" applies element-wise sigmoid read gates over per-stream RMSNormed streams. "GR Write" applies one scalar gate per stream in the range 0 to 2. There is no mixing matrix. Source: [Gated Residuals explainer, updated 2026-12-03](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals.md)
- **Per-Layer Embeddings (Gemma 4 E2B and E4B):**
  - E2B is listed at 2.3B effective / 5.1B with embeddings; E4B at 4.5B effective / 8B.
  - A per-layer token-ID lookup plus a projection of the token embedding gives each block a slice. The block's hidden state gates the slice, and it is added as an extra residual update.
  - Raschka notes: "We have to take Google's word" that it is worthwhile, because no matched comparison is published.
  - Source: [PLE explainer, updated 2026-07-31](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings.md)
- **NoPE:**
  - SmolLM3 drops RoPE every 4th layer.
  - Tiny Aya and Arcee Trinity use RoPE only on local layers and NoPE on global layers.
  - Kimi Linear and Kimi K3 use NoPE everywhere, which "avoids RoPE retuning for long-context scaling".
  - The original 2023 NoPE evidence came from about 100M-parameter models.
  - Source: [NoPE explainer](https://sebastianraschka.com/llm-architecture-gallery/nope.md)
- **ShortConv:** causal depthwise short convolutions (kernel 4) in Kimi Linear and Inkling decoder blocks. Source: [llms.txt ShortConv entry](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Small-model fact sheets** (4B parameters or fewer, dense or hybrid)
- **Gemma 3 270M** (Google, 2025-08-14). Sources: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m.md); [Google Developers Blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
  - MQA (4 heads, 1 KV head) with QK-Norm, 5:1 sliding/global attention, 15 + 3 layers.
  - 262,144 vocabulary, 32k context, 18 KiB KV/token, 6T pretraining tokens.
  - About 170M of the 270M parameters are embeddings and about 100M are transformer blocks.
- **Qwen3 0.6B** (2025-04-28): GQA, 28 layers, 32k context, about 36T family tokens. Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-0-6b.md)
- **LFM2.5 350M** (Liquid AI, 2026-05-28): 10 double-gated LIV conv blocks + 6 GQA blocks with QK-Norm (GQA at layers 3, 6, 9, 11, 13 and 15 of 16), FFN width 4,608, vocab 65,536, 32k context, 12 KiB KV/token, 28T pretraining tokens (extended from 10T). Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-350m.md)
- **LFM2-350M** (predecessor, not in the gallery): hidden 1024, 16 layers with full attention at indices 2, 5, 8, 10, 12 and 14 (6 attention + 10 conv), conv cache length 3, 16 heads / 8 KV heads, SwiGLU, vocab 65,536. Source: [HF config.json](https://huggingface.co/LiquidAI/LFM2-350M/raw/main/config.json)
- **IBM Granite-4.0-H-350M** (not in the gallery): hidden 768, 32 layers = 28 Mamba-2 + 4 attention (at indices 10, 13, 17 and 27), `position_embedding_type: "nope"`, 12 heads / 4 KV heads, muP init and multipliers, no experts. Source: [HF config.json](https://huggingface.co/ibm-granite/granite-4.0-h-350m/raw/main/config.json)
- **Antares 1B** (Cisco, 2026-07-21, built on Granite 4.0 1B): 40 GQA layers with RoPE, tied embeddings, muP multipliers, 128k context. Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/antares-1b.md)
- **LFM3 1.7B** (2026-10-27): 13 ShortConv + 5 sliding + 6 global gated GQA layers with QK-Norm, 22 KiB KV/token. Source: [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Olmicro 2.7B** (Ai2, 2026-11-30). Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b.md)
  - Four Gated DeltaNet layers then one gated GQA layer (16 Q / 8 KV heads), repeated: 24 GDN + 6 GQA.
  - No positional encoding anywhere, even in pretraining.
  - RMSNorm before and after both the token mixer and the FFN (sandwich norm).
  - Dense SwiGLU, 100,352 vocab, 65,536 context. 5.07T tokens at 8,192 context, then 100B mid-training tokens, then 100B tokens of context extension to 64k.
- **Nemotron 3 Nano 4B** (NVIDIA, 2026-03-16): 4 GQA layers (NoPE) + 21 Mamba-2 + 17 FFN, 16 KiB KV/token. Source: [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Nanbeige 4.2 3B** (2026-07-21): 22 shared GQA layers x 2 passes, 166k vocab, 28T tokens trained from scratch as a looped model. Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-2-3b.md)
- **Dory1.0 4B** (NVIDIA, 2026-10-16): looped (8 + 20x2 + 8), gated GQA, 3:1 SWA with a 1,024 window, 262k context, 131k vocab, 6T + 300B tokens. Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory1-0-4b.md)
- **SmolLM3 3B** (2025-06-19): GQA with NoPE every 4th layer, 11.2T tokens. Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/smollm3-3b.md)
- **Tiny Aya 3.35B** (2026-02-13): 3:1 SWA. **Domyn Edge 3.93B** (2026-10-20): local layers with RoPE and 64-dim heads, global layers with NoPE and 256-dim heads. Source: [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Large-model example with the 2026 component mix — Qwen4 35B-A3B** (2026-12-03): a vision-language MoE with:
  - 3:1 Gated DeltaNet : Qwen Sparse Attention;
  - 256 routed experts (8 active) + 1 shared expert;
  - 20B of n-gram (bigram and trigram) embeddings injected at layer 2;
  - Gated Residuals with 4 streams;
  - 2B MTP;
  - 1M native context.
  Source: [fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b.md)

### Full model list (all 142 fact sheets, generated verbatim from the gallery index, newest first)
Source for every line: [Gallery llms.txt, last updated 2026-12-07](https://sebastianraschka.com/llm-architecture-gallery/llms.txt). Descriptions longer than 230 characters are cut off with "...".

1. [Qwen4 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) — Alibaba Cloud, 2026-12-03 — 35B core, 3B active (8.6% active), plus 20B n-gram embeddings and 2B MTP; 3:1 Gated DeltaNet and Qwen Sparse Attention (QSA). QSA uses 16 query heads and 2 KV heads.; 30 Gated DeltaNet + 10 QSA; KV/token 20.625 KiB
2. [MiniMax M4 2.74T-A66B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m4-2-74t-a66b/) — MiniMax, 2026-12-03 — 2.74T total, 66B active (2.4% active); MiniMax Sparse Attention 2 (MSA2) with shared-KV MQA and a pooled index; 68 MSA2; 4 dense FFN + 64 MoE; KV/token 38.25 KiB
3. [OpenEuroLLM Prelude 9B](https://sebastianraschka.com/llm-architecture-gallery/models/openeurollm-prelude-9b/) — OpenEuroLLM, 2026-12-02 — 9.095B total; GQA with 32 query heads, 8 KV heads, and QK-Norm; 36 GQA; KV/token 144 KiB
4. [InfiX-V1 209B-A14B](https://sebastianraschka.com/llm-architecture-gallery/models/infix-v1-209b-a14b/) — InfiX, 2026-12-01 — 209B total, 14B active (6.7% active); Grouped-query attention with Q/K RMSNorm, partial RoPE, and a learned attention sink per query head; 30 sliding-window GQA + 12 full GQA; KV/token 174 KiB
5. [DR-Tulu2 4B](https://sebastianraschka.com/llm-architecture-gallery/models/dr-tulu2-4b/) — Ai2, 2026-12-01 — 4.54B total (including the vision encoder); Gated DeltaNet and gated GQA with 16 query heads and 4 KV heads; 24 Gated DeltaNet + 8 full GQA; KV/token 32 KiB
6. [Amazon Ergo 1.1T-A55B](https://sebastianraschka.com/llm-architecture-gallery/models/amazon-ergo-1-1t-a55b/) — Amazon, 2026-12-01 — 1.1T total, 55B active (5.0% active); GQA with 64 query heads, 8 KV heads, and Q/K RMSNorm. Local layers use RoPE and global layers use NoPE.; 48 sliding-window GQA + 16 global GQA; KV/token 256 KiB
7. [Olmicro 2.7B](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b/) — Ai2, 2026-11-30 — 2.69B parameters (2.53B non-embedding); Gated DeltaNet and gated GQA with 16 query heads and 8 KV heads; 24 Gated DeltaNet + 6 full GQA; KV/token 24 KiB
8. [GigaChat 4 708B-A41B](https://sebastianraschka.com/llm-architecture-gallery/models/gigachat-4-708b-a41b/) — Sber, 2026-11-26 — 708B total, 41B active (5.8% active); Gated DeltaNet and gated MLA with DeepSeek Sparse Attention; 48 Gated DeltaNet + 16 gated MLA/DSA, plus 1 recurrent MTP layer; KV/token 22 KiB
9. [GLM-5.4](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/) — Z.ai, 2026-11-23 — ~750B total; Multi-head latent attention (MLA) with DeepSeek Sparse Attention and a 128-token sliding window on the second pass; 26 layers run once, 28 run twice, and 24 run once; KV/token 93 KiB
10. [Tencent Hy4 770B-A49B](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-770b-a49b/) — Tencent, 2026-11-20 — 770B backbone, 49B active (6.4% active), plus a 3.3B DFly2 drafter; Gated MLA with DeepSeek Sparse Attention and cross-layer index reuse (IndexCache); 78 gated MLA/DSA layers (1 dense FFN + 77 MoE); KV/token 93 KiB
11. [Inkling 2 Mini](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/) — Thinking Machines Lab, 2026-11-20 — 26.4B total, 3.4B unique active (12.9% active), 5.4B weight activations per token; Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads; 5 sliding-window (1,024 tokens) + 1 global GQA per block; KV/toke...
12. [Olala v1.0 Mini 7A1B](https://sebastianraschka.com/llm-architecture-gallery/models/olala-v1-0-mini-7a1b/) — OVHai LLM (OVHcloud), 2026-11-19 — 6.8B total, ~1B active (~14.7% active); Differential tensor-product attention (DiffTPA) with 36 signal heads, 12 noise heads, and a gated output; 29 Mamba-3 + 7 DiffTPA; KV/token 15.3125 KiB
13. [Marin Mochi 535B-A23B](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/) — Open Athena, 2026-11-17 — 535.48B total, 22.76B active non-embedding (4.3% active); Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE.; 36 sliding-window + 12 global GQA; KV/token 252...
14. [Tencent Hy4-flash 220B-A12B](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-flash-220b-a12b/) — Tencent, 2026-11-16 — 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone); Gated MLA with 512-token sliding windows and IndexPool, a variant of DeepSeek Sparse At...
15. [Datology XL 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/datology-xl-30b-a3b/) — DatologyAI, 2026-11-16 — 30.4B total, 3.26B active (10.7% active); GQA with QK-Norm and RoPE; 48 GQA; KV/token 96 KiB
16. [Inkling 2 Small](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-small/) — Thinking Machines Lab, 2026-11-12 — 594B total, 17B active (2.9% active); Gated GQA with Q/K L2 clipping and learned relative-position bias in a 5:1 sliding-window/global pattern; 40 sliding-window + 8 global GQA; KV/token 192 KiB
17. [Nous Research Arete 27B](https://sebastianraschka.com/llm-architecture-gallery/models/nous-research-arete-27b/) — Nous Research, 2026-11-06 — 27B parameters; 3:1 Gated DeltaNet and gated attention with GQA; 16 gated attention + 48 DeltaNet; KV/token 64 KiB
18. [ERNIE 5.5 Flash Base](https://sebastianraschka.com/llm-architecture-gallery/models/ernie-5-5-flash-base/) — Baidu, 2026-11-05 — 280B total, 14B active (5.0% active); Gated HCA and MLA with DeepSeek Sparse Attention, VHA, and QK-Norm; 37 HCA + 6 MLA/DSA; 1 dense FFN + 42 latent MoE; KV/token 8.54 KiB
19. [Kimi K3.1 Pro](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3-1-pro/) — Moonshot AI, 2026-11-04 — 2.8T total, 104B active (3.7% active); Kimi Delta Attention and Gated MLA with DeepSeek Sparse Attention and NoPE; 69 KDA + 24 Gated DSA; KV/token 33 KiB
20. [LongCat-2.5 1.6T-A48B](https://sebastianraschka.com/llm-architecture-gallery/models/longcat-2-5-1-6t-a48b/) — Meituan, 2026-11-02 — 1.6T total, ~48B active (3% active); MLA with LongCat Sparse Attention (LSA) and cross-layer index reuse; 38 blocks / 76 MLA + LSA sublayers; KV/token 95 KiB
21. [Mistral Large 4](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-large-4/) — Mistral AI, 2026-10-29 — 1T total, 52B active (5.2% active); MLA with modified DeepSeek Sparse Attention, index reuse, and KV sharing; 72 MLA/DSA; KV/token 80.75 KiB
22. [LFM3 1.7B](https://sebastianraschka.com/llm-architecture-gallery/models/lfm3-1-7b/) — Liquid AI, 2026-10-27 — 1.73B parameters; ShortConv plus gated GQA with QK-Norm and sliding-window/global attention; 13 ShortConv + 5 sliding-window + 6 global GQA; KV/token 22 KiB
23. [Nanbeige 4.3 33B](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-3-33b/) — BOSS Zhipin, 2026-10-24 — 33B parameters; GQA with RoPE; 52 GQA; KV/token 208 KiB
24. [Domyn Edge 3.93B](https://sebastianraschka.com/llm-architecture-gallery/models/domyn-edge-3-93b/) — Domyn, 2026-10-20 — 3.93B parameters; GQA with 32 query heads and 8 KV heads. Local layers use 64-dimensional heads with RoPE and look back 1,024 tokens. Global layers use 256-dimensional heads and NoPE.; 24 sliding-window + 12 global GQA; KV/toke...
25. [MiniMax M3.1-Flash 428B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m3-1-flash-428b/) — MiniMax, 2026-10-19 — 428B total, 23B active (5.4% active); GQA with QK-Norm and MiniMax Sparse Attention; 60 MiniMax Sparse Attention; 3 dense FFN + 57 MoE; KV/token 120 KiB
26. [Recursive Flint 40B-A2.5B](https://sebastianraschka.com/llm-architecture-gallery/models/recursive-flint-40b-a2-5b/) — Recursive, 2026-10-18 — 39.8B total, 2.5B active (6.3% active); GQA with QK-Norm, learned attention sinks, and sliding-window/global attention; 35 sliding-window + 14 global GQA; KV/token 98 KiB
27. [Reflection Beam 501B](https://sebastianraschka.com/llm-architecture-gallery/models/reflection-beam-501b/) — Reflection, 2026-10-16 — 501.3B total, 23.4B active (4.7% active); Gated GQA with QK-Norm and sliding-window/global attention; 43 sliding-window + 9 global GQA; KV/token 208 KiB
28. [Dory1.0 4B](https://sebastianraschka.com/llm-architecture-gallery/models/dory1-0-4b/) — NVIDIA, 2026-10-16 — 4B parameters; Gated GQA; 3:1 sliding-window/full, RoPE; 8 input + 20 shared × 2 passes + 8 output (56 applications); KV/token 224 KiB
29. [Nemotron 3.5 Super VL 120B-A12B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-5-super-vl-120b-a12b/) — NVIDIA, 2026-10-15 — 120B total, 12B active (10% active); Mostly Mamba-2 with eight GQA layers using NoPE; 8 GQA + 40 Mamba-2 + 40 LatentMoE; GQA + MoE MTP predictor; KV/token 8 KiB
30. [Muse Spark Open 816B-A42B](https://sebastianraschka.com/llm-architecture-gallery/models/muse-spark-open-816b-a42b/) — Meta, 2026-10-15 — 816B total, 42B active (5.1% active); Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention; 46 sliding-window + 16 global gated GQA; KV/token 248 KiB
31. [Ling 3.1 Flash](https://sebastianraschka.com/llm-architecture-gallery/models/ling-3-1-flash/) — InclusionAI, 2026-10-13 — 560B total, 25B active (4.5% active); 7:1 Kimi Delta Attention and gated MLA; 63 Kimi Delta Attention + 9 gated MLA + 1 MTP layer; KV/token 10.1 KiB
32. [Kolibri-1 78B](https://sebastianraschka.com/llm-architecture-gallery/models/kolibri-1-78b/) — Aleph Alpha, 2026-10-03 — 78B total, 3.46B active (4.4% active); GQA with QK-Norm and 4:1 sliding-window/global attention; 40 sliding-window + 10 global GQA; KV/token 100 KiB
33. [Naive-N0.5-Flash 309B](https://sebastianraschka.com/llm-architecture-gallery/models/naive-n0-5-flash-309b/) — NaiveAI, 2026-09-27 — 309B total, 15.5B active (5.0% active); GQA with sliding-window attention and DeepSeek Sparse Attention; 39 sliding-window + 9 GQA/DSA; KV/token 219.75 KiB
34. [Ember-1](https://sebastianraschka.com/llm-architecture-gallery/models/ember-1/) — Fireworks AI, 2026-09-23 — 2.8T total, 104B active (3.7% active); 3:1 Kimi Delta Attention and Gated MLA with NoPE; 69 KDA + 24 Gated MLA; KV/token 27 KiB
35. [Xiaomi MiMo-V2.6-Pro-RL 1.02T](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-6-pro-rl-1-02t/) — Xiaomi, 2026-09-21 — 1.02T total, 42B active (4.1% active); GQA with 6:1 sliding-window/global attention; 60 sliding-window + 10 global; KV/token 350 KiB
36. [Xiaomi MiMo-V2.6-Flash-RL 309B](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-6-flash-rl-309b/) — Xiaomi, 2026-09-21 — 309B total, 15B active (4.9% active); GQA with sliding-window/global attention; 39 sliding-window + 9 global; KV/token 217.5 KiB
37. [AliceAI-Foundation 80B-A3B-Base](https://sebastianraschka.com/llm-architecture-gallery/models/aliceai-foundation-80b-a3b-base/) — Yandex, 2026-09-21 — 80B total, 3B active (3.8% active); Kimi Delta Attention and gated GQA with 16 query heads and 2 KV heads; 36 Kimi Delta Attention + 12 gated GQA, plus 1 MTP layer; KV/token 24 KiB
38. [Step-5 Preview 600B](https://sebastianraschka.com/llm-architecture-gallery/models/step-5-preview-600b/) — StepFun, 2026-09-20 — 600B total, 27B active (4.5% active); Gated GQA with QK-Norm and 3:1 sliding-window/sparse attention; 69 sliding-window + 23 sparse GQA + 3 MTP layers
39. [DeepSeek V4.1-Flash](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash/) — DeepSeek, 2026-09-10 — 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone); MLA-style CSA2 + SWA with cross-layer KV and sparse-index reuse; 20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA; KV/token 3.125 KiB
40. [Tencent Hy4-preview 770B-A49B](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-preview-770b-a49b/) — Tencent, 2026-08-28 — 770B backbone, 49B active (6.4% active); plus 10B MTP; Gated MLA with DeepSeek Sparse Attention and IndexCache; 78 gated MLA/DSA + 1 MTP layer; KV/token 93 KiB
41. [Qwen3.8-Flash-Next 125B-A6B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-flash-next-125b-a6b/) — Alibaba Cloud, 2026-08-26 — 125B core, 6B active (4.8% active); plus 51B n-gram embeddings and 4B MTP; 3:1 Gated DeltaNet and Qwen Sparse Attention (QSA); 12 QSA + 36 DeltaNet; KV/token 24 KiB
42. [GLM-5.3-Flash](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-3-flash/) — Z.ai, 2026-08-26 — 320B total, 18B active (5.6% active); 3:1 Kimi Delta Attention (Q/K L2 normalization) and MLA with DeepSeek Sparse Attention; 34 KDA + 11 MLA/DSA + 1 MTP layer; KV/token 11.6875 KiB
43. [Ornith 1.5 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/ornith-1-5-35b-a3b/) — Ornith, 2026-08-23 — 35B total, 3B active (8.6% active); 3:1 Gated DeltaNet and Gated Attention; 10 gated attention + 30 DeltaNet; KV/token 20 KiB
44. [Qwen3.8 27B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-27b/) — Alibaba Cloud, 2026-08-14 — 27B parameters; 3:1 Gated DeltaNet and gated attention with GQA; 16 gated attention + 48 DeltaNet; KV/token 64 KiB
45. [Nemotron 3.5 Lightning 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-5-lightning-30b-a3b/) — NVIDIA, 2026-08-11 — 30B total, 3B active (10% active); Mostly Mamba-2 with six GQA layers using NoPE; 6 GQA + 23 Mamba-2 + 23 MoE; GQA + MoE MTP predictor; KV/token 6 KiB
46. [Muse Glimmer 30B](https://sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-30b/) — Meta, 2026-08-10 — 29.6B parameters (including perception encoder); Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention; 39 sliding-window + 13 global gated GQA; KV/token 52 KiB
47. [Ling 3.0 Flash](https://sebastianraschka.com/llm-architecture-gallery/models/ling-3-0-flash/) — InclusionAI, 2026-08-04 — 124B total, 5.1B active (4.1% active); 5:1 Kimi Delta Attention and gated MLA; 35 Kimi Delta Attention + 7 gated MLA + 1 MTP layer; KV/token 7.9 KiB
48. [Kimi K3](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3/) — Moonshot AI, 2026-07-27 — 2.8T total, 104B active (3.7% active); 3:1 Kimi Delta Attention and Gated MLA with NoPE; 69 KDA + 24 Gated MLA; KV/token 27 KiB
49. [Instella-MoE 16B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/instella-moe-16b-a3b/) — AMD, 2026-07-24 — 16B total, 2.8B active (17.5% active); Gated MLA with partial RoPE; 27 gated MLA (1 dense FFN + 26 MoE); KV/token 28.6875 KiB
50. [Solar Open 2](https://sebastianraschka.com/llm-architecture-gallery/models/solar-open-2/) — Upstage, 2026-07-22 — 250B total, 15B active (6% active); 3:1 Kimi Delta Attention and gated GQA with NoPE; 12 gated GQA + 36 Kimi Delta Attention; KV/token 48 KiB
51. [Nanbeige 4.2 3B](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-2-3b/) — BOSS Zhipin, 2026-07-21 — 4B total, 3B non-embedding; GQA with RoPE; 22 shared GQA layers × 2 passes; KV/token 176 KiB
52. [Motif 3 Beta](https://sebastianraschka.com/llm-architecture-gallery/models/motif-3-beta/) — Motif Technologies, 2026-07-21 — 314B total, 13B active (4.1% active); GDLA with MLA-style latent projections, RoPE, and 3:1 sliding-window/full attention; 39 sliding-window + 14 full GDLA; KV/token 530 KiB
53. [Laguna S 2.1](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-s-2-1/) — Poolside, 2026-07-21 — 118B total, 8B active (6.8% active); Gated GQA with QK-Norm and 3:1 sliding-window/global attention; 36 sliding-window + 12 global GQA; KV/token 192 KiB
54. [Antares 1B](https://sebastianraschka.com/llm-architecture-gallery/models/antares-1b/) — Cisco, 2026-07-21 — 1B parameters; GQA with RoPE; 40 GQA; KV/token 80 KiB
55. [BTL-3 27B](https://sebastianraschka.com/llm-architecture-gallery/models/btl-3-27b/) — Bad Theory Labs, 2026-07-20 — 27B base + 934 MB LoRA adapter; 3:1 Gated DeltaNet and gated attention with GQA; 16 gated attention + 48 DeltaNet; KV/token 64 KiB
56. [Inkling](https://sebastianraschka.com/llm-architecture-gallery/models/inkling/) — Thinking Machines Lab, 2026-07-15 — 975B total, 41B active (4.2% active); GQA with QK-Norm and learned relative-position bias in a 5:1 sliding-window/global pattern; 55 sliding-window + 11 global GQA; KV/token 484 KiB
57. [Soofi S 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/soofi-s-30b-a3b/) — SOOFI Consortium, 2026-07-10 — 31.6B total, 3.2B active (10.1% active); Mostly Mamba-2 with 6 GQA layers and no positional embeddings (NoPE); 6 GQA + 23 Mamba-2 + 23 MoE; KV/token 6 KiB
58. [Laguna XS 2.1](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-xs-2-1/) — Poolside, 2026-07-02 — 33B total, 3B active (9.1% active); Gated GQA with QK-Norm and 3:1 sliding-window/global attention; 30 sliding-window + 10 global GQA; KV/token 160 KiB
59. [GLM-5.2](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-2/) — Z.ai, 2026-06-17 — 744B total, 40B active (5.4% active); MLA with DeepSeek Sparse Attention and IndexShare; 78 MLA/DSA; KV/token 93 KiB
60. [VibeThinker-3B](https://sebastianraschka.com/llm-architecture-gallery/models/vibethinker-3b/) — Weibo, 2026-06-15 — 3B parameters; 8:1 GQA with RoPE; 36 GQA; KV/token 36 KiB
61. [MiniMax M3 428B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m3-428b/) — MiniMax, 2026-06-13 — 428B total, 23B active (5.4% active); GQA with QK-Norm and MiniMax Sparse Attention; 3 full GQA + 57 MiniMax Sparse Attention; KV/token 120 KiB
62. [Kimi K2.7 Code](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-7-code/) — Moonshot AI, 2026-06-12 — 1T total, 32B active (3.2% active); MLA; 61 MLA; KV/token 68.6 KiB
63. [North Mini Code 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/north-mini-code-30b-a3b/) — Cohere, 2026-06-05 — 30B total, 3B active (10% active); 8:1 GQA with 3:1 sliding-window/global attention; 36 sliding-window + 13 global GQA/MoE; KV/token 98 KiB
64. [Nemotron 3 Ultra 550B-A55B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-ultra-550b-a55b/) — NVIDIA, 2026-06-04 — 550B total, 55B active (10% active); Mostly Mamba-2 with a few GQA layers using NoPE; 12 GQA + 48 Mamba-2 + 48 MoE; KV/token 12 KiB
65. [Gemma 4 12B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-12b/) — Google, 2026-06-03 — 12B parameters; GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention; 40 sliding-window + 8 global; KV/token 330 KiB
66. [JetBrains Mellum2 Thinking 12B-A2.5B](https://sebastianraschka.com/llm-architecture-gallery/models/jetbrains-mellum2-thinking-12b-a2-5b/) — JetBrains, 2026-06-01 — 12B total, 2.5B active (20.8% active); GQA with 3:1 sliding-window/full attention; 21 sliding-window + 7 full GQA; KV/token 56 KiB
67. [LFM2.5 8B-A1B](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-8b-a1b/) — Liquid AI, 2026-05-28 — 8.3B total, 1.5B active (18.1% active); LIV convolution blocks plus GQA with QK-Norm and MoE; 18 LIV conv + 6 GQA + MoE FFNs; KV/token 12 KiB
68. [LFM2.5 350M](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-350m/) — Liquid AI, 2026-05-28 — 350M parameters; LIV convolution blocks plus GQA with QK-Norm; 10 LIV conv + 6 GQA; KV/token 12 KiB
69. [LFM2.5 1.2B](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-1-2b/) — Liquid AI, 2026-05-28 — 1.2B parameters; LIV convolution blocks plus GQA with QK-Norm; 10 LIV conv + 6 GQA; KV/token 12 KiB
70. [Command A+ 218B-A25B](https://sebastianraschka.com/llm-architecture-gallery/models/command-a-218b-a25b/) — Cohere, 2026-05-20 — 218B total, 25B active/token (11.5% active); 16:1 GQA with 3:1 sliding-window/global attention; 24 sliding-window + 8 global GQA/MoE; KV/token 128 KiB
71. [ZAYA1-8B](https://sebastianraschka.com/llm-architecture-gallery/models/zaya1-8b/) — Zyphra, 2026-05-06 — 8.4B total, 760M active/token (9% active); CCA with 4:1 GQA, RoPE, and Q/K L2 norm; 40 CCA/GQA attention + 40 top-1 MoE FFN entries; KV/token 40 KiB
72. [Granite 4.1 30B](https://sebastianraschka.com/llm-architecture-gallery/models/granite-4-1-30b/) — IBM, 2026-04-29 — 30B parameters; GQA with RoPE; 64 GQA; KV/token 256 KiB
73. [Laguna XS.2](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-xs-2/) — Poolside, 2026-04-28 — 33B total, 3B active (9.1% active); Gated GQA with QK-Norm and 3:1 sliding-window/global attention; 30 sliding-window + 10 global; KV/token 160 KiB
74. [DeepSeek V4-Pro](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-pro/) — DeepSeek, 2026-04-24 — 1.6T total, 49B active (3.1% active); MLA-style CSA/HCA with mHC; 61 CSA/HCA; KV/token 9.62 KiB
75. [DeepSeek V4-Flash](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/) — DeepSeek, 2026-04-24 — 284B total, 13B active (4.6% active); MLA-style CSA/HCA with mHC; 2 SWA-only + 21 CSA + 20 HCA; KV/token 6.72 KiB
76. [Tencent Hy3-preview 295B-A21B](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy3-preview-295b-a21b/) — Tencent, 2026-04-23 — 295B total, 21B active (7.1% active); GQA with QK-Norm; 80 GQA + 1 MTP layer; KV/token 320 KiB
77. [Ling 2.6 1T](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-6-1t/) — InclusionAI, 2026-04-23 — 1T total, 63B active (6.3% active); Lightning Attention plus MLA; 10 MLA + 70 Lightning Attention + 1 MTP layer; KV/token 11.2 KiB
78. [Xiaomi MiMo-V2.5-Pro 1.02T](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-5-pro-1-02t/) — Xiaomi, 2026-04-22 — 1.02T total, 42B active (4.1% active); GQA with 6:1 sliding-window/global attention; 60 sliding-window + 10 global; KV/token 350 KiB
79. [Xiaomi MiMo-V2.5 310B](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-5-310b/) — Xiaomi, 2026-04-22 — 310B total, 15B active (4.8% active); GQA with 8 sliding-window and 4 global KV heads. Keys have 192 dimensions and values have 128.; 39 sliding-window + 9 global; KV/token 217.5 KiB
80. [Qwen3.6 27B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-6-27b/) — Alibaba Cloud, 2026-04-22 — 27B parameters; 3:1 Gated DeltaNet and gated attention with GQA; 16 gated attention + 48 DeltaNet; KV/token 64 KiB
81. [Kimi K2.6](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-6/) — Moonshot AI, 2026-04-20 — 1T total, 32B active (3.2% active); MLA; 61 MLA; KV/token 68.6 KiB
82. [Qwen3.6 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-6-35b-a3b/) — Alibaba Cloud, 2026-04-15 — 35B total, 3B active (8.6% active); 3:1 Gated DeltaNet and gated attention with GQA; 10 gated attention + 30 DeltaNet; KV/token 20 KiB
83. [GLM-5.1](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-1/) — Z.ai, 2026-04-07 — 744B total, 40B active (5.4% active); MLA with DeepSeek Sparse Attention; 78 MLA/DSA; KV/token 107.25 KiB
84. [Gemma 4 E4B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e4b/) — Google, 2026-04-02 — 8B parameters (4.5B effective); GQA with QK-Norm, cross-layer KV sharing, p-RoPE on global layers, and 5:1 sliding-window/global attention; 35 sliding-window + 7 global; KV/token 56 KiB
85. [Gemma 4 E2B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e2b/) — Google, 2026-04-02 — 5.1B parameters (2.3B effective); Multi-query attention with QK-Norm, cross-layer KV sharing, p-RoPE on global layers, and 4:1 sliding-window/global attention; 28 sliding-window + 7 global; KV/token 18 KiB
86. [Gemma 4 31B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-31b/) — Google, 2026-04-02 — 30.7B parameters; GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention; 50 sliding-window + 10 global; KV/token 850 KiB
87. [Gemma 4 26B-A4B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-26b-a4b/) — Google, 2026-04-02 — 25.2B total, 3.8B active (15.1% active); GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention; 25 sliding-window + 5 global; KV/token 212.5 KiB
88. [MiniMax M2.7 230B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-7-230b/) — MiniMax, 2026-03-18 — 230B total, 10B active (4.3% active); GQA with QK-Norm; 62 GQA; KV/token 248 KiB
89. [Nemotron 3 Nano 4B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-nano-4b/) — NVIDIA, 2026-03-16 — 4B parameters; GQA with NoPE in 4 attention layers; 4 GQA + 21 Mamba-2 + 17 FFN; KV/token 16 KiB
90. [Mistral Small 4](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-small-4/) — Mistral AI, 2026-03-16 — 119B total, 6.63B active (5.6% active); MLA; 36 MLA; KV/token 22.5 KiB
91. [Nemotron 3 Super 120B-A12B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-super-120b-a12b/) — NVIDIA, 2026-03-11 — 120B total, 12B active (10% active); Mostly Mamba-2 with a few GQA layers using NoPE; 8 GQA + 40 Mamba-2 + 40 MoE; KV/token 8 KiB
92. [Sarvam 30B](https://sebastianraschka.com/llm-architecture-gallery/models/sarvam-30b/) — Sarvam AI, 2026-03-03 — 30B total, 2.4B active (8% active); GQA with QK-Norm; 19 GQA; KV/token 19 KiB
93. [Sarvam 105B](https://sebastianraschka.com/llm-architecture-gallery/models/sarvam-105b/) — Sarvam AI, 2026-03-03 — 105B total, 10.3B active (9.8% active); MLA with KV LayerNorm and NoPE + RoPE; 32 MLA; KV/token 36 KiB
94. [Qwen3.5 397B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/) — Alibaba Cloud, 2026-02-16 — 397B total, 17B active (4.3% active); 3:1 Gated DeltaNet and gated attention with GQA; 15 gated attention + 45 DeltaNet; KV/token 30 KiB
95. [Ling 2.5 1T](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-5-1t/) — InclusionAI, 2026-02-15 — 1T total, 63B active (6.3% active); Lightning Attention plus MLA; 10 MLA + 70 Lightning Attention; KV/token 11.2 KiB
96. [Tiny Aya 3.35B](https://sebastianraschka.com/llm-architecture-gallery/models/tiny-aya-3-35b/) — Cohere, 2026-02-13 — 3.35B parameters; GQA with 3:1 sliding-window attention; 27 sliding-window + 9 global; KV/token 72 KiB
97. [MiniMax M2.5 230B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-5-230b/) — MiniMax, 2026-02-12 — 230B total, 10B active (4.3% active); GQA with QK-Norm; 62 GQA; KV/token 248 KiB
98. [GLM-5 744B](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-744b/) — Z.ai, 2026-02-11 — 744B total, 40B active (5.4% active); MLA with DeepSeek Sparse Attention; 78 MLA/DSA; KV/token 107.25 KiB
99. [Nanbeige 4.1 3B](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-1-3b/) — BOSS Zhipin, 2026-02-10 — 3B parameters; GQA; 32 GQA; KV/token 64 KiB
100. [Step 3.5 Flash 196B](https://sebastianraschka.com/llm-architecture-gallery/models/step-3-5-flash-196b/) — StepFun, 2026-02-01 — 196B total, 11B active (5.6% active); GQA with 96 sliding-window and 64 global query heads, and 8 KV heads in each layer; 33 sliding-window + 12 global (+ 3 optional MTP layers); KV/token 180 KiB
101. [LongCat-Flash-Lite 68.5B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/longcat-flash-lite-68-5b-a3b/) — Meituan, 2026-01-28 — 68.5B total, ~3B active avg (4.4% active); MLA with RoPE + NoPE; 14 logical layers / 28 MLA sublayers; KV/token 31.5 KiB
102. [Kimi K2.5](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-5/) — Moonshot AI, 2026-01-27 — 1T total, 32B active (3.2% active); MLA; 61 MLA; KV/token 68.6 KiB
103. [Arcee AI Trinity Large 400B](https://sebastianraschka.com/llm-architecture-gallery/models/arcee-ai-trinity-large-400b/) — Arcee AI, 2026-01-27 — 400B total, 13B active (3.3% active); GQA with gated attention and 3:1 sliding-window/global attention; 45 sliding-window + 15 global; KV/token 240 KiB
104. [GLM-4.7 355B](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-7-355b/) — Z.ai, 2025-12-22 — 355B total, 32B active (9% active); GQA with QK-Norm; 92 GQA; KV/token 368 KiB
105. [Xiaomi MiMo-V2-Flash 309B](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-flash-309b/) — Xiaomi, 2025-12-16 — 309B total, 15B active (4.9% active); GQA with 8 sliding-window and 4 global KV heads. Keys have 192 dimensions and values have 128.; 39 sliding-window + 9 global; KV/token 217.5 KiB
106. [Nemotron 3 Nano 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-nano-30b-a3b/) — NVIDIA, 2025-12-04 — 30B total, 3B active (10% active); Mostly Mamba-2 with a few GQA layers using NoPE; 6 GQA + 23 Mamba-2 + 23 MoE; KV/token 6 KiB
107. [Mistral Large 3](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-large-3/) — Mistral AI, 2025-12-02 — 673B total, 41B active (6.1% active); MLA; 61 MLA; KV/token 68.6 KiB
108. [DeepSeek V3.2](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v3-2/) — DeepSeek, 2025-12-01 — 671B total, 37B active (5.5% active); MLA with DeepSeek Sparse Attention; 61 MLA/DSA; KV/token 83.875 KiB
109. [INTELLECT-3](https://sebastianraschka.com/llm-architecture-gallery/models/intellect-3/) — Prime Intellect, 2025-11-26 — 106B total, 12B active (11.3% active); GQA; 46 GQA; KV/token 184 KiB
110. [OLMo 3 7B](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-3-7b/) — Ai2, 2025-11-20 — 7B parameters; MHA with QK-Norm and 3:1 sliding-window/global attention; 24 sliding-window + 8 global; KV/token 512 KiB
111. [OLMo 3 32B](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-3-32b/) — Ai2, 2025-11-20 — 32B parameters; GQA with QK-Norm and 3:1 sliding-window/global attention; 48 sliding-window + 16 global; KV/token 256 KiB
112. [Kimi Linear 48B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-linear-48b-a3b/) — Moonshot AI, 2025-10-30 — 48B total, 3B active (6.3% active); 3:1 Kimi Delta Attention and MLA; 7 MLA + 20 Kimi Delta Attention; KV/token 7.9 KiB
113. [Ouro-Thinking 2.6B](https://sebastianraschka.com/llm-architecture-gallery/models/ouro-thinking-2-6b/) — ByteDance, 2025-10-29 — 2.6B parameters; MHA with RoPE; 48 shared MHA layers × 4 passes; KV/token 1.5 MiB
114. [MiniMax M2 230B](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-230b/) — MiniMax, 2025-10-23 — 230B total, 10B active (4.3% active); GQA with QK-Norm and partial RoPE; 62 GQA; KV/token 248 KiB
115. [Qwen3 Next 80B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-next-80b-a3b/) — Alibaba Cloud, 2025-09-09 — 80B total, 3B active (3.8% active); 3:1 Gated DeltaNet and gated attention with GQA; 12 gated attention + 36 DeltaNet; KV/token 24 KiB
116. [Grok 2.5 270B](https://sebastianraschka.com/llm-architecture-gallery/models/grok-2-5-270b/) — xAI, 2025-08-22 — 270B total, 115B active (42.6% active); GQA; 64 GQA; KV/token 256 KiB
117. [Gemma 3 270M](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m/) — Google, 2025-08-14 — 270M parameters; Multi-query attention with QK-Norm and 5:1 sliding-window/global attention; 15 sliding-window + 3 global; KV/token 18 KiB
118. [GPT-OSS 20B](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-20b/) — OpenAI, 2025-08-04 — 21B total, 3.6B active (17.1% active); GQA with alternating sliding-window and global layers; 12 sliding-window + 12 global; KV/token 48 KiB
119. [GPT-OSS 120B](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-120b/) — OpenAI, 2025-08-04 — 117B total, 5.1B active (4.4% active); GQA with alternating sliding-window and global layers; 18 sliding-window + 18 global; KV/token 72 KiB
120. [Qwen3 Coder Flash 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-coder-flash-30b-a3b/) — Alibaba Cloud, 2025-07-31 — 30B total, 3.3B active (11% active); GQA; 48 GQA; KV/token 96 KiB
121. [GLM-4.5-Air](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-5-air/) — Z.ai, 2025-07-28 — 106B total, 12B active (11.3% active); GQA; 46 GQA; KV/token 184 KiB
122. [GLM-4.5 355B](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-5-355b/) — Z.ai, 2025-07-28 — 355B total, 32B active (9% active); GQA with QK-Norm; 92 GQA; KV/token 368 KiB
123. [Kimi K2](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2/) — Moonshot AI, 2025-07-10 — 1T total, 32B active (3.2% active); MLA; 61 MLA; KV/token 68.6 KiB
124. [SmolLM3 3B](https://sebastianraschka.com/llm-architecture-gallery/models/smollm3-3b/) — Hugging Face, 2025-06-19 — 3B parameters; GQA with periodic NoPE layers; 36 GQA; KV/token 72 KiB
125. [Qwen3 8B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8b/) — Alibaba Cloud, 2025-04-28 — 8B parameters; GQA with QK-Norm; 36 GQA; KV/token 144 KiB
126. [Qwen3 4B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-4b/) — Alibaba Cloud, 2025-04-28 — 4B parameters; GQA with QK-Norm; 36 GQA; KV/token 144 KiB
127. [Qwen3 32B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-32b/) — Alibaba Cloud, 2025-04-28 — 32B parameters; GQA with QK-Norm; 64 GQA; KV/token 256 KiB
128. [Qwen3 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-30b-a3b/) — Alibaba Cloud, 2025-04-28 — 30B total, 3B active (10% active); GQA; 48 GQA; KV/token 96 KiB
129. [Qwen3 235B-A22B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-235b-a22b/) — Alibaba Cloud, 2025-04-28 — 235B total, 22B active (9.4% active); GQA with QK-Norm; 94 GQA; KV/token 188 KiB
130. [Qwen3 0.6B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-0-6b/) — Alibaba Cloud, 2025-04-28 — 0.6B parameters; GQA; 28 GQA; KV/token 112 KiB
131. [Llama 4 Maverick](https://sebastianraschka.com/llm-architecture-gallery/models/llama-4-maverick/) — Meta, 2025-04-05 — 400B total, 17B active (4.3% active); GQA with RoPE in chunked layers and NoPE in full-attention layers; 36 chunked + 12 full GQA; KV/token 192 KiB
132. [Mistral Small 3.1 24B](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-small-3-1-24b/) — Mistral AI, 2025-03-18 — 24B parameters; GQA with 32 query heads and 8 KV heads; 40 GQA; KV/token 160 KiB
133. [xLSTM 7B](https://sebastianraschka.com/llm-architecture-gallery/models/xlstm-7b/) — NXAI, 2025-03-17 — 7B parameters; No self-attention; mLSTM recurrent layers with matrix memory; 32 mLSTM; KV/token 0 B
134. [Gemma 3 27B](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-27b/) — Google, 2025-03-11 — 27B parameters; GQA with QK-Norm and 5:1 sliding-window/global attention; 52 sliding-window + 10 global; KV/token 496 KiB
135. [DeepSeek R1](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-r1/) — DeepSeek, 2025-01-20 — 671B total, 37B active (5.5% active); MLA; 61 MLA; KV/token 68.6 KiB
136. [DeepSeek V3](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v3/) — DeepSeek, 2024-12-26 — 671B total, 37B active (5.5% active); MLA; 61 MLA; KV/token 68.6 KiB
137. [Phi-4](https://sebastianraschka.com/llm-architecture-gallery/models/phi-4/) — Microsoft, 2024-12-12 — 14B parameters; GQA with RoPE; 40 GQA; KV/token 200 KiB
138. [OLMo 2 7B](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-2-7b/) — Ai2, 2024-11-25 — 7B parameters; MHA with QK-Norm; 32 MHA; KV/token 512 KiB
139. [Llama 3.2 3B](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-2-3b/) — Meta, 2024-09-25 — 3B parameters; GQA; 28 GQA; KV/token 112 KiB
140. [Llama 3.2 1B](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-2-1b/) — Meta, 2024-09-25 — 1B parameters; GQA; 16 GQA; KV/token 32 KiB
141. [Llama 3 8B](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-8b/) — Meta, 2024-04-18 — 8B parameters; GQA with RoPE; 32 GQA; KV/token 128 KiB
142. [GPT-2 XL 1.5B](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-2-xl-1-5b/) — OpenAI, 2019-11-05 — 1.5B parameters; MHA with learned absolute positional embeddings; 48 MHA; KV/token 300 KiB

### Inferences
- **Kestrel V3 already follows several gallery trends:** a hybrid of linear-recurrent and attention layers (3:1), a short conv in the recurrent mixer, QK-norm on attention, NoPE on the recurrent layers, tied embeddings, deep-and-thin layout, and looped depth. The pattern of 15 recurrent + 5 attention layers at 3:1 matches Qwen3-Next, Qwen3.5/3.6/3.8, Kimi Linear and Olmicro (4:1).
- **Main gaps between Kestrel and the late-2026 recipe:**
  1. No output gate on the softmax-attention layers. Gated attention is in about half of the H2-2026 models.
  2. No delta rule in the recurrent layers. Gated DeltaNet and Kimi Delta Attention dominate the 2026 hybrids, and no 2026 gallery model uses plain GLA.
  3. RoPE still sits on the global attention layers. The long-context trend is NoPE (or partial/p-RoPE) on global layers.
  4. No input re-injection into the loop. Dory1.0, the closest analogue, re-injects the input-stack output and L2-normalizes before each pass.
  5. A plain single residual stream. mHC, Gated Residuals and AttnRes widen or route the residual path.
- **Small-model consensus:** none of the gallery models under 2B uses MoE. Liquid, IBM, Ai2 and NVIDIA's small releases all use hybrids with 4-8 attention layers and cheap local mixers (conv or SSM). Large vocabularies are common even at small scale (Gemma 270M uses 262k, at the cost of about 63% of its parameters in embeddings).
- **Embedding-side capacity:** Engram/n-gram tables, PLE and memory layers are the 2026 way to add capacity without dense compute. Kestrel's PKM already belongs to this family.

### Gaps
- The gallery has no fact sheet for Gemma 3n (its PLE and MatFormer appear only in the Big Comparison article), Granite 4.0 nano, the original LFM2, the OLMo 3 small sizes, or MatFormer models. Granite and LFM2 details above come from HF configs instead.
- The Big Comparison article was read only through section 16, because the fetch cut off at 100k of 138k characters. Sections 17-23 (including Nemotron 3 and Gemma 4) were not read directly. The Gemma 4 details here come from the gallery fact sheets.
- The gallery does not report normalization placement (Pre, Post or sandwich) as a structured field. Norm placement is known only from the highlights (OLMo 2/3 Post-Norm, Gemma 3 pre+post, Olmicro sandwich) and the article.
- The vendor claims behind the post-June-2026 models (Qwen4, DeepSeek V4.1, Dory1.0 and others) were not checked against primary model cards in this session.

## Q2. Components that improve quality per parameter, with evidence at small scale and their parameter and compute cost

### Takeaway
The strongest evidence at or near Kestrel's scale is for:
- **Local token mixing (Canon layers / short conv):** about 30% fewer tokens for equal MMLU at 8B/1T, and GLA plus Canon matches Gated DeltaNet.
- **Value residual learning:** 16% fewer parameters / 20% less data for equal loss, in the authors' own small-scale runs.
- **Deep-thin + tied embeddings + block weight sharing** (MobileLLM at 125M-350M).

A post-SDPA sigmoid gate (1.7B dense and 15B MoE evidence) is now standard. Memory/lookup layers (Memory Layers at Scale, UltraMem, Engram) have strong evidence at 1B+ and at iso-parameter, iso-FLOP settings. Their evidence below 200M is thin.

Two components look like poor fits for a fixed 157M-parameter target:
- **MoE** improves quality per active FLOP, not per total parameter.
- **Ternary/BitNet** improves quality per bit, not per parameter. TriLMs only matched float models at 3.9B.

MTP and Differential attention have weak or size-dependent evidence.

### Cited Findings

**Gated attention: a sigmoid gate after SDPA** (Qiu et al., Qwen, arXiv 2505.06708, 2025-05-10)
- Compares more than 30 variants on 15B MoE and 1.7B dense models trained on 3.5T tokens.
- A head-specific sigmoid gate after SDPA "consistently improves performance". It improves training stability, tolerates larger learning rates and improves scaling.
- It mitigates "attention sink" and improves long-context extrapolation.
- The authors attribute the gain to adding non-linearity on top of the low-rank value/output mapping, plus query-dependent sparse gating.
- Source: [arXiv 2505.06708](https://arxiv.org/abs/2505.06708)
- Overhead is under 2% wall-clock in their setup — [Gated Attention explainer](https://sebastianraschka.com/llm-architecture-gallery/gated-attention.md)
- Gallery adoption: 35/142 cards, and 29/58 of the H2-2026 cards, including the small Olmicro 2.7B, LFM3 1.7B and Dory1.0 4B — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**QK-Norm**
- In the gallery, QK-Norm appears in OLMo 2/3, Gemma 3/4 (including 270M), Qwen3, the LFM2.5 family, MiniMax and others. The article frames it as a training-stability measure, alongside norm placement — [Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- Kestrel already has parameter-free QK-RMSNorm in `AttnMixer` and L2-normalized Q and K in GLA (local code).

**Canon layers: local token mixing** (Allen-Zhu, Physics of LMs Part 4.1, arXiv 2512.17351, 2025-12-19, NeurIPS 2025; Part 4.2, arXiv 2611.24963, 2026-11-12)
- Part 4.1 defines Canon layers as lightweight weighted sums of nearby token representations that can go into any sequence architecture. It reports gains in reasoning depth ("e.g., by 2x"), reasoning breadth and knowledge manipulation. It says Canon layers can lift NoPE to match RoPE, and linear attention to rival Mamba2 and GDN — [arXiv 2512.17351](https://arxiv.org/abs/2512.17351v1)
- Part 4.2 ran 64 from-scratch pretraining runs at 1.3-8B on 1-2T Nemotron-CC tokens. Source: [arXiv 2611.24963](https://arxiv.org/abs/2611.24963)
  - At "academic scale" (1.3B, 100B tokens), architectural differences "can all but disappear" when the models are tuned. At 1-2T tokens they become measurable.
  - Canon layers save "about 30% of pretraining tokens for the same MMLU accuracy at 8B".
  - The paper introduces GLA5 and GDN2, which add low-rank output gates to GLA and GDN.
  - With Canon, "the simplest linear model, gated linear attention, matches Gated DeltaNet and outperforms Mamba2 even at 8B/1T". Its conclusion: "the extra machinery of Gated DeltaNet and Mamba2 may do little more than mix neighboring tokens."
  - Linear models that match Transformers on benchmarks "cannot reliably retrieve information from a short 500-token context".
  - Small synthetic playgrounds (<100M parameters) predicted the large-scale differences.
- Gallery adoption of short convs: Kimi Linear and Inkling (kernel 4), LFM2/2.5/3 (LIV/ShortConv), Olmicro (ShortConv listed as a concept) — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt). Granite-4.0-H uses Mamba conv `d_conv=4` — [HF config](https://huggingface.co/ibm-granite/granite-4.0-h-350m/raw/main/config.json)

**Value residual learning / ResFormer** (arXiv 2410.17897, 2024-10-23)
- Adds a value-residual connection to the first layer's values, alongside the hidden-state residual.
- Reaches equal validation loss with "16.11% fewer model parameters and 20.3% less training data", at similar memory and compute.
- The SVFormer variant shares the first layer's values and nearly halves the KV cache, with a small penalty.
- Source: [arXiv 2410.17897](https://arxiv.org/abs/2410.17897)

**Residual-path variants**
- **Hyper-connections** (arXiv 2409.19606, 2024-09-29): replace residual connections with learnable multi-stream connections, with "significant performance improvements" in dense and MoE LLM pretraining — [arXiv 2409.19606](https://arxiv.org/abs/2409.19606). FLOPs are almost unchanged (13.36G to 13.38G for 7B OLMo) — [mHC explainer](https://sebastianraschka.com/llm-architecture-gallery/mhc.md)
- **mHC** (DeepSeek, arXiv 2512.24880, 2025-12-31): projects the HC residual mapping onto doubly stochastic matrices, which restores the identity-mapping property and fixes HC's instability at scale — [arXiv 2512.24880](https://arxiv.org/abs/2512.24880). Experiments go up to 27B, with 6.7% training overhead at n=4, and it is adopted in DeepSeek V4 — [mHC explainer](https://sebastianraschka.com/llm-architecture-gallery/mhc.md)
- **Attention Residuals** (Moonshot, arXiv 2603.15031, 2026-03-16): softmax over earlier layer outputs. It fixes PreNorm "dilution" with depth. Gains are consistent across sizes in scaling-law runs, and it improves all evaluated tasks on Kimi Linear 48B-A3B at 1.4T tokens — [arXiv 2603.15031](https://arxiv.org/abs/2603.15031). It costs about 4% in training and 2% at inference — [AttnRes explainer](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals.md)
- **LAuReL** (Google, arXiv 2411.07501, 2024-11-12): a learned augmented residual. On 1B and 4B LLM pretraining it improves downstream tasks by 2.54% to 20.05% while adding only 0.012% and 0.1% more parameters — [arXiv 2411.07501](https://arxiv.org/abs/2411.07501)

**Differential Transformer** (Microsoft, arXiv 2410.05258, 2024-10-07)
- Computes attention as the difference of two softmax maps, which cancels attention noise.
- Claims gains when scaling model size and tokens, plus better long-context, retrieval and in-context learning, less hallucination and fewer activation outliers.
- Source: [arXiv 2410.05258](https://arxiv.org/abs/2410.05258)
- Gallery adoption: only 1 of 142 (Olala v1.0 Mini 7A1B uses "DiffTPA" in 7 of 36 layers) — [Attention distribution](https://sebastianraschka.com/llm-architecture-gallery/attention-mechanism-distribution/)

**Gated DeltaNet vs GLA, and Kimi Delta Attention**
- Gated DeltaNet (arXiv 2412.06464, 2024-12-09) combines gating (fast erasure) with the delta rule (targeted updates). It "consistently surpasses" Mamba2 and DeltaNet in language modeling, in-context retrieval and long context, and hybrids with SWA improve it further — [arXiv 2412.06464](https://arxiv.org/abs/2412.06464)
- Kimi Linear (arXiv 2510.26692, 2025-10-30) uses KDA, which is GDN with finer-grained, channel-wise gating, in a 3:1 hybrid with MLA. With an identical recipe it "outperforms full MLA with a sizeable margin across all evaluated tasks". It cuts the KV cache by up to 75% and gives up to 6x decoding throughput at 1M context — [arXiv 2510.26692](https://arxiv.org/abs/2510.26692)
- Counterpoint: Canon plus GLA matches GDN at 8B/1T — [arXiv 2611.24963](https://arxiv.org/abs/2611.24963)
- Gallery: 13 GDN-hybrid and 9 KDA-hybrid cards — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- RWKV-7 (arXiv 2503.14456) generalizes the delta rule with vector-valued gating and in-context learning rates. Models span 0.19B-2.9B, and the paper claims state tracking beyond TC0 — [arXiv 2503.14456](https://arxiv.org/abs/2503.14456)

**Attention sinks**
- gpt-oss uses learned per-head attention sinks plus SWA in every other layer — [Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison); [gpt-oss model card, arXiv 2508.10925](https://arxiv.org/abs/2508.10925)
- Gallery adoption: InfiX-V1 ("a learned attention sink per query head") and Recursive Flint (learned sinks), 2 of 142 — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Gated attention reduces attention sinks on its own — [arXiv 2505.06708](https://arxiv.org/abs/2505.06708)

**MoE at small scale**
- OLMoE-1B-7B (arXiv 2409.02060) has 7B total and 1B active parameters, trained on 5T tokens. It outperforms models with similar *active* parameters — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- The smallest gallery MoE is LFM2.5 8B-A1B (8.3B total). No gallery model under 4B total uses MoE — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Qwen3 dropped the shared expert after seeing no significant gain — [Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)

**Memory layers and conditional memory**
- **Memory Layers at Scale** (Meta, arXiv 2412.09764, 2024-12-12): trainable key-value lookup that adds parameters without FLOPs. Source: [arXiv 2412.09764](https://arxiv.org/abs/2412.09764)
  - Memory-augmented models beat dense models with more than twice the compute, and beat MoE matched for both compute and parameters.
  - Gains are largest on factual tasks.
  - Scaling goes to 128B memory parameters at 1T tokens, on base models up to 8B.
- **UltraMem** (ByteDance, arXiv 2411.12364, 2024-11-19): ultra-sparse memory layers with up to 20M slots. Claims better inference speed than MoE and outperforms MoE at equal compute — [arXiv 2411.12364](https://arxiv.org/abs/2411.12364)
- **Engram / conditional memory** (DeepSeek and PKU, arXiv 2601.07372, 2026-01-12). Source: [arXiv 2601.07372](https://arxiv.org/abs/2601.07372)
  - A modernized N-gram embedding with O(1) hashed lookup, used as a second sparsity axis next to MoE.
  - A U-shaped scaling law governs the split between MoE and Engram parameters.
  - Engram-27B beats an iso-parameter, iso-FLOP MoE baseline: MMLU +3.4, CMMLU +4.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4, Multi-Query NIAH 84.2 to 97.0.
  - Mechanism: it relieves the early layers from reconstructing static knowledge, which "effectively deepen[s] the network".
  - Deterministic addressing allows prefetching from host memory.
  - Secondary coverage puts the optimum at about 20-25% of the sparse budget in Engram — [VentureBeat summary via search](https://venturebeat.com/data/deepseeks-conditional-memory-fixes-silent-llm-waste-gpu-cycles-lost-to) (not verified in the paper text).
  - 2026 adoption: DeepSeek V4.1-Flash (196B Engram), Tencent Hy4-flash (63.5B Engram), Qwen3.8-Flash-Next (51B n-gram embeddings), Qwen4 35B-A3B (20B n-gram embeddings at layer 2) — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Per-Layer Embeddings** (Gemma 3n, Gemma 4 E2B/E4B): about 2.8B of embedding-side parameters on a 2.3B-effective model. There is no public matched ablation — [PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings.md)

**Multi-token prediction** (Gloeckle et al., Meta, arXiv 2404.19737, 2024-04-30)
- n independent output heads on a shared trunk, with no extra training time.
- "The method is increasingly useful for larger model sizes."
- The 13B model solves +12% on HumanEval and +17% on MBPP.
- Helps induction heads on small algorithmic tasks.
- Up to 3x faster inference with 4-token self-speculation.
- Source: [arXiv 2404.19737](https://arxiv.org/abs/2404.19737)
- Gallery: 14 cards mention MTP, all large (for example Qwen3-Next, Qwen4, GLM-5.3-Flash, Nemotron 3.5) — [llms.txt](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Deep-thin, tied embeddings and weight sharing** (MobileLLM, Meta, arXiv 2402.14905, 2024-02-22)
- For models under 1B parameters, "architecture" matters more than the prevailing belief suggests.
- Deep-and-thin + embedding sharing + GQA gave +2.7% / +4.3% accuracy over the previous 125M / 350M state of the art.
- Immediate block-wise weight sharing (MobileLLM-LS) added +0.7% / +0.8% with no size increase and marginal latency overhead.
- Source: [arXiv 2402.14905](https://arxiv.org/abs/2402.14905)
- Counter-evidence at larger scale: a Gemma 2 9B ablation found wider slightly better (52.0 vs 50.8) — [Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- Looped models: Ouro 1.4B and 2.6B are claimed to match up to 12B models, with the advantage attributed to "knowledge manipulation", not knowledge capacity — [arXiv 2510.25741](https://arxiv.org/abs/2510.25741). Recurrent-depth scaling to 3.5B params and 800B tokens — [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)

**Vocabulary size and embedding share**
- Tao et al. (arXiv 2407.13623, 2024-07-18) trained 33M-3B models. Source: [arXiv 2407.13623](https://arxiv.org/abs/2407.13623)
  - The compute-optimal vocabulary grows with compute ("larger models deserve larger vocabularies").
  - At 3B, going from 32K to 43K vocabulary raised ARC-Challenge from 29.1 to 32.0 at equal FLOPs (2.3e21).
- Gemma 3 270M puts about 170M of 270M parameters in embeddings (262k vocabulary) — [Google Developers Blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- LFM2/2.5 small models use a 65,536 vocabulary — [LFM2-350M config](https://huggingface.co/LiquidAI/LFM2-350M/raw/main/config.json)

**Ternary and low-bit training**
- **BitNet b1.58 2B4T** (arXiv 2504.12285, 2025-04-16): a native 1.58-bit 2B model trained on 4T tokens, "on par with leading open-weight, full-precision LLMs of similar size", with large memory, energy and latency savings — [arXiv 2504.12285](https://arxiv.org/abs/2504.12285)
- **Spectra** (arXiv 2407.12327): TriLMs from 99M to 3.9B on 300B tokens. Source: [arXiv 2407.12327](https://arxiv.org/abs/2407.12327)
  - TriLMs "outperform ... for a given bit size" only "at scales exceeding one billion parameters".
  - The 3.9B TriLM matches the 3.9B float model.
- **ParetoQ** (arXiv 2502.02631): there is a learning transition between 2 and 3 bits. Ternary, 2-bit and 3-bit have comparable size-accuracy trade-offs and generally beat 4-bit and binary. A ternary 600M model beat the previous state-of-the-art ternary 3B model — [arXiv 2502.02631](https://arxiv.org/abs/2502.02631)

**MatFormer** (arXiv 2310.07707)
- Nested FFNs give elastic sub-models. An 850M MatLM yields models from 582M to 850M — [arXiv 2310.07707](https://arxiv.org/abs/2310.07707)
- Used in Gemma 3n — [Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)

### Inferences
Cost estimates for Kestrel-Nano at d=640 are hand-computed from Kestrel's code and the published component designs. They are not measured.

| Component | Added parameters | Notes |
|---|---|---|
| Elementwise post-SDPA gate | 640x640 = 409.6K per attention layer, 2.05M for 5 layers (1.3%) | |
| Head-wise gate | 640x10 = 6.4K per layer, 32K total | |
| Canon-style depthwise conv (k=4) | 2,560 per d=640 site | Adding sites to the 5 attention mixers and 20 MLPs is about 64K (0.04%). GLA mixers already have one. |
| Value residual | about 0 (one or two scalars per layer) | |
| Learnable sink logits | 10 per attention layer | |
| mHC/GR with n=4 | dynamic mapping weights of order 10^4-10^5 per sublayer (not verified at d=640) | 4x residual activations; mainly activation-memory traffic on CPU |
| MTP head | about one extra block, ~4-5M (3%) | Can be dropped at inference if only training-time quality matters |

- **MoE vs Kestrel's constraint.** For a constraint of "same total parameter count, CPU inference", MoE is the wrong lever. It trades total parameters for active compute, so at fixed total parameters it lowers active parameters per token. The gallery's small-model makers (Liquid, IBM, Ai2, NVIDIA, Google 270M) all avoid MoE below 4B total.
- **Ternary vs Kestrel's constraint.** By Spectra's evidence, ternary QAT at 157M would lower quality per parameter. It would raise quality per byte on disk and RAM. That trade only makes sense if V4 lets the parameter count grow inside the same memory budget.
- **GLA vs delta rule.** Kestrel's GLA already has the short conv that Canon 4.2 identifies as the main source of GDN's and Mamba2's edge over GLA. The marginal gain from switching to GDN is therefore likely small on standard benchmarks. The delta rule may still matter for in-context retrieval, the weakness 4.2 flags for all linear models. Kestrel's GLA uses a per-head scalar decay. KDA's evidence suggests that finer-grained (channel-wise) decay is an alternative upgrade.
- **Small-scale evidence caution.** Canon 4.2's "differences disappear at 1.3B/100B tokens" result is a warning for Kestrel. At about 157M parameters and Kestrel's token budget, many of these components may show no measurable benchmark difference. Synthetic probes (for example the Physics of LMs playgrounds, multi-hop and retrieval tasks) are the better ablation instrument at this scale.

### Gaps
- **Gated attention below 1B:** I found no paper isolating the gain at or below 200M. The Qwen evidence is 1.7B dense and 15B MoE.
- **MTP at small sizes:** the abstract says MTP helps more as models grow. I recall that the paper's scaling figure showed MTP hurting the smallest models, but I did not re-verify this from the full text this session. Treat MTP at 157M as unproven or likely neutral-to-negative for quality.
- **Differential Transformer's parameter-efficiency figure:** I did not verify the headline figure (my recollection is about 65% of size or tokens to match) from the full text. The abstract gives no number.
- **MobileLLM embedding-sharing numbers:** the per-component figures (parameter savings and accuracy deltas) were not verified beyond the abstract.
- **Value residual compatibility:** whether it works in linear-attention or GLA layers or inside looped/shared stacks was not found.
- **Engram, PLE and memory layers at sub-200M scale:** no public matched ablations were found. The Engram 20-25% allocation figure comes from secondary coverage.
- **Canon layer placements:** the A-D placement details (before attention, inside attention on Q/K/V, before MLP, inside MLP) come from my recollection of Part 4.1. They were not re-read this session.

## Q3. Which components can be added cheaply to the existing hybrid GLA + looped design, which need retraining from scratch, and how they rank by gain per compute and risk

### Takeaway
Cheap, low-risk changes, in order:
1. A head-wise or elementwise sigmoid output gate on the 5 GQA layers. It can be initialized near identity and retrofitted.
2. Value residual.
3. Canon-style short convs on the attention and MLP paths. GLA mixers already have them.
4. Loop input re-injection, as in Dory1.0.
5. NoPE or partial RoPE on the global attention layers, for V4's long context.

The best moderate-cost structural bets for a from-scratch V4:
- Reallocate lookup parameters, by moving PKM budget toward Engram-style hashed n-gram embeddings. This has untested sub-200M evidence.
- Add a delta-rule or channel-wise decay recurrent mixer.
- Add a widened or attention-routed residual path (mHC, GR, AttnRes or LAuReL).

Do not adopt MoE, ternary QAT or larger vocabularies if the goal is intelligence per parameter at 157M.

### Cited Findings
- **Gated attention:** gains plus stability, at under 2% latency. It suppresses attention sinks, which aids long-context extrapolation, and the gate sits after SDPA without changing the KV cache — [arXiv 2505.06708](https://arxiv.org/abs/2505.06708); [Gated Attention explainer](https://sebastianraschka.com/llm-architecture-gallery/gated-attention.md)
- **Canon layers:** about 30% token savings at 8B. GLA plus Canon matches GDN. Linear models still fail short-context retrieval, so softmax layers remain necessary — [arXiv 2611.24963](https://arxiv.org/abs/2611.24963)
- **Value residual:** -16.11% parameters and -20.3% data for equal loss, at similar compute — [arXiv 2410.17897](https://arxiv.org/abs/2410.17897)
- **Loop re-injection:** Dory1.0 re-injects the input-stack output plus L2 normalization before each pass, uses nGPT residuals, and allows variable loops at inference — [Looped Transformer explainer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing.md). Nanbeige found 2 passes best and more passes of little benefit — same source.
- **Looped KV cost:** Ouro's per-pass KV caches multiply memory. Reusing the last pass's cache in decoding cut memory 4x with little loss — [Looped Transformer explainer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing.md)
- **NoPE on global layers for long context:**
  - Kimi Linear and K3 (NoPE everywhere, avoiding RoPE retuning), Trinity and Tiny Aya (global NoPE) — [NoPE explainer](https://sebastianraschka.com/llm-architecture-gallery/nope.md)
  - Olmicro, a small GDN hybrid, uses no positional encoding at all, trained at 8k and extended to 64k — [Olmicro fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b.md)
  - Granite-4.0-H-350M uses NoPE — [HF config](https://huggingface.co/ibm-granite/granite-4.0-h-350m/raw/main/config.json)
- **Residual widening costs:** mHC 6.7% training overhead at n=4 — [mHC explainer](https://sebastianraschka.com/llm-architecture-gallery/mhc.md). AttnRes about 4% training / 2% inference — [AttnRes explainer](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals.md). LAuReL adds 0.012-0.1% parameters for 1B/4B gains — [arXiv 2411.07501](https://arxiv.org/abs/2411.07501)
- **Engram:** beats iso-parameter, iso-FLOP MoE at 27B, especially on reasoning and long-context NIAH. Deterministic addressing makes it prefetch-friendly — [arXiv 2601.07372](https://arxiv.org/abs/2601.07372). Memory layers beat MoE at matched compute and parameters — [arXiv 2412.09764](https://arxiv.org/abs/2412.09764)
- **Ternary below 1B:** loses to float at equal parameters — [arXiv 2407.12327](https://arxiv.org/abs/2407.12327)
- **Vocabulary:** the compute-optimal size grows with model size — [arXiv 2407.13623](https://arxiv.org/abs/2407.13623)

### Inferences

**Ranking for Kestrel V4** (expected gain per compute and risk; my judgment from the evidence above, not measured on Kestrel)

**Tier A: do first. Cheap, low risk, retrofittable or trivially included in a from-scratch run.**

1. **Sigmoid output gate on the 5 GQA mixers** (G1 placement: `o = SDPA(...) * sigmoid(x W_g)` before `wo`).
   - Cost: +6.4K parameters per layer head-wise, or +410K elementwise.
   - Retrofit: initialize the gate bias high (for example +3 to +5), so sigmoid is about 1 at the start and V3's function is roughly preserved, then continue pretraining.
   - Expected effects: better stability, fewer sinks, and better length extrapolation, which directly serves V4's longer context.
   - Kestrel's GLA mixers already have a SiLU output gate. Canon 4.2's GLA5 "low-rank output gates" is a further GLA-side option, whose details are not verified here.
2. **Loop input re-injection plus normalization** (Dory-style: add the entry-stack output, or embedding, to the state before each core pass, then normalize).
   - Cost: zero or a few parameters.
   - It targets the known instability of looped stacks without input anchoring.
   - Retrofit: possible with a zero-initialized scale on the re-injected term.
   - Also consider sharing or reusing the last pass's KV for the 2 core attention layers at inference (Ouro-style) to cut the KV cache.
3. **Value residual** (first-layer V mixed into later attention layers' V; lambda learnable, initialized at 0 for a retrofit).
   - Cost: about 0 parameters.
   - Evidence: 16% parameter-equivalent gain at small scale.
   - Risk: its interaction with GLA values and looped passes is untested. Apply it to the 5 softmax layers first, and decide whether the "first layer" means the first attention layer (index 3).
4. **Canon-style short conv on the remaining paths** (attention-mixer input and MLP input).
   - Cost: about 64K parameters.
   - Retrofit: identity initialization, exactly as GLAMixer already does.
   - Expected marginal gain is smaller than in Canon 4.2, because Kestrel's GLA blocks (75% of mixers) already have the conv.
5. **NoPE (or partial RoPE / p-RoPE) on the global GQA layers for V4's long context.**
   - Retrofit: not function-preserving. It needs continued training or context-extension training, like Olmicro's last 100B tokens.
   - Low parameter cost. Moderate risk, because the 5 RoPE layers are currently Kestrel's only explicit position source. An alternative is to keep RoPE on 1-2 layers as local sliding windows and make the rest global NoPE, following the Trinity, Tiny Aya and Domyn Edge pattern.

**Tier B: from-scratch V4. Moderate cost, moderate evidence.**

6. **Rebalance lookup parameters.** About 33.5% of Kestrel's parameters are already lookup tables: 20% tied embedding and 13.5% PKM. Options:
   - Replace one PKM site with Engram-style hashed n-gram embeddings injected early (Qwen4 injects at layer 2).
   - Or keep both, but test the parameter split with synthetic probes.
   - The evidence is all at 27B or more. It is unknown below 200M. A CPU benefit is that hashed lookups are O(1) and need no query projection or top-k, unlike PKM.
7. **Recurrent-mixer upgrade.** Either per-channel decay (true GLA / KDA-style) or the delta rule (GDN).
   - Canon 4.2 says GLA plus conv is about equal to GDN on benchmarks.
   - The delta rule's expected gain is in in-context retrieval and state tracking. That matters for agentic and long-context use, but it costs kernel work in the C# engine.
   - Run synthetic retrieval probes before committing.
8. **Residual-path upgrade: LAuReL (cheapest), AttnRes-Block, mHC, or GR.**
   - Gains are modest and consistent at 1B+, at about 2-7% compute.
   - Risk: the interaction with looping, and 4x residual-stream activations in the C# engine.
   - AttnRes has a natural mapping to Kestrel's entry/core/exit blocks (attend over block boundaries and loop passes). This is untested.
9. **Sandwich norm (pre plus post RMSNorm, as in Olmicro and Gemma 3).** It is cheap, but the Gemma 3 ablation showed little perplexity effect. Its value is mainly stability under looping and long training.

**Tier C: low priority or not recommended for "intelligence per parameter at a fixed 157M".**

10. **MTP:** keep it as an ablation (A6 already exists). Evidence suggests its value grows with size. Its main value for Kestrel may be self-speculative CPU decoding, not quality.
11. **Learnable attention sinks:** mostly redundant if gated attention is adopted. They matter more with SWA.
12. **Differential attention:** about 2x QK compute in those layers, with thin independent adoption (1 of 142 cards).
13. **MoE:** wrong lever at fixed total parameters on CPU.
14. **Ternary/BitNet QAT:** hurts per-parameter quality under 1B. Reconsider only if V4's constraint becomes memory bytes, not parameter count.
15. **Larger vocabulary:** 49,152 is already 20% of parameters. Raising it to 100k-262k would cost 30-140M more parameters at d=640, which is impossible at fixed 157M without shrinking compute layers. Early-fusion vision will add image-token vocabulary or a projector, and should be budgeted from this same pool.

**Retrofit vs retrain summary**
- Retrofittable with identity or near-identity initialization: items 1-4 and 11.
- Need continued or context-extension training: item 5.
- Best done from scratch: items 6-9 and 14. Item 7 could be distilled layer-by-layer, but that is risky.

**Where the evidence is closest to Kestrel's design**
- Olmicro 2.7B: GDN plus gated GQA, all NoPE, sandwich norm.
- LFM2.5 350M: conv plus GQA with QK-Norm, 28T tokens.
- Granite-4.0-H-350M: Mamba-2 plus 4 NoPE attention layers.
- Dory1.0 4B: looped with re-injection.
- Nanbeige 4.2 3B: 2-pass loop.

At Kestrel's size, the dominant factor across these is training-token count (LFM2.5 350M at 28T, Gemma 270M at 6T). By Canon 4.2's evidence, architecture differences only become measurable at about 1T or more tokens.

### Gaps
- No source reports these components on a looped GLA hybrid at about 150M parameters. All rankings above are extrapolations.
- The CPU latency impact in a custom C# gguf engine (gate projections, extra residual streams, hashed lookups) was not measured or found in any source.
- Early-fusion vision at under 200M parameters: no gallery model or paper in this sweep covers it. Qwen4, DR-Tulu2 and Muse Glimmer include vision, but at 4B or more.
- The Canon 4.2 GLA5/GDN2 "low-rank output gate" design was not read beyond the abstract.
