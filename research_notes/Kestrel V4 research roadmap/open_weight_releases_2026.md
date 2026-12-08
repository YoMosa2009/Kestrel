# Open-weight model releases of 2026 (and late 2025) and what they mean for a tiny dense model (Kestrel-Nano V4, 157M)

Research date: 2026-12-07. Method: web search plus page fetches of lab blogs, Hugging Face coverage, Sebastian Raschka's LLM Architecture Gallery and newsletter, and news outlets. **I could not fetch X (x.com) directly.** All X content below comes from news coverage that quotes posts (VentureBeat), or from labs' own blog/X launch pages as summarized by trackers. Where a source is secondary (a tracker or aggregator), I say so. Several dates differ by one to three days between sources. I note the conflicts I saw.

Primary catalog source: Raschka's gallery index (https://sebastianraschka.com/llm-architecture-gallery/llms.txt), fetched 2026-12-07. It is one curator's fact sheets, not the labs' own model cards. Layer counts and ratios in the catalog come from it unless another source is cited.

---

## Q1. Which labs released open weights in 2026, and with what architecture? (dated catalog)

### Takeaway
2026 open-weight releases converged on three patterns: (1) hybrid attention, either linear or recurrent layers (Gated DeltaNet, Kimi Delta Attention, Mamba-2, short convs) mixed with a few full or sparse attention layers at about 3:1 to 7:1, or sliding-window/global at about 3:1 to 5:1; (2) large hashed or lookup "memory" tables that sit off the compute path (DeepSeek Engram, Qwen n-gram embeddings, Gemma per-layer embeddings); and (3) from mid-2026, looped or recurrent depth (Nanbeige 4.2, Dory1.0, Inkling 2 Mini, GLM-5.4). 1M-token context became standard for flagships.

### Cited Findings

**Z.ai / Zhipu: GLM-5.x**
- **GLM-5.4 exists.** It was announced 2026-11-23 as Z.ai's "first Loop Transformer." **Its weights are NOT yet open.** Z.ai: "We plan to open-source the model weights responsibly after completing necessary safety hardening." No date or license is given. Access is currently via the GLM Coding Plan, ZCode, and Z.ai Chat. API is "coming soon." — [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice)
- GLM-5.4 architecture: 28 layers of the ~750B GLM-5 base are run twice per forward pass (weight-shared). Per-token gates control how much each iteration writes to the residual stream. Hybrid KV cache: the second pass reuses the first pass's sparse KV and adds only a local sliding window. Sparse-attention indices are also reused from the first pass. It was converted from the pretrained GLM-5 base by continued training, not trained from scratch. Context is 1M input / 128K output. Input is text, image, video, or file; output is text. — [Z.ai developer docs](https://docs.z.ai/guides/llm/glm-5.4)
- Layer layout per Raschka's gallery: "26 layers run once, 28 run twice, and 24 run once." Attention is MLA with DeepSeek Sparse Attention (DSA), with a 128-token sliding window on the second pass. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Evidence is from a 30B iso-parameter ablation, not GLM-5.4 itself. The looped 30B used about 10% more training compute than the non-looped baseline. Reported gains were about 15% on MMLU-Pro and 12% on GPQA-Diamond, with the largest gains in math, science reasoning, and long context. — [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice). Output length dropped 10–14% on GPQA-Diamond and MMLU-Pro. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4)
- Known limitations: "marathon thinking" (overly long reasoning loops), acknowledged by Z.ai. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4). There are no absolute benchmark scores, and the "2T–3T-class intelligence" claim is not explained. — [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice); [Wccftech](https://wccftech.com/z-ai-debuts-glm-5-4-with-a-novel-looped-transformer-architecture-skipping-ai-benchmarks-entirely/)
- Earlier 2026 GLM releases (open weights): GLM-5 744B-A40B (2026-02-11), GLM-5.1 (2026-04-07), GLM-5.2 (2026-06-17), all MLA + DSA, 78 layers. GLM-5.3-Flash 320B-A18B (2026-08-26) uses 3:1 KDA + MLA/DSA, 34 KDA + 11 MLA/DSA + 1 MTP. Late 2025: GLM-4.7 355B (2025-12-22). — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Thinking Machines Lab: Inkling family (new open-weight lab in 2026)**
- Inkling 975B-A41B (2026-07-15) and Inkling 2 Small 594B-A17B (2026-11-12) both use gated GQA with a learned relative-position bias and 5:1 sliding-window/global attention. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt). Inkling 2 Small is Apache 2.0 with 1M context and is multimodal. — [BeevR tracker](https://beevr.ai/blog/open-source-ai-models-november-2026)
- **Inkling 2 Mini (2026-11-20)** is 26.4B total / 3.4B active MoE, with 5.4B weight-activations per token including looping. It has 24 layers in 4 blocks of 6. The middle two blocks run **3 times**, giving 48 layer applications. Every pass receives the prelude's output. Passes 2 and 3 also receive the previous pass's output (the "message") through a learned gate. The gate **starts fully closed** (so each loop at first behaves like a non-looped model) and opens gradually, which makes looping stable to introduce during training. Cross-pass mixing is "based on Attention Residuals." — [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/)
- Inkling 2 Mini ablations: looping the middle 12 layers beat looping the last 12 on 27 of 28 evals. At step 2,000, the no-loop baseline needed 1.51–1.91× the compute to match the middle-loop loss, versus 1.24–1.36× for last-loop. A compute-matched scaling-ladder comparison found looping "over 50% more compute-efficient" (non-looped would need >1.5× the training compute to match held-out loss). The non-looped model was 7.5% cheaper to train per step. — [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/)
- Other Inkling 2 Mini techniques:
  - MoE expert pruning mid-training (384 → 128 experts), then "healing" with 1T tokens distilled from a larger Inkling.
  - NVFP4 training from pretraining through RL.
  - RL on 2.2T tokens over 2,000 steps, plus on-policy distillation.
  - A variable-loop research model (1–5 passes) kept improving on N-hop lookup out to 10 loops (2× the training maximum), and its reasoning traces were shorter with more loops (1,661 vs 3,703 tokens in one example).
  - Pretraining token count, attention type, vision-fusion method, and context-extension method are **not stated** on the blog.
  - Source: [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/)
- Attention per Raschka: gated GQA (24 Q / 8 KV), 5 sliding-window (1,024) + 1 global per block. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt). License Apache 2.0, 1M context, image input. — [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026) (the TML blog itself does not name the license).
- Conflict: secondary coverage says layers "6–17" are looped. The TML blog says blocks 2–3, i.e. layers 7–18. This is a 0- vs 1-indexing difference. — [search summary of HF/MindStudio coverage](https://huggingface.co/thinkingmachines/Inkling-2-Mini) vs [TML blog](https://thinkingmachines.ai/news/inkling-2-mini/)

**Alibaba Qwen**
- Qwen3.5 small family (0.8B, 2B, 4B, 9B) was released 2026-03-02 under Apache 2.0. The 0.8B is described as a lightweight multimodal model. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen) (secondary; I did not verify the model card). Qwen3.5 397B-A17B (2026-02-16) uses 3:1 Gated DeltaNet (GDN) : gated GQA. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Qwen3.6 35B-A3B (2026-04-15) and 27B (2026-04-22) use 3:1 GDN + gated GQA. Qwen3.8-27B dense (2026-08-14, Apache 2.0) has 48 DeltaNet + 16 gated attention layers. Qwen3.8-2.4T-A95B weights were published 2026-08-13 (secondary reports). Qwen3.8-Flash-Next 125B-A6B (2026-08-26, Qwen Community License) uses GDN + Qwen Sparse Attention (QSA) and **51B n-gram embeddings**. It is described as a preview of the Qwen4 architecture. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [search summary incl. Alibaba Cloud blog](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501)
- **Qwen4-35B-A3B (2026-12-03 per gallery; 2026-12-04 per vLLM blog), Apache 2.0.** It is a multimodal MoE with 35B total / 3B active, plus a **20B hashed n-gram embedding table** and a 2B MTP module, with native 1M context. At layer 2 the model looks up hashed bigrams and trigrams, and each token reads 16 rows. vLLM keeps the table in host memory. Attention is 3:1 GDN : QSA (30 GDN + 10 QSA). — [vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt). Some outlets report about 3.8B active. — [search summary](https://alphasignal.ai/news/alibaba-s-qwen4-35b-a3b-brings-1m-token-multimodal-ai-to-local-devices)

**DeepSeek**
- DeepSeek V4-Pro (1.6T / 49B active) and V4-Flash (284B / 13B) were released 2026-04-24, open weights, 1M context. The license is MIT per VentureBeat. Other outlets say only "permissive." — [VentureBeat](https://venturebeat.com/technology/deepseek-v4-arrives-with-near-state-of-the-art-intelligence-at-1-6th-the-cost-of-opus-4-7-gpt-5-5); [SiliconANGLE](https://siliconangle.com/2026/04/24/deepseek-open-sources-v4-large-language-model-series/)
- V4 techniques per secondary coverage:
  - mHC (Manifold-Constrained Hyper-Connections, a residual-stream scheme for stability in deep stacks).
  - **Engram**, a conditional memory that offloads static knowledge lookups to DRAM. A cited experiment found a 27B Engram model beat pure MoE at matched params and FLOPs.
  - Compressed or sparse attention (CSA/HCA) to shrink the KV cache.
  - FP8/FP4 with QAT on experts.
  - Sources: [DEV Community explainer](https://dev.to/brooks_wilson_36fbefbbae4/deepseek-v4-explained-mhc-engram-and-native-sparse-attention-powering-1m-token-context-5728); [The Register](https://www.theregister.com/2026/04/24/deepseek_v4/); [QQ News](https://news.qq.com/rain/a/20260424A04I0100). I could not check these against DeepSeek's own report.
- V4-Flash layout: 2 SWA + 21 CSA + 20 HCA with mHC. DeepSeek V4.1-Flash (2026-09-10) is a 552B backbone **+ 196B Engram**, 16B active. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Late 2025: DeepSeek V3.2 (2025-12-01), MLA + DSA. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Moonshot (Kimi)**
- Kimi K2.5 (2026-01-27) and K2.6 (2026-04-20) are 1T/32B MLA models. Kimi K3 (2026-07-27) is 2.8T/104B with 3:1 **Kimi Delta Attention (KDA, linear)** + gated MLA with NoPE. Kimi K3.1 Pro (2026-11-02 to 05; dates vary) is 2.8T/104B: 69 KDA + 24 gated MLA/DSA, 1,048,576 context, multimodal, MXFP4 QAT weights, custom license. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)

**Google: Gemma 4 (2026-04-02, Apache 2.0)**
- Gemma 4 was released under Apache 2.0 on 2026-04-02. — [Wikipedia: Gemma](https://en.wikipedia.org/wiki/Gemma_(language_model))
- Sizes: E2B (5.1B total / 2.3B effective), E4B (8B / 4.5B effective), 26B-A4B MoE, and 31B dense. Gemma 4 12B followed on 2026-06-03. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- E2B techniques:
  - **Per-Layer Embeddings (PLE).** A per-layer token lookup is combined with a projection of the normal embedding, then added as an extra residual update in each block. This adds capacity with little compute.
  - Cross-layer KV sharing across 20 layers, offset by double-wide MLPs.
  - MQA, 4:1 sliding:full, p-RoPE, QK-Norm.
  - Sources: [Raschka PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/); [fairseq2 Gemma4 docs](https://facebookresearch.github.io/fairseq2/nightly/reference/fairseq2.models.gemma4.html) (fairseq2 says PLE is E4B-only, contradicted by [NVIDIA Megatron Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/nightly/apidocs/bridge/bridge.models.gemma.modeling_gemma4.html) and Raschka)
- Audio input is supported on E2B, E4B, and 12B; text and image input across the family. — [HF model card (via search)](https://huggingface.co/google/gemma-4-E2B-it)

**Liquid AI: LFM2.5 and LFM3**
- LFM2.5 350M, 1.2B, and 8B-A1B were released 2026-05-28. The dense ones use 10 LIV-convolution + 6 GQA (QK-Norm) layers. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **LFM3 (2026-10-27).** Six open-weight models all branched from LFM3-1.7B-Base: text 1.7B (256K context), VL-2B, Audio-2B, Omni-2B, and two "decision" models. No license is named on the blog. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- LFM3 architecture: 24 layers. 13 gated short convolutions (kernel 7), 5 SWA (256-token window), 6 global attention. Head-wise sigmoid-gated attention, partial RoPE on global layers (high-frequency half only), sandwich norm, 128K vocabulary. Found by hardware-in-the-loop architecture search over 14 device/backend combinations. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- LFM3 data and training:
  - 22T pretraining tokens, with more papers, repo-level code, and math than LFM2.
  - The final 3.5T tokens are curated mid-training with agentic traces and tool calls, and also extend context to 256K.
  - SFT 1.75T tokens.
  - Mixed multi-domain RL with a length penalty.
  - **Multi-domain on-policy distillation from 6 specialist RL teachers.**
  - Agentic RL in real harnesses.
  - Source: [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- LFM3 multimodal: a separate in-house 164M conv+attention vision encoder into the shared backbone, not encoder-free early fusion. Video embeds frame pairs jointly. There is a causal streaming audio encoder, and audio output uses a 12-tokens-per-80 ms codec with parallel multi-token prediction. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)

**NVIDIA Nemotron (Mamba-2 hybrids)**
- Nemotron 3 Nano 30B-A3B (2025-12-04), Nemotron 3 Super 120B-A12B (2026-03-11), Nemotron 3 Nano 4B (2026-03-16; 4 GQA with NoPE + 21 Mamba-2 + 17 FFN), Nemotron 3 Ultra 550B-A55B (2026-06-04), Nemotron 3.5 Lightning 30B-A3B (2026-08-11), and Nemotron 3.5 Super VL 120B-A12B (2026-10-15). All are mostly Mamba-2 with a few NoPE GQA layers, and several use MTP. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Ai2 (Allen Institute)**
- OLMo 3 7B/32B (2025-11-20): QK-Norm, 3:1 SW/global. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Olmicro (2026-11-30):** five fully open base models from 275M to 2.7B, Apache 2.0. The 2.7B has 30 layers: 24 Gated DeltaNet + 6 full GQA (4:1 repeating block) with **no positional encodings**.
  - Training: 5.07T Dolma 3 tokens at 8K context, +100B mid-training, +100B to extend context to 65,536 (5.27T total).
  - Results: averages 56.5 vs SmolLM3-3B's 56.7, using fewer than half the tokens (5.27T vs 11.2T).
  - Context memory: 1.55 GiB at 64K vs about 7.5 GiB for an all-attention equivalent.
  - 1,707 training snapshots were released.
  - Sources: [search summary of Ai2 coverage](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b); [LetsDataScience](https://letsdatascience.com/news/ai2-releases-olmicro-five-fully-open-small-hybrid-language-m-d4657393); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b/)

**Others (2026 open weights, selected)**
- Nanbeige 4.1 3B (2026-02-10), **Nanbeige 4.2 3B looped (2026-07-21)**, Nanbeige 4.3 33B (2026-10-24). — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- **Dory1.0 4B (2026-10-16), looped:** 8 input + 20 shared × 2 passes + 8 output = 56 applications. Gated GQA, 3:1 SW/full. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- MiniMax: M2.5 (2026-02-12), M2.7 (2026-03-18), M3 428B (2026-06-13, MiniMax Sparse Attention), M3.1-Flash (2026-10-19), and **M4 2.74T-A66B (2026-12-03, MSA2 with shared-KV MQA)**. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Tencent:
  - Hy3-preview (2026-04-23), Hy4-preview (2026-08-28).
  - **Hy4-flash 220B (2026-11-16):** 155.5B backbone + **63.5B Engram**, multimodal.
  - Hy4 770B-A49B (2026-11-18 to 20): 1M context, 1.23B vision encoder.
  - Sources: [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)
  - WeMM-Video 2B/4B/9B/35B-A3B (2026-11-17, Apache 2.0): audio-visual understanding, about 1.2T multimodal tokens. — [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)
- Mistral: Large 3 (2025-12-02), Small 4 119B-A6.6B (2026-03-16, MLA), Large 4 1T-A52B (2026-10-29, MLA + modified DSA). — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Xiaomi MiMo: V2-Flash (2025-12-16), V2.5/V2.5-Pro (2026-04-22), V2.6 Flash/Pro-RL (2026-09-21). All GQA with 6:1 or similar SW/global. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- inclusionAI / Ant:
  - Ling 2.5/2.6 1T use Lightning (linear) attention + MLA.
  - Ling 3.0 Flash (2026-08-04) and 3.1 Flash (2026-10-13) use 5:1 or 7:1 KDA + gated MLA.
  - Ling-3.2-air 124B-A5.5B (2026-11-23, MIT) is a hybrid-linear MoE.
  - Sources: [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)
- Others:
  - Meituan LongCat-2.5 1.6T-A48B (2026-11-02 or 04, MIT, native multimodal).
  - Baidu ERNIE 5.5 Flash (2026-11-05 base / 11-23 preview, Apache 2.0, 280B-A14B, 1M context).
  - Microsoft **Aion 1.0 Instruct 2.3B dense (2026-11-18, MIT, 32K context, on-device)**.
  - Arcee Trinity Large 400B (2026-01-27).
  - StepFun Step 3.5 Flash (2026-02-01) and Step-5 Preview (2026-09-20).
  - IBM Granite 4.1 30B (2026-04-29).
  - Prime Intellect INTELLECT-3 (2025-11-26).
  - Sources: [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)

### Inferences
- "GLM 5.4 uses looped transformers" is correct. However, GLM-5.4 is **not yet open-weight** as of 2026-12-07, and its looping was retrofitted onto a 750B MoE by continued training. The closest open, documented looped designs are Inkling 2 Mini (open, 2026-11-20), Nanbeige 4.2 3B, Dory1.0 4B, and Ouro (2025).
- The labs most relevant to Kestrel's GLA-hybrid design are Qwen (GDN 3:1), Ai2 Olmicro (GDN 4:1, NoPE, small sizes), Moonshot/Ant (KDA), and Liquid (conv + SWA + global).

### Gaps
- I did not find 2026 open-weight releases from Meta (Llama), Microsoft Phi, Hugging Face SmolLM (beyond SmolLM3-3B, which predates 2026), Apple language models, Falcon, Pleias, Essential AI, or OpenAI gpt-oss successors in my searches. This is absence of evidence, not evidence of absence.
- ByteDance Seed has no 2026 Ouro successor in my results. The only Ouro entry is Ouro-Thinking 2.6B (2025-10-29).
- DeepSeek's V4 technical report was not fetched. The Engram and mHC details are from secondary sources.
- Exact licenses for LFM3 and Inkling 2 Mini were not confirmed from model cards.

---

## Q2. Small-model releases (<2B, and up to ~3B for context) and what made them strong

### Takeaway
The strongest 2026 small models get their edge from **(a) large token budgets (5T–22T+ for 1–3B)**, **(b) hybrid linear/conv + few-attention layers** for cheap long context, **(c) heavy post-training, especially multi-teacher on-policy distillation and agentic RL**, and **(d) capacity "outside the FLOPs" via lookup tables (PLE)**. There are few true sub-1B releases. Qwen3.5-0.8B, LFM2.5-350M, and the Olmicro 275M–1B models are the main ones.

### Cited Findings
- Qwen3.5-0.8B and 2B (2026-03-02, Apache 2.0). The 0.8B is multimodal. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen)
- LFM2.5-350M and LFM2.5-1.2B (2026-05-28): 10 LIV-conv + 6 GQA layers. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- LFM3-1.7B (2026-10-27):
  - Training: 22T tokens; the final 3.5T curated and agentic, with context extended to 256K in mid-training.
  - Distillation: multi-domain on-policy distillation from 6 specialist RL teachers.
  - Results: average 49.37 on Liquid's 10-benchmark suite vs 47.24 for Qwen3.5-9B (vendor-reported), e.g. BFCL v4 71.39 and IFEval 96.66. It is weaker on knowledge and code (GPQA 63.37 vs 80.40; SWE-bench Verified 43.40 vs 51.20).
  - Memory: 128K KV cache 1.6 GB vs 4.3 GB for Qwen3.5-4B.
  - Source: [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Olmicro 275M → 2.7B (2026-11-30): GDN 4:1 hybrid, NoPE, 5.27T tokens. Matches SmolLM3-3B on Ai2's average with fewer than half the tokens. — [LetsDataScience](https://letsdatascience.com/news/ai2-releases-olmicro-five-fully-open-small-hybrid-language-m-d4657393); [AI Weekly](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b)
- Gemma 4 E2B (2026-04-02) uses PLE plus cross-layer KV sharing. Compute is near 2.3B while stored parameters are 5.1B. — [Raschka PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/)
- Microsoft Aion 1.0 Instruct 2.3B (2026-11-18, MIT, 32K, 8 languages). — [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)
- Antares 1B (2026-07-21): plain GQA, 40 layers. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Small MoEs with ≤1B active: ZAYA1-8B (760M active, compressed convolutional attention, 2026-05-06) and Olala v1.0 Mini 7A1B (Mamba-3 + differential tensor-product attention, 2026-11-19). — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

### Inferences
- At 157M, Kestrel cannot match these models' token budgets (5–22T) on Colab compute. The transferable levers are architecture (hybrid linear + few global attention layers, NoPE in linear-dominant stacks), distillation from strong teachers, and curated late-stage agentic/tool data with context extension done in mid-training rather than at the end.

### Gaps
- No 2026 dense model at 100–200M with published details was found except the Olmicro small sizes. I did not obtain per-size tokens or benchmarks for the Olmicro 275M.
- Training token counts for Qwen3.5-0.8B and Gemma 4 E2B were not found.

---

## Q3. 2026 releases using looped depth, early fusion, linear-attention hybrids, memory layers, or long context at small size

### Takeaway
Looping went mainstream in H2 2026 (Nanbeige 4.2 → Dory1.0 → Inkling 2 Mini → GLM-5.4). The consistent recipe is: **loop the middle, not the ends; keep a prelude and coda; gate the cross-pass update starting near zero; two to three passes**. Memory moved toward **hashed n-gram / Engram / per-layer lookup tables**. Linear-attention hybrids (GDN, KDA, Mamba-2, short conv) are now standard down to 275M. I found **no well-documented encoder-free early-fusion small model**. Small multimodal models still use compact vision encoders feeding a shared backbone.

### Cited Findings
**Looped / recurrent depth**
- **Nanbeige4.2-3B (2026-07, open weights):**
  - 22 blocks applied twice (44 applications).
  - Two passes was the best cost/benefit; three improved quality but the extra cost was not worth it.
  - **Training from scratch beat upcycling a pretrained model.**
  - Sharing the KV cache across passes halved its size but hurt quality, so the release keeps separate caches.
  - Source: [Raschka, Ahead of AI, 2026-09-09](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)
- Ouro-Thinking 2.6B (ByteDance, 2025-10-29): 48 blocks × 4 passes with a learned exit gate. The HF implementation computes all passes. — [Raschka, Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Dory1.0 4B (2026-10-16): 8 prelude + 20 shared × 2 + 8 coda. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Inkling 2 Mini (2026-11-20): middle-12-of-24 × 3 passes. The cross-pass gate starts closed. Middle looping beat end looping on 27 of 28 evals, and looping was more than 50% more compute-efficient on the scaling ladder. — [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/)
- GLM-5.4 (2026-11-23, weights pending): 28 middle layers × 2, per-token write gates, second pass reuses first-pass sparse KV plus a small sliding window. — [Z.ai docs](https://docs.z.ai/guides/llm/glm-5.4); [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice)
- Research cited by Raschka:
  - SMELT (arXiv:2609.01343, 2026-09) loops the middle half twice in MoE models and reports 6.8–18% less training compute for equal loss.
  - "Beyond Parameters" (2025) found looping does **not** increase memorization capacity at fixed parameter count but does help multi-step reasoning.
  - Geiping et al. 2025 (arXiv:2502.05171) found HellaSwag saturates at about 8 loops while GSM8K and HumanEval keep gaining.
  - Mixture-of-Recursions found vanilla wins at the smallest scale.
  - Looping does **not** reduce the KV cache, since each pass yields new K/V.
  - Source: [Raschka, Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)
- LT2 (arXiv, 2026-05) replaces quadratic attention in looped models with linear-time variants and converts Ouro to it. — [arXiv 2605.20670 (via search summary)](https://arxiv.org/html/2605.20670). I did not fetch the full paper.

**Linear-attention / recurrent hybrids (small sizes)**
- Olmicro (275M–2.7B): 4 GDN : 1 full GQA, NoPE. — [AI Weekly](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b)
- DR-Tulu2 4B (2026-12-01): 24 GDN + 8 gated GQA, multimodal. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- LFM3: 13 short-conv + 5 SWA + 6 global. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Nemotron 3 Nano 4B: 21 Mamba-2 + 4 NoPE GQA. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)

**Memory / lookup layers**
- DeepSeek Engram (V4 family; V4.1-Flash has 196B Engram params), offloaded to DRAM. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt); [DEV explainer](https://dev.to/brooks_wilson_36fbefbbae4/deepseek-v4-explained-mhc-engram-and-native-sparse-attention-powering-1m-token-context-5728)
- Tencent Hy4-flash also uses Engram (63.5B). — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Qwen n-gram embeddings: 51B in Qwen3.8-Flash-Next, 20B in Qwen4-35B-A3B. Hashed bigram/trigram lookup at layer 2, 16 rows per token, table kept in host memory. — [vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- Gemma 4 PLE. — [Raschka PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/)

**Multimodality**
- LFM3-VL/Omni use a 164M in-house vision encoder plus an audio encoder into a shared backbone forked from one text base. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Hy4 uses a 1.23B vision encoder. — [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)
- LongCat-2.5 is described as "native multimodal MoE." — [BeevR](https://beevr.ai/blog/open-source-ai-models-november-2026)

**Long context at small size**
- LFM3-1.7B: 256K, with RULER-128K 65.56. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Olmicro: 64K, with context extension in the final 100B tokens. — [AI Weekly](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b)

### Inferences
- For Kestrel V4 (already looped plus GLA plus product-key memory), 2026 evidence supports:
  1. Restructure the loop as prelude → looped middle → coda, rather than looping everything.
  2. Add a learned cross-pass gate initialized near zero, as in Inkling 2 Mini and GLM-5.4.
  3. Expect looping to help reasoning more than knowledge. "Beyond Parameters" says it does not add memorization, so knowledge capacity must come from memory tables. A hashed n-gram table (Qwen4 style) or per-layer embeddings (Gemma style) are cheap at inference, and the parameter-count rule (157M) decides whether such tables count.
  4. Train from scratch rather than upcycle (Nanbeige finding), unless budget forces a conversion (GLM-5.4).
- The GLA state is fixed-size, so in Kestrel's hybrid only the few global-attention layers grow KV per loop. The GLM-5.4 idea of reusing first-pass KV on later passes, plus only a local window, directly targets that cost.

### Gaps
- No source describes a small (<1B) open model using **encoder-free early fusion** (raw patches embedded straight into the LM, Fuyu/Chameleon style) in 2026. Qwen4, LongCat-2.5, and Inkling 2 Mini do not document their fusion method in the sources I read.
- No published looped-model ablation below about 1B was found, other than Mixture-of-Recursions' note that vanilla wins at the smallest scale.
- Product-key memory specifically (as opposed to Engram or n-gram hashing) was not mentioned in any 2026 release I found.

---

## Q4. What researchers on X and in commentary highlight as 2026's key techniques

### Takeaway
Commentary centers on (1) **KV-cache reduction for long-context and agentic workloads** (sparse attention, linear hybrids, KV sharing), (2) **looped/recurrent depth** as the new lever after MoE, and (3) skepticism about looped-model claims that lack benchmarks (GLM-5.4). I could not read X directly. Items below are from news quoting X posts, or from researcher blogs.

### Cited Findings
- Raschka's April 2026 PyCon keynote, on trends across 50+ models, emphasizes strategies to reduce KV-cache size, tied to long-context reasoning and agent harnesses. — [Raschka keynote slides (via search summary)](https://www.sebastianraschka.com/pdf/slides/2026-04-pycon-keynote.pdf)
- Raschka (2026-09-09) treats looped transformers as the headline architectural theme. He notes The Information's unconfirmed report that the closed GPT-6 "Astra" uses recurrent depth, and he judges data and recipes as the bigger driver. — [Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)
- X reactions to GLM-5.4, as quoted by VentureBeat:
  - AICodeKing would keep it "as a reviewer for work." On KingBench 4 it was 7th, taking 431 minutes vs 109 for the leader.
  - Loktar said no open model is at Opus 5.5 level.
  - Z.ai's launch line: "Stacking parameters and memorizing data cannot solve this."
  - Source: [VentureBeat](https://venturebeat.com/ai/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice)
- Liquid AI announced LFM3 with a blog post and an X thread on 2026-10-27. — [search summary citing Liquid AI](https://www.liquid.ai/blog/lfm3); thread mirror index at [threadreaderapp](https://threadreaderapp.com/user/liquidai) (not fetched)

### Inferences
- Researcher attention in late 2026 is on "depth via reuse" plus "capacity via lookup tables" plus "cheap long context via hybrids." This lines up with Kestrel's existing direction (loop + PKM + GLA).

### Gaps
- Posts by @karpathy, @_akhaliq, @Alibaba_Qwen, @deepseek_ai, @MoonshotAI, @huggingface, and @rasbt on X could not be retrieved, because x.com was not fetchable and no mirror was tried successfully. No claims are made about their content.

---

## Q5. Synthesis: trends that matter for <1B models (Kestrel-Nano V4 at 157M)

### Takeaway
The most transferable 2026 ideas for a fixed 157M budget, in order:
1. **Prelude / looped-middle / coda depth with a zero-initialized cross-pass gate.**
2. **GDN/KDA-style delta-rule linear attention** (an upgrade over plain GLA) at 3:1 to 4:1 with a few global layers, NoPE in the global layers.
3. **Large hashed n-gram or per-layer embedding tables** for knowledge, if they fit the parameter rule.
4. **Context extension and agentic/tool data in mid-training.**
5. **Multi-teacher on-policy distillation** for post-training.
6. **A small conv+attention vision encoder** (LFM3's 164M is still larger than Kestrel), or patch embedding into the shared backbone for early fusion. The latter is undocumented at small scale in 2026.

### Cited Findings
- Delta-rule linear attention (GDN or KDA) is now the default linear layer in Qwen3.5 through Qwen4, Olmicro, Kimi K3, GLM-5.3-Flash, and Ling 3.x. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/llms.txt)
- Middle looping with gated message passing beats end looping (27/28) and is more than 50% more compute-efficient at matched compute. — [Thinking Machines blog](https://thinkingmachines.ai/news/inkling-2-mini/)
- Looping adds reasoning but not memorization. — [Raschka, Ahead of AI](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)
- Hashed n-gram tables (20B, 16 rows per token at layer 2) are served from host memory. — [vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- An 80/20 GDN/attention hybrid with NoPE matched SmolLM3-3B with fewer than half the tokens and cut 64K context memory by about 5×. — [AI Weekly](https://aiweekly.co/alerts/ai2-opens-olmicro-five-hybrid-models-from-275m-to-27b)
- Context extension plus agentic traces in the final 3.5T of 22T tokens, then MOPD from 6 specialist teachers. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Head-wise sigmoid gating on attention outputs suppresses activation outliers, which helps quantization and stability. — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)

### Inferences
- These are my inferences, not sourced claims:
  - With a hard 157M parameter cap, the biggest "intelligence per parameter" gains likely come from (i) more loop passes at inference (Inkling's variable-loop model extrapolated to 2× the training passes on N-hop tasks) and (ii) distillation-heavy data, not from new layer types.
  - Lookup-table capacity (n-gram, PLE, product-key) is the main way 2026 labs add knowledge without FLOPs. Whether it counts toward "157M" is a definitional choice to make explicit for V4.
- Expect looped-model training to cost about 1.1× per step (Z.ai 30B: about 10% more compute; Inkling: the non-looped model was 7.5% cheaper). This is relevant to the Colab A100 budget.

### Gaps
- There is no 2026 evidence at the 100–200M scale for looping, n-gram tables, or early fusion. All the evidence comes from models of 1B parameters or more, so how well it transfers to 157M is unverified.
- Several entries rely on one curator (Raschka's gallery) or on trackers (BeevR). Vendor model cards were not individually checked.
