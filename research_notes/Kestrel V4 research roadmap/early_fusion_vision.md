# Early-Fusion / Native Vision for Kestrel V4 (157M GLA-hybrid, looped core)

Research date: 2026-12-07. Sources dated where known. Items marked **[prior knowledge, not re-fetched]** come from the researcher's training data (cutoff mid-2026) and were not re-checked in this session; verify them before relying on them for a decision. Everything else was fetched or searched on 2026-12-07.

Kestrel baseline used for arithmetic: 157M params, d_model 640, 20 blocks (15 GLA + 5 RoPE GQA attention), looped core R=2, 2 PKM layers, vocab 49,152, ctx 4,096, ~1.5-2B training tokens/month on Colab A100.

---

## 1. Encoder-free / early-fusion approaches and their results

### Takeaway
At equal compute and with every part trained from scratch, early fusion (patches go straight into one shared transformer) matches or slightly beats late fusion, and the advantage is largest at small scale (Shukor et al., Apple, ICCV 2025). Against a *pretrained* vision encoder, encoder-free models lose at small compute. One 2026 scaling-law paper puts the crossover near ~1e22 FLOPs, about 4 orders of magnitude above a Kestrel-sized run. The encoder's main advantage is spatial layout and OCR, and encoder-free models learn these slowly. Production encoder-free models now exist: Gemma 4 12B (Jul 2026) and NEO (ICLR 2026).

### Cited Findings
**Scaling laws and controlled comparisons**
- Shukor et al., "Scaling Laws for Native Multimodal Models" (arXiv 2504.07951, Apr 2025; ICCV 2025 oral):
  - Studied 457 trained models.
  - "No inherent advantage" for late fusion. Early fusion is stronger at lower parameter counts, trains more efficiently and is easier to deploy. — [arXiv](https://arxiv.org/abs/2504.07951); [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Shukor_Scaling_Laws_for_Native_Multimodal_Models_ICCV_2025_paper.html)
  - Setup: dense models from ~275M to 3.7B params at fixed depth 24. Images at 224×224 with 14×14 patches (≈256 tokens) go through **a single linear layer** into the text width. Multimodal context is 1k. **Causal attention for text, bidirectional for image tokens**, which the authors found works better. — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - Default data mix: 45% image-caption, 45% interleaved, 10% text. Sources: DFN, COYO, HQITP, OBELICS, DCLM. — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - Early-fusion compute-optimal exponents: N* ∝ C^0.526, D* ∝ C^0.473, L ∝ C^-0.049 (late fusion -0.0494). N_opt/D_opt ∝ C^0.053 for early fusion vs C^0.076 for late fusion, so late fusion needs more params per token. — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - MoE results: 8 experts, top-1 routing. At equal active params MoE beats dense, with the largest gap at small sizes. Experts specialize by modality mostly in the **first and last layers**; middle layers are shared. **Learned (modality-agnostic) routing beat hard modality-aware routing.** — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - Initializing from a text LLM (DCLM-1B) vs native training: native training closes the gap within <100B tokens on captioning, but needs up to ~1T tokens on interleaved and text data. — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - SFT at 1.5B on a LLaVA mix, average score: late 46.8, early 47.6, early-MoE 48.2. Per-benchmark columns were ambiguous in the extraction. — [arXiv HTML](https://arxiv.org/html/2504.07951)
- Chen et al., "How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining" (arXiv 2609.35457, 28 Sep 2026):
  - Removing the encoder shifts the compute-optimal allocation for the multimodal objective toward larger models. The text objective's allocation is nearly unchanged.
  - Text-loss frontiers overlap. On the multimodal objective, encoder-free models "underperform at small scales yet are predicted to catch up at around 1e22 FLOPs."
  - Without an encoder, bidirectional interaction among visual tokens becomes more useful with compute, visual processing moves to earlier layers, and expert routing for visual tokens becomes more concentrated. — [arXiv](https://arxiv.org/abs/2609.35457)
- Ge, Li, Qiu, "What Does the Visual Encoder Buy?" (arXiv 2611.26917, 20 Nov 2026):
  - Defines Visual Information Gain (VIG). The encoder's net loss advantage is mainly "layout" information, especially reading text in images.
  - Their encoder-free decoders (158M-1.04B params, linear patch embedding, up to 40B tokens):
    - Global image information appears within the first ~1B tokens.
    - Layout information starts near 0 and grows slowly.
    - **Layout information does not grow with model size** on 5 of 6 image types.
    - Measured layout information: 0.04-0.07 nats. Encoder-free production models (Gemma 4 12B, NEO, Mono-InternVL) reach 0.53-0.76 nats; encoder-based models 0.65-0.82. — [arXiv](https://arxiv.org/abs/2611.26917)
- NaViL (arXiv 2510.08565, Oct 2025, NeurIPS 2025): native end-to-end MLLM studied under data constraints. Reports a positive correlation between visual-encoder scale and LLM scale. — [arXiv](https://arxiv.org/abs/2510.08565)
- "Encoder-Free Multimodal LLMs Learn Implicit Encoders" (arXiv 2610.24239, 16 Oct 2026):
  - In Gemma-4 12B and Inkling-Small, the **early layers act as implicit encoders**. Their encoding of each modality is largely unaffected by the other modality in context.
  - Encoding each modality separately through the early layers matches joint encoding on multimodal reasoning tasks. — [arXiv](https://arxiv.org/abs/2610.24239)

**Production and named systems**
- Gemma 4 Technical Report (arXiv 2607.02770, 2 Jul 2026):
  - The 12B model is **encoder-free and trained from scratch**. 48×48×3 RGB patches go through "a single large matmul (35M parameters)" that replaces the 550M vision encoder.
  - Spatial information comes from 2D coordinate-based positional embeddings added to the patches before a final LayerNorm.
  - The audio encoder (305M USM conformer) is also dropped. Raw 40 ms / 16 kHz chunks (640-dim) are projected directly.
  - The other Gemma 4 sizes keep encoders: E2B/E4B use 150M, 26B-A4B/31B use 550M.
  - Benchmarks (thinking mode, ≤1120 vision tokens), 12B encoder-free vs E4B (encoder): MMMU-Pro 69.1 vs 52.6; InfographicVQA 88.4 vs 70.0. At 280 vision tokens the 12B's InfographicVQA drops to 58.7.
  - The report does not state the attention mask for image tokens. — [arXiv HTML](https://arxiv.org/html/2607.02770v1)
- NEO, "From Pixels to Words" (arXiv 2510.14979, Oct 2025, v2 Feb 2026, ICLR 2026). — [arXiv HTML](https://arxiv.org/html/2510.14979)
  - Sizes and init: NEO-2.2B (Qwen3-1.7B init) and NEO-9B (Qwen3-8B init).
  - Patch embedding: two convolutions (stride 16, then stride 2, GELU between) plus 2D sinusoidal positions. That makes each token cover **32×32 px**.
  - Native-RoPE:
    - The temporal (T) index is constant within an image.
    - Separate H/W head dimensions get their own RoPE bases (T 1e6, H/W 1e4). Text has H=W=0.
    - Adding these dimensions costs roughly +10% params per block.
  - Attention: bidirectional within an image, causal for text (FlexAttention).
  - **Pre-Buffer**: randomly initialized layers placed before the LLM. 12 layers at 2.2B, 6 at 9B; gains plateau around 8.
  - Training data: ~345M image-text pairs (3:7 language:multimodal), then ~40M mid-training samples, then ~4M SFT.
  - NEO-2.2B scores: MMMU 48.6, DocVQA 89.9, ChartQA 81.2, TextVQA 74.0, AI2D 80.1, POPE 87.5. Mono-InternVL-1.5 (2B): DocVQA 81.7, TextVQA 73.7. In a controlled Qwen3-1.7B ablation, EVEv2 averaged 41.5 vs NEO 44.0.
  - The authors say NEO trails on knowledge- and OCR-heavy tasks.

**Earlier work [prior knowledge, not re-fetched]**
- Fuyu-8B (Adept, Oct 2023): a decoder-only model with raw-patch linear projection, no encoder, and newline tokens between patch rows. — [Adept blog](https://www.adept.ai/blog/fuyu-8b)
- Chameleon (Meta, arXiv 2405.09818, May 2024): VQ image tokens (1,024 per 512×512 image, codebook 8,192). Needed QK-norm and other changes to train stably. Weak at OCR because the tokenizer loses detail. — [arXiv](https://arxiv.org/abs/2405.09818)
- Emu3 (arXiv 2409.18869, Sep 2024): next-token prediction only, over VQ tokens. — [arXiv](https://arxiv.org/abs/2409.18869)
- Transfusion (arXiv 2408.11039, Aug 2024): one transformer with an LM loss on text plus diffusion on continuous patches, bidirectional within an image. — [arXiv](https://arxiv.org/abs/2408.11039)
- Show-o (arXiv 2408.12528). — [arXiv](https://arxiv.org/abs/2408.12528)
- Janus / Janus-Pro (arXiv 2410.13848, 2501.17811): decoupled understanding (SigLIP) and generation (VQ) encoders. Not encoder-free for understanding. — [Janus](https://arxiv.org/abs/2410.13848); [Janus-Pro](https://arxiv.org/abs/2501.17811)
- EVE (arXiv 2406.11832, Jun 2024): encoder-free, with a patch-aligning layer supervised by a pretrained ViT's features during training only. — [arXiv](https://arxiv.org/abs/2406.11832)
- EVEv2 (arXiv 2502.06788, Feb 2025): "divide-and-conquer" with modality-specific attention/LN/FFN weights inside one decoder, a Mixture-of-Transformers (MoT) style design. — [arXiv](https://arxiv.org/abs/2502.06788)
- Mono-InternVL (arXiv 2410.08202, Oct 2024): visual-expert FFNs (MoE) inside a frozen LLM, endogenous visual pretraining. — [arXiv](https://arxiv.org/abs/2410.08202)
- SOLO (arXiv 2407.06438, Jul 2024): single transformer with linear patch embedding. — [arXiv](https://arxiv.org/abs/2407.06438)
- Mixture-of-Transformers (arXiv 2411.04996, Nov 2024): modality-specific FFN/attention projections/norms with shared global attention. Reported reaching dense-baseline quality with a fraction of the FLOPs. — [arXiv](https://arxiv.org/abs/2411.04996)
- Llama 4 (Apr 2025): Meta describes "native multimodality with early fusion", but it still uses a (MetaCLIP-based) vision encoder. "Early fusion" there means vision tokens enter the shared backbone from pretraining onward, not encoder-free. — [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

### Inferences
- The two scaling papers do not contradict each other.
  - Shukor's "early fusion wins at small scale" compares against a late-fusion encoder that is also **trained from scratch**.
  - Chen et al.'s "encoder-free loses at small scale" compares against a **pretrained** encoder prior.
  - Kestrel's budget (~157M × 2B tokens × 6 ≈ 1.9e18 FLOPs/month) sits far below the ~1e22 crossover. A pretrained-encoder prior would therefore give better vision quality per compute at Kestrel scale. Encoder-free is the right choice only if the "one dense model, minimal parameters" constraint is fixed.
- VQ/discrete image tokens (Chameleon/Emu3) only make sense if image *generation* is wanted. For understanding at 157M, continuous patches are the lower-cost and better-supported choice.
- Gemma 4 12B, NEO and EVE converge on the same design:
  - a linear or conv patch stem;
  - 2D positions (added embeddings or 2D RoPE);
  - bidirectional attention within an image;
  - capacity concentrated in early "implicit encoder" layers (the NEO pre-buffer; the implicit-encoder finding).

### Gaps
- No paper found that trains an encoder-free VLM at ~150M and reports downstream VQA/OCR scores. The closest are the ≥158M decoders in 2611.26917 (loss/VIG only) and the ≥275M models in Shukor (pretraining loss plus 1.5B SFT).
- Exact Shukor per-benchmark SFT numbers need checking in the PDF.
- The Gemma 4 12B image attention mask and tokens-per-image are not stated in the report.
- "Inkling-Small" size and details are unknown.
- Gemma 3n vision details (MobileNet-V5 encoder) were not verified this session.
- Some 2026 hits ("PixelUMM" 2609.38597, "NeoMME" 2609.01657, NEO-ov 2605.28820, "Video MLLMs Are Implicitly Early In-Fusion" 2611.35913) were seen only as titles or snippets and were not read.

---

## 2. Small VLMs: lessons, and tiny encoder vs encoder-free at 157M

### Takeaway
Every strong VLM under 500M found is late fusion with a pretrained SigLIP-family encoder of 86-93M params. That alone is 55-60% of Kestrel's 157M, which breaks the "same size" constraint. SmolVLM's main lessons transfer directly: aggressive token compression, balanced encoder/LM size, learned positional/intro tokens, completion-only loss, limited chain-of-thought (CoT). An encoder-free stem costs only ~0.5-4.4M params at d_model 640, but expect much weaker OCR/document scores at Kestrel's token budget.

### Cited Findings
- SmolVLM paper (arXiv 2504.05299, 7 Apr 2025). — [arXiv](https://arxiv.org/abs/2504.05299); [HTML](https://arxiv.org/html/2504.05299v1)
  - Architectures:
    - 256M = SigLIP-B/16 (~93M) + SmolLM2-135M
    - 500M = SigLIP-B/16 + SmolLM2-360M
    - 2.2B = SigLIP-SO400M (~400M) + SmolLM2-1.7B
  - Context and resolution: 8k context for the small models (16k for 2.2B). Longest image edge 1,920 px (1,536 px for 2.2B). Images are split into sub-images plus a downscaled global image.
  - GPU RAM at batch size 1: 0.8 GB (256M), 1.2 GB (500M).
  - Findings:
    - (1) Balance encoder and LM parameters, so prefer a smaller encoder for a small LM.
    - (2) Compact VLMs benefit significantly from longer context.
    - (3) Small VLMs benefit from **more aggressive visual-token compression** (pixel shuffle).
    - (4) Image splitting helps; video frame averaging hurts.
    - (5) **Learned positional tokens beat raw text position strings.**
    - (6) System prompts and media intro/outro tokens help. **Train on completions only** during SFT.
    - (7) Reusing the LLM's SFT text blend was worse than new text SFT data.
    - (8) **Too much CoT data harms** compact models.
    - (9) Video of up to ~3.5 min helps.
  - Video-stage mix: 14% text, 33% video.
  - SmolVLM-256M / 500M scores:

    | Benchmark | 256M | 500M |
    |---|---|---|
    | TextVQA | 50.2 | 60.2 |
    | DocVQA | 58.3 | 70.5 |
    | ChartQA | 55.6 | 62.8 |
    | MMMU | 29.0 | 33.7 |
    | MathVista | 35.9 | 40.1 |
    | OCRBench | 52.6 | 61.0 |
    | AI2D | 46.4 | 59.2 |
    | ScienceQA | 73.8 | 80.0 |
    | MMStar | 34.6 | 38.3 |

  - Pixel-shuffle ratio r=4 (16× fewer tokens) is implied by Finding 3. With SigLIP-B/16 at 512 px that works out to ~64 tokens per 512×512 tile, but this is the extractor's arithmetic, not a number the paper states. — [HTML](https://arxiv.org/html/2504.05299v1)
- LFM2-VL-450M (Liquid AI, 12 Aug 2025; page now marked deprecated). — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
  - Architecture:
    - LFM2-350M backbone, itself a hybrid of convolutions and attention.
    - **SigLIP2 NaFlex Base (86M)** encoder.
    - 2-layer MLP projector with pixel unshuffle.
    - Native resolution up to 512×512; larger images are tiled into 512² patches.
    - Max image tokens are tunable at inference.
  - Token counts: 256×384 → 96 tokens; 1000×3000 → 1,020 tokens.
  - Training: text:image ratio moved from 95% to 30% during joint mid-training, then SFT. **~100B multimodal tokens** total.
  - Scores vs SmolVLM2-500M:

    | Benchmark | LFM2-VL-450M | SmolVLM2-500M |
    |---|---|---|
    | OCRBench | 655 | 609 |
    | InfoVQA | 46.5 | 24.6 |
    | MMStar | 40.9 | 38.2 |
    | MMMU | 33.1 | 34.1 |
    | RealWorldQA | 52.3 | 49.9 |

- FineVision ablations used nanoVLM with SmolLM2-360M-Instruct + SigLIP2-Base-512. — [arXiv 2510.17269](https://arxiv.org/abs/2510.17269v1)
- Small model cards [prior knowledge, not re-fetched]:
  - nanoVLM (HF, May 2025): ~222M = SigLIP-B/16-224 (~85M) + SmolLM2-135M + pixel-shuffle MLP projector. Intended as a minimal training codebase. — [HF blog](https://huggingface.co/blog/nanovlm)
  - FastVLM (Apple, arXiv 2412.13303, CVPR 2025): FastViTHD hybrid conv-transformer encoder that outputs fewer tokens to cut time-to-first-token. — [arXiv](https://arxiv.org/abs/2412.13303)
  - Florence-2 (arXiv 2311.06242): 0.23B/0.77B encoder-decoder (DaViT encoder). Strong on captioning, OCR and detection via task prompts, but not a chat model. — [arXiv](https://arxiv.org/abs/2311.06242)
  - PaliGemma (arXiv 2407.07726): SigLIP-So400m + Gemma-2B with a **prefix-LM mask**: bidirectional over image and prefix, causal over output. — [arXiv](https://arxiv.org/abs/2407.07726)
  - Moondream 0.5B: details not verified this session.

**Kestrel parameter arithmetic** (computed here; d_model = 640)

| Visual front end | Added params | % of 157M |
|---|---|---|
| Linear stem, 16×16×3 = 768 inputs → 640 (Shukor/SOLO style) | 768 × 640 ≈ **0.49M** | 0.3% |
| Linear stem, 32×32×3 = 3,072 → 640 | ≈ **1.97M** | 1.3% |
| Linear stem, 48×48×3 = 6,912 → 640 (Gemma 4 12B style) | ≈ **4.42M** | 2.8% |
| NEO-style 2-conv stem (16×16 conv 3→640, then 2×2 conv 640→640) | 0.49M + 1.64M ≈ **2.1M** | 1.3% |
| SigLIP-B/16 / SigLIP2-B encoder (per sources above) | 86-93M | 55-60% |

- Encoder FLOPs (estimated): a SigLIP-B/16 at 512 px processes 1,024 tokens through ~86M params, ≈ 2 × 86M × 1,024 ≈ **1.8e11 FLOPs** before attention terms. That exceeds Kestrel's whole-model prefill of a 256-token image (≈ 2 × 157M × 256 ≈ 8e10 FLOPs; ×~1.6 if the looped core runs R=2 over most layers; see section 6).

### Inferences
- The encoder-free stem is the only option that meets "same size as V3" with headroom (≤3% params).
- A "tiny encoder" middle path is possible: e.g., a few conv/transformer layers of ~5-15M params that are pretrained or distilled. No sub-20M pretrained encoder with published VLM results at this scale was verified this session.
- SmolVLM Finding 1 (balance encoder and LM) points the same way as Shukor: at small LM size, vision capacity should be small and shared.
- The SmolVLM-256M scores are an **upper bound** that Kestrel V4 is unlikely to reach. They depend on a 93M pretrained encoder trained on billions of image-text pairs and on far more VLM training data than Kestrel can afford.

### Gaps
- No measured CPU latency for SigLIP-B/16 vs a patch stem on the user's hardware. The FLOP figures above are estimates.
- Total SmolVLM training tokens are not stated in the paper.
- Moondream 0.5B and Gemma 3n vision specs were not verified.
- No source gives MobileCLIP image-tower sizes this session.

---

## 3. Image tokenization: continuous vs VQ, resolution, 2D positions, compression, tokens per image

### Takeaway
For understanding-only at 157M, use continuous patches through a linear or 2-conv stem with an effective 32×32 px token (NEO), and 2D positional information (Native-RoPE / M-RoPE style or added 2D embeddings). Cap images at about 64-256 tokens for 4k context, tiling with a global thumbnail for documents. Pixel-shuffle-style folding inside the stem gives the compression that small models benefit from.

### Cited Findings
- NEO: a 2-conv stem with an effective 32×32 px per token (pixel-unshuffle fold) and `<img>`/`</img>` boundary tokens. Native-RoPE gives separate H/W rotary dimensions with base 1e4, while the T base stays 1e6. — [arXiv HTML](https://arxiv.org/html/2510.14979)
- Gemma 4 12B: 48×48 px patches with added 2D coordinate positional embeddings and a final LayerNorm. Encoder-based Gemma 4 models use vision-token budgets of 70/140/280/560/1120. InfographicVQA for the 12B falls from 88.4 to 58.7 going from 1120 to 280 tokens, so document tasks are highly sensitive to token budget. — [arXiv HTML](https://arxiv.org/html/2607.02770v1)
- SmolVLM: small models benefit from aggressive compression. Image splitting helps. Learned positional tokens beat text strings. — [HTML](https://arxiv.org/html/2504.05299v1)
- LFM2-VL: native resolution up to 512², pixel unshuffle, inference-tunable token cap. — [Liquid AI](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Shukor: a 224² image with 14×14 patches (~256 tokens) in a 1k context was enough for the scaling study. — [arXiv HTML](https://arxiv.org/html/2504.07951)
- [prior knowledge, not re-fetched]
  - Qwen2-VL M-RoPE splits the rotary dimensions into temporal/height/width parts and uses native dynamic resolution with 2×2 token merging. — [arXiv 2409.12191](https://arxiv.org/abs/2409.12191)
  - NaViT packs variable-resolution patch sequences. — [arXiv 2307.06304](https://arxiv.org/abs/2307.06304)
  - Chameleon VQ: 1,024 tokens per 512² image. — [arXiv 2405.09818](https://arxiv.org/abs/2405.09818)

### Inferences
Token counts with a 32 px effective patch (arithmetic):

| Image size | Tokens |
|---|---|
| 256² | 64 |
| 384² | 144 |
| 512² | 256 |
| 768² | 576 |
| 1024² | 1,024 |

- In a 4,096 context, 1-4 images at 256 tokens leave ample room for text. One 1024² document page plus a 256-token thumbnail (~1,280 tokens) also fits.
- Kestrel has only 5 RoPE blocks. 2D RoPE (H/W) can only be applied there, since GLA blocks have no positional encoding of their own. Recommended combination:
  1. 2D sinusoidal or learned row/col embeddings added in the stem (Gemma 4 12B / NEO style), so GLA layers see position;
  2. M-RoPE/Native-RoPE in the 5 attention blocks, with image tokens sharing one T index (NEO) or keeping a raster T;
  3. learned `<row_end>` or newline tokens (Fuyu style) as a cheap way to mark row breaks for GLA.
- VQ tokens: not recommended. They add a tokenizer (tens of M params, and CPU encode cost) and are known to lose OCR detail. They add value only for image generation.

### Gaps
- No ablation found of 2D-RoPE vs added 2D embeddings inside a linear-attention hybrid.
- Whether a 32 px patch is too coarse for OCR at 157M is unknown. The 2611.26917 finding that layout information is slow to learn suggests OCR will be the weakest skill regardless.

---

## 4. Training recipe, keeping text ability, data mix, datasets, token budget

### Takeaway
Train in stages:
1. stem plus early layers on captions while protecting the text model;
2. joint multimodal continued pretraining with a substantial text share (≥30-40%);
3. multimodal SFT with completion-only loss plus fresh text SFT.

Expected data scales: small VLMs and native models use roughly ~1e10-1e11 multimodal tokens (LFM2-VL ~100B; Shukor: <100B for captioning parity). Kestrel's ~2B tokens/month means a usable first version needs several months, or reduced ambitions (captioning/VQA, not documents).

### Cited Findings
- NEO stages:
  - Pre-training on ~345M image-text pairs, mixing language:multimodal 3:7. Mainly the new parts train (patch embed, pre-Buffer, extra QK/HW parameters); the paper's figure states the LLM is frozen.
  - Mid-training on ~40M samples (66% caption, 11% conversation, 8% detection, 15% OCR), full model.
  - SFT on ~4M instructions. — [arXiv HTML](https://arxiv.org/html/2510.14979)
- LFM2-VL: joint mid-training with the text:image ratio annealed from 95% to 30%, then joint SFT. ~100B multimodal tokens. — [Liquid AI](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Shukor: default mix 45/45/10 (caption/interleaved/text). Starting from a text LLM helps a lot on text/interleaved data; native training needs up to ~1T tokens to catch up there. — [arXiv HTML](https://arxiv.org/html/2504.07951)
- SmolVLM: completion-only loss, fresh text SFT rather than reused LLM SFT text, limited CoT, media intro/outro tokens, video stage at 14% text. — [HTML](https://arxiv.org/html/2504.05299v1)
- FineVision (arXiv 2510.17269, v1 20 Oct 2025; v2 May 2026; NeurIPS 2026). — [arXiv](https://arxiv.org/abs/2510.17269v1); [HF Space](https://huggingface.co/spaces/HuggingFaceM4/FineVision/blob/refs%2Fpr%2F2/app/src/content/article.mdx)
  - Size: 24M+ samples, 17M images, 89M turns, **9.5B answer tokens** (the blog says ~90M turns / ~10B).
  - Built from 200+ sources in 185 subsets, decontaminated against 66 benchmarks.
  - Reported to beat other open mixes on 11 benchmarks with a nanoVLM 360M + SigLIP2-B setup.
- 2611.26917: in encoder-free decoders, global image information appears within ~1B tokens, but layout/OCR information grows slowly over 40B tokens. Larger batches reach the same loss with *less* layout information. — [arXiv](https://arxiv.org/abs/2611.26917)
- Other datasets [prior knowledge, not re-fetched]:
  - The Cauldron (Idefics2 SFT mix, 50 datasets)
  - Docmatix (HF, ~2.4M images / 9.5M QA for DocVQA)
  - PixMo (AI2 Molmo: dense human captions, points, docs)
  - LLaVA-OneVision data
  - OBELICS (141M interleaved web docs)
  - DataComp / DFN, COYO-700M, LAION re-captions
  - These are listed for coverage. Verify licenses and sizes on the Hugging Face dataset cards before use.

### Inferences
**Proposed Kestrel V4 recipe** (inference, sized to ~2B tokens/month):
- **Stage 0, text checkpoint.** Start from the V3 pretrained/SFT weights. Native-from-scratch is ruled out by Shukor's ~1T-token catch-up on text.
- **Stage 1, alignment, ~0.5-1B tokens.** Train the stem, the 2D position parameters, any modality-specific early-layer weights, and (optionally) LoRA on the shared layers. Data: dense captions (PixMo-cap, re-captioned COYO/LAION/DataComp), mixed with ~30% text replay. Freezing most of V3 protects text ability. NEO freezes the LLM in this stage.
- **Stage 2, joint continued pretraining, ~2-4B tokens.** Unfreeze everything at a lower LR. Mix ~40% text (V3 pretraining data), ~35% captions/OCR-heavy captions, ~15% interleaved (OBELICS subset), ~10% FineVision QA. Anneal the text share downward following LFM2-VL's 95%→30% schedule; Kestrel should stop at ~40% because a 157M model has little spare capacity.
- **Stage 3, SFT, ~0.5-1B tokens.** FineVision (subsample to stay within budget) plus V3's own chat/refusal SFT data. Completion-only loss. Little or no CoT.
- **Total: ~3.5-6B tokens ≈ 2-4 months** of the current Colab budget.
- Watch text regression with V3's existing text evals after each stage. If text loss rises by more than a small threshold, raise the text share.

### Gaps
- No published recipe at ~150M with a ≤6B-token multimodal budget.
- The best text:image ratio for a 157M model is unknown. Shukor's 10-40% text tests were at ≥275M.
- SmolVLM total tokens are not stated.

---

## 5. Evaluation and realistic expected scores

### Takeaway
MMMU is near chance for this class: SmolVLM-256M scores 29.0 even with a pretrained encoder, and 4-option chance is ~25%. Use POPE, captioning (COCO/NoCaps CIDEr), VQAv2/GQA, TextVQA, ChartQA, DocVQA, AI2D and OCRBench, and track Visual Information Gain during pretraining. Expect an encoder-free 157M at ≤6B tokens to land well below SmolVLM-256M on OCR/document tasks.

### Cited Findings
- Anchors (encoder-based, pretrained SigLIP):
  - SmolVLM-256M: TextVQA 50.2, DocVQA 58.3, ChartQA 55.6, MMMU 29.0, AI2D 46.4, ScienceQA 73.8, MMStar 34.6. — [HTML](https://arxiv.org/html/2504.05299v1)
  - LFM2-VL-450M: OCRBench 655, MMStar 40.9, MMMU 33.1. — [Liquid AI](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Shukor used VQAv2, TextVQA, OKVQA, GQA, VizWiz, COCO and TextCaps for SFT comparisons at 1.5B. — [arXiv HTML](https://arxiv.org/html/2504.07951)
- 2611.26917 proposes VIG: the loss increase when the image is replaced by a uniform image, split into global and layout components using patch shuffling. It argues that comparing overall next-token loss is misleading because loss can drop without using the image. — [arXiv](https://arxiv.org/abs/2611.26917)
- NEO lists POPE, DocVQA, ChartQA, TextVQA, AI2D and MMMU at 2B. — [arXiv HTML](https://arxiv.org/html/2510.14979)

### Inferences
**Eval suite for V4:**
- **Pretraining probes:**
  - VIG-global and VIG-layout on held-out caption and document sets, every ~0.5B tokens;
  - caption CIDEr on COCO Karpathy test.
- **Post-SFT:**
  - POPE (hallucination; accuracy/F1);
  - VQAv2-val subset;
  - GQA;
  - TextVQA;
  - ChartQA;
  - DocVQA-val;
  - AI2D;
  - OCRBench;
  - one held-out set of Kestrel-style chat-with-image prompts.
- **Text regression:** V3's existing text and chat evals.

**Expected ranges** (opinion; no direct evidence at this scale):

| Benchmark | Expected range |
|---|---|
| POPE | 70-82 |
| VQAv2 | 45-60 |
| GQA | 35-45 |
| TextVQA | 10-30 |
| DocVQA | 5-25 |
| ChartQA | 10-30 |
| AI2D | 30-40 |
| MMMU | ~25-28 (chance level) |

These are extrapolations from the SmolVLM-256M anchors, minus the expected penalty for having no pretrained encoder and a ~10-20× smaller multimodal token budget. Treat them as hypotheses to beat, not predictions.

### Gaps
- No published POPE/VQAv2/TextVQA numbers for any encoder-free model under 1B params were found.
- SmolVLM's POPE/VQAv2 numbers were not in the extracted table.

---

## 6. Implications for a GLA / linear-attention hybrid backbone and the looped core

### Takeaway
GLA is causal and recurrent, so true bidirectional attention within an image is only cheap in Kestrel's 5 softmax-attention blocks, via a prefix-LM-style block mask. Evidence favors bidirectional attention within an image (Shukor, NEO), and its value grows with scale (2609.35457). Early layers become the implicit vision encoder (2610.24239; NEO pre-Buffer). Image tokens should therefore get dedicated early capacity, placed **before** the looped core rather than inside it.

### Cited Findings
- Bidirectional image attention:
  - Shukor: causal text plus bidirectional image attention works better. — [arXiv HTML](https://arxiv.org/html/2504.07951)
  - NEO: bidirectional within image, causal across. — [arXiv HTML](https://arxiv.org/html/2510.14979)
  - 2609.35457: bidirectional visual-token interaction grows more useful with compute, and visual processing moves earlier. — [arXiv](https://arxiv.org/abs/2609.35457)
- Early layers as encoder:
  - Early layers act as implicit encoders, largely independent of the other modality. Separate early encoding matches joint encoding on reasoning tasks. — [arXiv 2610.24239](https://arxiv.org/abs/2610.24239)
  - NEO pre-Buffer gains plateau around 8 layers at 2.2B. — [arXiv HTML](https://arxiv.org/html/2510.14979)
- Modality specialization concentrates in the first and last layers. Learned routing beats hard modality routing. — [arXiv HTML](https://arxiv.org/html/2504.07951)
- Linear-attention / SSM VLMs:
  - MaTVLM swaps a portion of attention layers in a pretrained VLM for Mamba-2 and reports a 3.6× speedup vs TinyLLaVA. — [arXiv 2503.13440](https://arxiv.org/html/2503.13440v1)
  - Mamba-style vision backbones commonly use bidirectional scans (two SSM branches). — [search summary; LiAuto-MindViT arXiv 2609.24337](https://arxiv.org/pdf/2609.24337)
  - An EMNLP 2024 Findings paper replaces manual 2D scan order with a query-based projector for Mamba LLMs. — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.827.pdf)
  - LFM2-VL shows a conv/attention hybrid LM works as a small VLM backbone (with an encoder). — [Liquid AI](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)

### Inferences
- **Mask design for Kestrel:**
  - In the 5 attention blocks, use a block mask in which image tokens attend bidirectionally within their own image (with text causal), as in NEO.
  - In the 15 GLA blocks, keep causal raster order and add row-end tokens.
  - Optional: a second, reverse-direction GLA pass over image spans in only the first 1-2 layers (shared weights, so zero extra params, but ~2× compute on image tokens in those layers).
  - The C# engine needs a span-aware mask in attention and a per-span reverse scan.
  - Bidirectional image attention is compatible with KV caching because an image is a prefix span processed in one prefill.
- **Looped core:**
  - Put the visual "implicit encoder" in the non-looped prelude. Kestrel already has non-looped layers if the architecture is prelude → core×R → coda; this needs checking in the code.
  - Optionally add modality-specific RMSNorm/FFN (MoT/EVEv2 style) in the first 1-2 prelude layers only.
  - Running R=2 loops over image tokens doubles core compute on images. One option to test is R=1 for image spans, since the evidence says visual work concentrates early. That would need per-token loop counts, which the engine may not support.
- **PKM layers:**
  - Product-key memory will be shared by image tokens, which could pollute keys. Consider masking PKM lookups for image tokens.
  - This is untested, and no source addresses PKM with image tokens.
- **Inference cost on CPU:**
  - A 256-token image adds a one-time prefill of ~256 tokens. With batched prefill this is a fraction of a second to a few seconds on 12 threads, depending on the engine's prefill throughput, which was not measured.
  - Decode speed is unchanged: GLA state is O(1), and the attention KV cache grows by 256 entries in only 5 blocks.
  - An encoder-free stem avoids running an 86-93M ViT on every image, which by the estimate in section 2 would cost more than the LM prefill itself.

### Gaps
- No published encoder-free VLM uses a GLA/linear-attention hybrid backbone. All evidence here is from softmax transformers or encoder-based SSM VLMs.
- Effects of looping (weight-shared recurrence) on image tokens are unstudied in the sources found.
- "Shaking Up VLMs" (arXiv 2409.05395) compares transformers vs SSMs for VLMs, reportedly with SSMs weaker on grounding. It was not read this session.

---

## 7. Concrete design recommendation for Kestrel V4 (minimal added params)

### Takeaway
Recommended: an **encoder-free shared backbone**.
- NEO-style 2-conv patch stem with an effective 32×32 px token (~2.1M params).
- 2D positions: added 2D embeddings (~0.1M) plus H/W rotary in the 5 attention blocks.
- Bidirectional image spans in the attention blocks.
- Optional modality-specific FFN in prelude layers 1-2 (~+2-5M).
- Total added: **~2.5-8M params (+1.6-5%)**, so the model stays ~160-165M.
- Train in 3 stages for ~3.5-6B tokens, with **EVE-style feature distillation from a frozen SigLIP2-B teacher during training only**. Distillation directly targets the main weakness at small compute (layout/OCR) and adds zero inference parameters.

### Cited Findings
- Stem: two-conv stem (stride 16 then 2) giving 32 px tokens. — [NEO](https://arxiv.org/html/2510.14979)
- Single-matmul stem: Gemma 4 12B, 35M params at 12B scale. — [Gemma 4 report](https://arxiv.org/html/2607.02770v1)
- Early-fusion advantage at small scale; bidirectional image attention. — [Shukor](https://arxiv.org/html/2504.07951)
- Encoder-free lags a pretrained-encoder prior at small compute; crossover ~1e22 FLOPs. — [2609.35457](https://arxiv.org/abs/2609.35457)
- Encoder advantage is mostly layout/OCR and grows slowly in encoder-free decoders. — [2611.26917](https://arxiv.org/abs/2611.26917)
- Encoder-feature supervision of the patch layer during training (EVE) [prior knowledge, not re-fetched]. — [EVE](https://arxiv.org/abs/2406.11832)
- Modality-specific weights (EVEv2 / MoT) [prior knowledge]. — [EVEv2](https://arxiv.org/abs/2502.06788); [MoT](https://arxiv.org/abs/2411.04996)
- Learned routing beats hard modality routing. — [Shukor](https://arxiv.org/html/2504.07951)

### Inferences
**Parameter budget** (arithmetic, d_model 640):

| Component | Params |
|---|---|
| Stem conv1 (16×16×3 → 640) | 0.49M |
| Stem conv2 (2×2, 640 → 640) | 1.64M |
| Learned 2D row/col position tables (e.g., 64 + 64 × 640) | 0.08M |
| `<img>`, `</img>`, `<row_end>` tokens | negligible |
| H/W rotary dims in 5 GQA blocks (reuse existing head dims via M-RoPE-style splitting) | 0 extra |
| Optional modality-specific FFN in 2 prelude layers (vision copy of each FFN; FFN size not verified here, assuming ≈ 1.5-2.5M per layer at d 640) | ≈ 3-5M |
| **Total** | **≈ 2.2M (minimal) to ≈ 7-8M (with vision FFNs)** |

**Distillation-only teacher:**
- During stages 1-2, add a cosine/MSE loss between a linear head on prelude-layer image hidden states and frozen SigLIP2-B/16 patch features, pooled to the 32 px grid.
- The teacher runs only on Colab and is never shipped.
- Training overhead: the teacher forward pass costs roughly 1-2× the student's per-image compute. Precompute and cache teacher features on Google Drive to spend Colab units once.

**Mask:**
- Prefix-LM-style bidirectional attention inside each image span in the 5 attention blocks.
- Causal GLA with `<row_end>` tokens.
- Optional reverse GLA scan over image spans in prelude layers only.

**Resolution policy:**
- Default 384² (144 tokens).
- Document mode: 512² tiles (256 tokens each) plus a 256² global (64 tokens), capped at ~1,100 image tokens so documents fit within ctx 4,096.

**Loop:** keep R=2 for text. Test R=1 vs R=2 for image spans only if the engine can support per-token loop counts. Otherwise accept the compute.

**Size-neutral option:** to keep the model at exactly 157M, take the vision-FFN params from a reduced PKM size or vocab trimming. Neither has been evaluated.

**Fallback if OCR is required:** a frozen SigLIP2-B (86M) encoder with pixel-shuffle MLP (the SmolVLM/LFM2-VL recipe) is the evidence-backed route to SmolVLM-256M-class scores. It violates the "same size" and "densely packed together" goals (≈+55% params and a ViT forward pass per image on CPU).

**Go/no-go gates (proposed):**
- After stage 1 (~1B tokens): VIG-global > 0 on captions, and COCO CIDEr clearly above a text-only baseline.
- After stage 2: POPE ≥ 70 and text-eval regression within tolerance.
- If TextVQA stays < 10 after stage 3, enable a larger distillation weight or consider the encoder fallback.

### Gaps
- No source validates EVE-style teacher distillation at ~150M.
- No source covers encoder-free training on a linear-attention or looped backbone.
- V3's FFN width, prelude/core/coda layer split and engine prefill throughput were not checked in the repo for this note. The parameter estimates for vision FFNs depend on them.
- Whether 3.5-6B tokens is enough for useful encoder-free vision at 157M is unknown. 2611.26917 shows layout information still near-zero growth early in training at 158M, which is a real risk for OCR-type use cases.
