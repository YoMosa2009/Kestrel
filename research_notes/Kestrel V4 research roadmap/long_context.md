# Kestrel V4 Long Context: survey and recommended recipe (research notes, 2026-12-07)

Scope: how to extend Kestrel-Nano (157M; 15 NoPE GLA + 5 RoPE GQA softmax blocks, 10 heads / 2 KV heads, d_model 640, looped core R=2, 2 PKM layers; currently 4,096 via PI rope_scale=4, 1,000 steps; copy 0%, two-hop 45%) to 32k-128k+ cheaply, with the same parameter count, and make it use that context. Budget: about 1.5-2B tokens/month on Colab A100.

Source dates are given as arXiv v1 submission date (and latest revision when checked). "Verified" means read this session from the cited page. Items under Inferences are my reasoning, not source claims.

## Q1. Positional scheme: RoPE scaling (PI / NTK / YaRN / LongRoPE / ABF / p-RoPE) vs NoPE and hybrid NoPE/RoPE

### Takeaway
For a hybrid whose recurrent (GLA) layers already carry order information, the strongest recent evidence (Kimi Linear 2025-10; Liu, He & Qiu 2026-10; Cohere 2025-01; Llama 4 2025-04) favors **NoPE on the global softmax-attention layers**, optionally with **log-length / temperature scaling of attention logits**, and with any position-biased attention restricted to a local window. RoPE-scaling tricks (PI, YaRN, ABF) are secondary tools: useful if RoPE is kept, but they are not what makes long-range retrieval work.

### Cited Findings
- **Kimi Linear (Kimi Team, arXiv 2510.26692, 2025-10-30, v2 2025-11-01):** 3:1 KDA:MLA layer ratio; **all full-attention MLA layers use NoPE**, position is left to the KDA (gated delta-rule linear attention) layers. RULER@128K: Kimi Linear 84.3 vs MLA 81.3, GDN-hybrid 80.5, **Kimi Linear (RoPE) variant 78.8**. Long-context average 54.5 (NoPE) vs 51.8 (RoPE variant). Pretraining was at 4,096 context, then a long-context activation phase to 1M. — [Kimi Linear (HTML)](https://arxiv.org/html/2510.26692)
- **Kimi Linear ratio ablation (16-layer model):** validation PPL 3:1 = 5.65, 1:1 = 5.66, 7:1 = 5.70, 15:1 = 5.82, 0:1 (full attention only) = 5.77. Authors picked 3:1 as best quality/throughput. — [Kimi Linear (HTML)](https://arxiv.org/html/2510.26692)
- **"Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position" (Liu, He, Qiu; arXiv 2610.10114, 2026-10-07, under review).** Small models (376M, 776M, 1B; 3B to confirm), 50B tokens at 4k, then 5B tokens at 32k continual pretraining. Directly relevant: they study GLA and GDN hybrids with full attention. Findings:
  - In both SWA and linear-attention (LA) hybrids, **removing position embedding from the full-attention layers improves long-context performance and length extrapolation**.
  - "LA-NoPE hybrids are stronger within the training context but weaker when extrapolating beyond it" ("No-Free-Lunch Effect"). After long-context continual pretraining, LA-NoPE hybrids overtake SWA-NoPE hybrids.
  - For extrapolation: restrict position-biased attention to a window (SWA for RoPE; **Sliding-Window Linear Attention, SWLA**, for GLA/GDN, window 4096, stride 1024, built on unmodified FLA kernels) and use **log-scaled attention logits on NoPE attention**. This beat NTK-style interpolation.
  - 776M result on NIAH-SK1: GLA-NoPE and GDN-NoPE layer-hybrids with SWLA + log-scaled NoPE reach **100% from 4k to 64k (16x training-free extrapolation)**; without SWLA they drop to **0% at 32k or 64k**. Harder variants: GDN-NoPE about 90% on SK2 and about 53% on SK3 at 64k.
  - Head-wise ratio 3:1 RoPE:NoPE performed best in most cases; more NoPE attention helped in-context performance but weakened extrapolation. Authors flag some conclusions as not definitive (best rotary base for SWA hybrids, differences between LA variants), MHA-only, no post-training eval.
  — [arXiv 2610.10114 abstract](https://arxiv.org/abs/2610.10114); [HTML v1](https://arxiv.org/html/2610.10114v1)
- **Cohere "Rope to Nope and Back Again" (Yang et al., arXiv 2501.18795, 2025-01-30, v2 2025-10-22):** RNoPE-SWA = 1 global NoPE full-attention layer per 3 RoPE sliding-window layers (window 4,096), RoPE theta kept constant (baseline theta raised to 1M at 32k and 8M at 128k). Context schedule 8k -> 32k (10k steps) -> 128k (5k steps) at 8M-token batches. Needle: 9.99/9.97 at 128k/256k vs baseline 9.99/8.25. RULER retrieval 8k->256k: baseline 96.6->57.1, RNoPE-SWA 96.1->74.8. RULER QA: baseline 53.5->30.0, RNoPE-SWA 55.5->42.5. Up to 75% KV-cache reduction; about 2x faster training at 128k. — [arXiv 2501.18795 (HTML)](https://arxiv.org/html/2501.18795)
- **Cohere, attention-pattern analysis:** NoPE layers do the retrieval (attention spike on needle tokens, attention sink on first tokens, weak recency bias); RoPE layers show near-zero needle attention and strong recency bias. A "division of labor" emerges without constraints. **QK-Norm hurt long context** (needle 7.93 at 65k vs 9.82 for RoPE; higher attention entropy, e.g. 10.71 vs 6.02 at 8k). — [arXiv 2501.18795 (HTML)](https://arxiv.org/html/2501.18795)
- **Llama 4 iRoPE (Meta blog, 2025-04-05):** "interleaved attention layers without positional embeddings" plus "inference time temperature scaling of attention" for length generalization; Scout pre- and post-trained at 256K, advertised 10M context; early-fusion vision. — [Meta AI blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- **SmolLM3 (Hugging Face blog, 2025-07-08):** removes RoPE from every 4th layer ("NoPE"); intra-document masking; long-context extension 4k->32k (50B tokens, theta 1.5M) then 32k->64k (50B tokens, theta 5M); YaRN at inference for 128k (2x past training). Upsampling extra long sources (code repos, books, long web pages) **did not** improve RULER/HELMET in their ablations; reasoning mid-training degraded RULER, recovered by model merging. No numeric RULER scores in the post. — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- **ProLong ABF settings:** RoPE base raised from 5e5 (Llama-3-8B) to 8e6 for 64K and 1.28e8 for 512K. — [ProLong (HTML)](https://arxiv.org/html/2410.02660)
- **YaRN (Peng et al., arXiv 2309.00071, 2023-08-31, v3 2026-02-06):** claims "10x less tokens and 2.5x less training steps" than prior extension methods, and extrapolation beyond the fine-tuning length. — [YaRN abstract](https://arxiv.org/abs/2309.00071)
- **"Round and Round We Go" (Barbero et al., arXiv 2410.06205, 2024-10-08, v3 2025-05-13):** in Gemma 7B, highest RoPE frequencies build positional attention patterns, lowest frequencies are used as semantic channels; argues distance decay is not why RoPE works; proposes p-RoPE (truncating some frequencies). Abstract gives no fraction or numbers. — [arXiv 2410.06205](https://arxiv.org/abs/2410.06205)

### Inferences
- Kestrel's 5 softmax layers are the only layers that can do exact long-range lookup. Kimi Linear, Liu et al. 2026 and Cohere all point to the same split: recurrent/local layers handle order and recency; global layers with **no** rotary bias handle retrieval. Kestrel V3 has the reverse: GLA NoPE, softmax RoPE with PI. PI compresses positions 4x and keeps RoPE's recency bias in exactly the layers that must retrieve. That is a plausible contributor to copy = 0%. This is untested.
- Recommended V4 primary: **NoPE on all 5 GQA layers + log-length logit scaling** (multiply q·k by `1 + alpha*log(max(1, n/n_train_short))` or a learned per-head scale; this is the Llama 4 / Liu et al. idea, and the exact form is a design choice, not taken from a source). Fallback/A-B arm: keep RoPE with ABF (raise theta to roughly 1e6-5e6 for 32k, following SmolLM3's 1.5M at 32k), no PI.
- Converting RoPE layers to NoPE mid-life needs adaptation tokens. HALO (Q2) converts Qwen3 into hybrids with 2.3B tokens, so a 1-3B token adaptation for a 157M model is plausible but unverified.
- To go beyond the trained length (e.g. train 32k, serve 128k), Liu et al.'s recipe is the only verified small-model evidence: **SWLA on GLA layers (window about 4k) + log-scaled NoPE**. Without it, GLA-NoPE hybrids collapsed to 0% at 32-64k.
- YaRN/LongRoPE2 only matter if RoPE is kept. LongRoPE/LongRoPE2 were not fetched this session (see Gaps).

### Gaps
- LongRoPE / LongRoPE2 (arXiv 2402.13753 / 2502.20082), NTK-aware scaling, and partial-RoPE evidence were not fetched this session, so no numbers are given.
- Cohere Command A's exact layer layout (reported as 3 SWA-RoPE : 1 global NoPE) was not verified from Cohere's report this session; the Cohere research paper above is the verified evidence.
- p-RoPE's truncation fraction and results were not available in the abstract.
- No source tests NoPE-global + GLA at 157M with a looped core and PKM. Liu et al.'s 376M/776M are the closest.

## Q2. Linear-attention / SSM hybrids at long range: recall weaknesses and fixes

### Takeaway
Fixed-state recurrent layers provably cannot copy or recall arbitrarily long content (Repeat After Me; Zoology). Hybrids fix this with a minority of global attention layers. About 1 global attention layer per 3 linear layers is the evidence-backed sweet spot (Kimi Linear, Cohere, Liu et al.). Kestrel already has 1:3 (5/20). The likely problems are the position scheme, too little long-context training, and training length vs state size, not the ratio. The delta rule (GDN/KDA) beats plain gated linear attention on in-state retrieval, but swapping GLA for GDN is an architecture change with its own cost.

### Cited Findings
- **Repeat After Me (Jelassi et al., arXiv 2402.01032, 2024-02-01, v2 2024-06-03):** a two-layer transformer can copy exponentially long strings; fixed-state "generalized SSMs" are fundamentally limited by state size; pretrained transformers "dramatically outperform" SSMs at copying/retrieval. — [arXiv 2402.01032](https://arxiv.org/abs/2402.01032)
- **Zoology (Arora et al., arXiv 2312.04927, 2023-12-08):** about 82% of the perplexity gap (up to 2.1 PPL) between gated-convolution models and attention comes from associative recall; a 70M attention model beats a 1.4B gated-conv model on recall; introduces MQAR; hybrids with input-dependent sparse attention close 97.4% of the gap. — [arXiv 2312.04927](https://arxiv.org/abs/2312.04927)
- **Gated DeltaNet (Yang, Kautz, Hatamizadeh; arXiv 2412.06464, ICLR 2025):** 1.3B models, 100B FineWeb-Edu tokens, 4K training length. S-NIAH-2 (1K/2K/4K/8K): DeltaNet 98.4/45.6/18.6/14.4; Mamba2 99.4/98.8/56.2/17.0; Gated DeltaNet 100/99.8/92.2/29.6. S-NIAH-3 at 4K: DeltaNet 22.4, Mamba2 4.6, GDN 27.6. "Gating enables rapid memory erasure while the delta rule facilitates targeted updates." Hybrids with 2K SWA (H1/H2) raise recall-intensive average from 30.6 to 39.0/40.1 and LongBench from 16.6 to 17.8/18.4. GLA is **not** in the S-NIAH table. — [Gated DeltaNet (HTML)](https://arxiv.org/html/2412.06464)
- **Kimi Linear synthetic tests (2-layer, 2-head models, length 256-2,048):** KDA has the highest accuracy on Palindrome, MQAR and Stack, converges faster than GDN; Mamba2 fails all. — [Kimi Linear (HTML)](https://arxiv.org/html/2510.26692)
- **Stuffed Mamba (Chen et al., arXiv 2410.07145, 2024-10-09, v4 2026-01-13, COLM 2025):** RNNs trained on contexts too short for their state size never learn to forget, which causes "state collapse" beyond the training length. **The minimum training length needed scales linearly with state size**; max passkey-retrieval length scales exponentially with state size. — [arXiv 2410.07145](https://arxiv.org/abs/2410.07145)
- **Liu et al. 2026 (above):** GLA/GDN NoPE hybrids at 776M drop to 0% NIAH at 32k-64k when extrapolating from 4k unless SWLA is used; LA hybrids benefit more from long-context continual pretraining than SWA hybrids ("Seesaw Effect"). — [arXiv 2610.10114 HTML](https://arxiv.org/html/2610.10114v1)
- **HALO / HypeNet (Chen et al., arXiv 2601.22156, 2026-01-29):** distills Qwen3 Transformers into RNN-attention hybrids with a new position encoding (HyPE) using 2.3B tokens; claims better long-context performance than the source Transformers. Ratio, LA variant and RULER numbers were not in the abstract. — [arXiv 2601.22156](https://arxiv.org/abs/2601.22156)
- **Kwai Summary Attention (2026; arXiv 2604.24432):** from scratch (1.9B, 400B tokens), Hybrid-KSA scores 65.35 on RULER-128K vs 48.75 for full attention; in CPT (4B), 71.67 vs 65.86. This comes from a search-result summary; I did not open the paper. — [KSA tech report](https://arxiv.org/html/2604.24432v2)

### Inferences
- Kestrel's GLA state was only trained at 4k (pretrain shorter). By Stuffed Mamba, GLA layers may fail to forget at 32k+ and corrupt the residual stream the NoPE/RoPE layers read from. **Training at the target length (32k) is required.** Alternatively, SWLA bounds the effective GLA range.
- Copy = 0% with 5 softmax layers is anomalous: Repeat After Me shows 2 attention layers can copy. Likely causes, in rough priority: (a) softmax layers never learned induction/copy at >4k distances (1,000 PI steps is about 0.13B tokens at an assumed 128k-token batch, which is tiny); (b) RoPE recency bias plus PI compression; (c) a task-format or tokenizer issue in the eval. Check (c) first. Run copy at 512/1k/2k tokens: if it fails at 512 as well, it is not a long-context problem.
- Upgrading GLA to Gated DeltaNet would improve in-state recall (S-NIAH-2/3), but it changes the 15 recurrent blocks and needs re-pretraining or conversion. The flash-linear-attention library supports both. For V4 on a 2B-token/month budget, I would keep GLA and fix position/data/length first, and treat GDN as a V5 candidate.
- Don't add more softmax layers. The ratio is already 1:3. Raising it to 1:1 costs KV and, per Kimi's ablation, gives little benefit.

### Gaps
- Not fetched this session (no numbers cited): Qwen3-Next (GDN:gated attention 3:1), MiniMax-01 lightning attention (7:1 hybrid), Jamba, Samba (Mamba+SWA), Falcon-H1 (parallel hybrid heads; 0.5B model is 0.52B / 36 layers per search snippet, no RULER found), Granite 4.0 hybrid, LFM2, RWKV-7. The direction of the evidence above is consistent with what these are publicly reported to do, but their specific numbers are unverified here.
- I found no published GLA (not GDN/KDA) S-NIAH or RULER numbers at long length in sources read this session.
- I found no sub-1B hybrid with published RULER@128K (search 2026-12-07). NAtS-L (arXiv 2602.03681) reports RULER at 380M/800M but I did not read its tables.

## Q3. Data recipe for long-context continued training

### Takeaway
Use ProLong-style continued pretraining: about 60% long documents (code repositories concatenated per repo, books, long web/arXiv), about 40% high-quality short data, cross-document attention masking, and train at a length **longer** than the target eval length. 0.5-5B tokens suffices for retrieval anywhere in 128K at 7B scale (Fu et al.). ProLong used 40B and SmolLM3 100B, but those budgets aim at broad task quality at 3-8B scale.

### Cited Findings
- **ProLong (Gao, Wettig, Yen, Chen; arXiv 2410.02660, 2024-10-03, v4 2025-12-03):** final mix 30% code repos, 30% books, 3% textbooks, 37% ShortMix (FineWeb-Edu 27%, FineWeb 27%, Wikipedia 11%, StackExchange 11%, Tulu-v2 8%, OpenWebMath 8%, ArXiv 8%). 60% long / 40% short was best; **100% long data hurt downstream long-context performance even though perplexity kept improving.** Stage 1: 64K, 20B tokens; stage 2: 512K, 20B tokens. LR 1e-5 cosine to 1e-6 per stage, 10% warmup; 4M/8M token batches. **Cross-document attention masking improved both short and long performance.** Training at 512K vs 64K (both +4B tokens, eval at 64K): recall 98.5 vs 95.0, re-rank 32.9 vs 28.0. SFT: short instruction data (UltraChat, 1B tokens) was enough; **adding even 1% synthetic long-context SFT data hurt**. 40B long tokens is about 5% of Llama-3.1's long-context budget. Ablations used 5B tokens at 64K. — [ProLong (HTML)](https://arxiv.org/html/2410.02660); [abstract](https://arxiv.org/abs/2410.02660)
- **Data Engineering for Scaling LMs to 128K (Fu et al., arXiv 2402.10171, 2024-02-15):** "500 million to 5 billion tokens are enough to enable the model to retrieve information anywhere within the 128K context"; 1-5B tokens of continual pretraining is effective and affordable; upsampling long data only from certain domains (e.g. books) is suboptimal, "a balanced domain mixture is important". — [arXiv 2402.10171](https://arxiv.org/abs/2402.10171)
- **SmolLM3:** extra long-source upsampling didn't help RULER/HELMET up to 64k once NoPE + decay mix + longer sequences + higher theta were in place; used intra-document masking. — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- **Liu et al. 2026:** 5B tokens at 32k was the continual-pretraining budget for 376M-1B hybrids; the LongCE loss helped SWA hybrids. — [arXiv 2610.10114 HTML](https://arxiv.org/html/2610.10114v1)
- **Cohere RNoPE-SWA progressive schedule:** 8k -> 32k -> 128k. — [arXiv 2501.18795 (HTML)](https://arxiv.org/html/2501.18795)

### Inferences
- ProLong (Llama-3, RoPE) and SmolLM3 disagree on whether long-source upsampling matters. SmolLM3 had NoPE layers and 100B tokens. For a 157M model on 2B tokens, natural long documents are the only source of genuine >8k dependencies, so I would still upsample them, guided by the ProLong 60/40 result.
- Document masking: use cross-document masking in the softmax layers (FlashAttention varlen). For GLA, reset the recurrent state at document boundaries (FLA kernels accept `cu_seqlens`). Otherwise packing teaches state leakage across unrelated docs. This is an inference from the ProLong/SmolLM3 masking results.
- Synthetic retrieval data: ProLong's negative result is for SFT at 8B. For a 157M model scoring 0% on copy, a **small** (1-3%) pretraining slice of synthetic MQAR/copy/key-value lookup spanning 1k-32k distances is a reasonable, testable addition. Ablate it, because it may not transfer to natural text.
- The 1,000-step V3 extension was far below every cited budget: Fu et al.'s 0.5B minimum, Liu et al.'s 5B at 32k for 376M-1B, and ProLong's 5B ablations.

### Gaps
- No source gives token requirements specifically for about 150M models. Fu et al. and ProLong are 7-8B (Fu et al.'s exact base model was not on the abstract page).
- I did not verify whether a looped core changes data needs.

## Q4. Evaluation and realistic expectations at about 150M

### Takeaway
Perplexity and simple NIAH saturate or mislead (ProLong). Use a ladder: synthetic recall (copy, MQAR, multi-key NIAH, variable tracking) at 1k-64k → RULER subsets → BABILong-style reasoning-in-haystack → HELMET recall/RAG after SFT. At 157M, expect near-perfect single-needle retrieval to be achievable within the trained length (Liu et al.'s 776M hit 100% SK1 to 64k). Multi-key/UUID retrieval, multi-hop and QA over long context will be weak. LongBench v2 is not a meaningful target at this scale.

### Cited Findings
- ProLong: perplexity (PG19) is not a reliable guide; NIAH saturates (a model scoring 100 on NIAH got 52.1 RAG and 23.1 re-rank); some long-context gains only appear after SFT, so evaluate after SFT. — [ProLong (HTML)](https://arxiv.org/html/2410.02660)
- Small-model data points: 776M GLA/GDN-NoPE hybrids: SK1 100% to 64k with SWLA + log-scaling, SK2 about 90%, SK3 about 53% at 64k (GDN). — [arXiv 2610.10114 HTML](https://arxiv.org/html/2610.10114v1). 1.3B pure recurrent: S-NIAH-3 at 4K ≤ 27.6. — [Gated DeltaNet (HTML)](https://arxiv.org/html/2412.06464)
- Large-model reference: RULER@128K 78.8-84.3 for Kimi Linear variants (48B total / 3B active). — [Kimi Linear (HTML)](https://arxiv.org/html/2510.26692)

### Inferences
- Kestrel V4 eval suite: (1) copy and two-hop at 0.5k/2k/8k/16k/32k/64k (existing tasks; fix format first); (2) RULER NIAH single 1-3, multi-key, multi-value, variable tracking at 4k-64k; (3) passkey sweep beyond trained length (extrapolation check); (4) per-position loss on held-out books/code repos in buckets (0-4k, 4-8k, ..., 28-32k); this is diagnostic only, not a target; (5) BABILong qa1-qa3 at 4k-32k; (6) short-context regression set (V3 evals) to make sure the short-task score doesn't drop; (7) parity check of C# engine output vs PyTorch at long lengths (NoPE + log scaling must be implemented identically in gguf).
- Reasonable V4 targets, all of which are guesses: NIAH-single ≥90% to 32k, multi-key ≥50% at 32k, copy >0% at 4k (any non-zero result there is a mechanism win).

### Gaps
- I did not fetch the RULER, HELMET, LongBench v2 and BABILong papers this session, so I give no benchmark definitions or baseline numbers for sub-1B models from them. I found no published RULER scores for SmolLM2/3-135M-class or Falcon-H1-0.5B.

## Q5. Efficiency: KV cache, inference on CPU, training memory

### Takeaway
Kestrel's KV cache is already small because only 5 of 20 blocks are softmax, with 2 KV heads. Long context is cheap at inference: about 2.5 KiB/token in fp16 (if looping does not duplicate KV), so 128k costs about 320 MiB. Training at 32k on an A100 is feasible for a 157M model with FlashAttention varlen + FLA chunked GLA kernels + activation checkpointing.

### Cited Findings
- Hybrid KV reductions: 3:1 hybrid gives "up to 75%" KV reduction and a 6.3x faster TPOT at 1M (Kimi Linear 1.84 ms vs MLA 11.48 ms) — [Kimi Linear (HTML)](https://arxiv.org/html/2510.26692). RNoPE-SWA: about 4x KV reduction, 44% lower latency at 132k input — [arXiv 2501.18795 (HTML)](https://arxiv.org/html/2501.18795).
- NoPE global layers develop attention sinks on the first tokens — [arXiv 2501.18795 (HTML)](https://arxiv.org/html/2501.18795). This is relevant to StreamingLLM-style sink+window eviction.

### Inferences (calculations, not sourced)
- head_dim = 640/10 = 64. KV per token = 5 layers × 2 KV heads × 64 × 2 (K,V) = 1,280 values = **2,560 B fp16 (2.5 KiB)**; q8_0 about 1.4 KiB (with block scales). Totals in fp16 / q8: 32k = 80 / about 44 MiB; 128k = 320 / about 176 MiB; 1M = 2.5 / about 1.4 GiB. The GLA states are fixed-size per layer and don't grow with length.
- **Looping:** each pass through the core sees different hidden states, so its K/V differ. A softmax layer inside the looped core therefore needs a separate KV cache per iteration, which multiplies that layer's cache by R=2. Count how many of the 5 GQA blocks sit inside the core: if all 5 do, it is effectively 10 attention layers (5 KiB/token fp16, 640 MiB at 128k). Same for GLA state (×R per looped GLA layer, but constant in length). Sharing KV across loop iterations would be a lossy approximation and is untested.
- CPU decode cost at 128k is dominated by reading the KV cache: about 320-640 MiB per generated token, roughly 15-30 tok/s ceiling at about 10 GB/s effective memory bandwidth (an assumed figure). Prefill of 128k on CPU is the real bottleneck: quadratic in the 5 (or 10) softmax layers. Use chunked prefill (e.g. 2-4k chunks) to bound memory. A sliding window on some GQA layers would cut this, but it conflicts with making all 5 layers NoPE-global.
- Training memory at 32k, batch 1 sequence: the softmax score matrix is never materialized with FlashAttention-2 (varlen). GLA chunked kernels are O(L). The largest activations are MLP/hidden tensors ≈ L × d × layers × R. With checkpointing per block, a 157M model at 32k (and likely 64k) fits on an A100 40GB. 128k probably needs checkpointing plus gradient accumulation of single sequences. Not measured; measure in the first Colab session.
- Throughput: at 32k the 5 softmax layers' attention FLOPs grow about 8x per token vs 4k, while GLA and MLP stay flat, so expect tok/s below the 18k measured at 4k. A rough guess of 10-14k tok/s needs measuring.

### Gaps
- I didn't fetch StreamingLLM, KV-quantization papers or FLA repo docs this session. I have no sourced numbers for GLA kernel memory at 32k-128k.

## Q6. Interaction with early-fusion vision and looping; recommended V4 recipe

### Takeaway
Image tokens share the same context and KV cache as text (Llama 4 early fusion trains at 256K), so a 32k text target should be sized with image-token budgets in mind. The recommended V4 plan is **train at 32k, validate to 64k, aim for 128k only via verified extrapolation**, using about 3-4B tokens over 2 months.

### Cited Findings
- Llama 4: early fusion integrates text and vision tokens into one backbone, with pre-/post-training at 256K context. — [Meta AI blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

### Inferences: concrete V4 recipe (my proposal; every number is a design choice derived from the sources above, not a verified result)
0. **Debug first (about 0 tokens):** run copy/two-hop at 512-2k on the V3 checkpoint. If copy is 0% at 512, it is a format or capability bug, not a context bug.
1. **Positional change:** set all 5 GQA layers to NoPE (Kimi Linear; Liu et al.; Cohere global-NoPE), add a log-length attention-temperature scale (Llama 4; Liu et al.), and drop PI. Keep the GLA layers NoPE. No QK-norm on those layers, or test it explicitly (Cohere found it hurts). A/B arm: RoPE with ABF theta about 1e6 at 32k, no PI.
2. **Stage A, 8k→16k, about 1.0B tokens:** 60% long (code repos per-repo concatenated, books, arXiv/long web, all ≥8k), 37-39% short high-quality (V3 pretrain mix), 1-3% synthetic recall (MQAR/copy/KV lookup, distances up to the sequence length). Cross-doc masking plus GLA state reset per document. LR about 10-20% of pretrain peak with short warmup and cosine decay. This stage also adapts the NoPE switch.
3. **Stage B, 32k, about 1.5-2.0B tokens:** same mix with a larger share of ≥32k docs. This clears the Stuffed-Mamba requirement for the GLA state to see long sequences, and lines up with Liu et al.'s 5B@32k for 376M-1B (scaled down for 157M; that scaling is an assumption).
4. **Optional Stage C, 64k, about 0.5B tokens:** ProLong found training longer than eval length helps.
5. **Beyond training length:** enable SWLA (GLA window about 4k) + log-scaled NoPE logits and test 64k-128k extrapolation (Liu et al.: 16x training-free at 776M). Only advertise 128k if NIAH multi-key holds there.
6. **SFT:** short instruction data only (ProLong), then re-run the long eval. Watch for SmolLM3-style RULER regression after reasoning/preference stages; merging checkpoints recovered it there.
7. **Vision:** reserve the image-token budget inside the 32k. Include a few long interleaved image+text samples in Stage B if V4 is multimodal.
8. **C# engine:** implement NoPE + log scaling + optional SWLA in gguf. Decide whether loop iterations get separate KV caches (they should). Add q8 KV and chunked prefill. Run parity at 32k.
9. **Gate criteria per stage:** short-context eval drop ≤1-2%; NIAH-single ≥90% at the stage length; copy > 0.
- Budget: about 3-3.5B tokens total ≈ 2 months of the stated Colab budget. Stage A alone (1B tokens) is a one-month go/no-go checkpoint.

### Gaps
- No source tests NoPE conversion of an already-pretrained RoPE layer at this scale. The adaptation cost (Stage A) is a guess.
- The effect of the looped core (R=2) and PKM layers on long-context retrieval has no literature I found.
- No sourced data on how many tokens per image Kestrel's vision path uses. That is a project-internal number.
