# GLM-5.4: primary-source check (read 2026-12-07 in a browser)

Sources (both read in full in the built-in browser on 2026-12-07):
- Z.ai blog, "GLM-5.4: Toward Generalized Coding with Our First Loop Transformer", dated 2026-11-23, https://z.ai/blog/glm-5.4
- Z.ai developer docs, https://docs.z.ai/guides/llm/glm-5.4

These supersede the secondary-source GLM-5.4 numbers in `looped_transformers.md` and `open_weight_releases_2026.md`. Where they conflict, use this file.

## Verified facts
- **What it is:** Z.ai's first flagship "Loop Transformer". It was adapted from the pretrained GLM-5 base by continued training, not trained looped from scratch.
  - Z.ai's reason: "looped models trained from scratch still lag behind unshared models under the same pre-training compute budget."
- **Layout:** read from the architecture figure. The blog text says "loops 28 layers of the GLM-5 base model for two iterations". 78 layers total:
  - **Prelude:** L1–26 (26 layers). L1–2 each have their own sparse-attention indexer; L3–26 reuse top-k indices.
  - **Loop pass 1:** L27–54 (28 layers).
  - **Loop pass 2:** the same L27–54 weights again.
  - **Coda:** L55–78 (24 layers).
  - Then final RMSNorm and LM head.
- **Gated progressive update ("Damp Gate"):**
  - Per pass: x_k = x_{k-1} + β_k ⊙ (h_k − x_{k-1}), where β_k comes from a Linear + sigmoid over the RMSNorm of the state.
  - Gates are independent per iteration and per token.
  - Reason: writing loop outputs directly into the hidden states made activation norms blow up.
  - After training, pass 1 writes conservatively (small β) and pass 2 opens the gates. Harder tokens get larger pass-1 writes.
- **Hybrid KV cache:**
  - Pass 2 reuses pass 1's sparse KV for each layer (per-layer cache: KV latent + top-k, k = 2048 in the figure).
  - Pass 2 also keeps its own new KV inside a local sliding window. The figure labels it "Pass 2 SWA KV, 128-tok window"; the label is small, so treat 128 as a likely reading.
  - Attention is a "two-bank sparse MLA": one softmax over the sparse prefix from pass 1 plus the local window from pass 2.
  - Net cost: an extra loop costs one sliding window of KV, not a second full-context cache.
- **Sparse attention index reuse:** pass 2 reuses pass 1's indexer output. This performed "nearly identically" to recomputing the indices.
- **Validation ladder:** the loop architecture was tested at 1B, 4B, 30B and 750B base sizes.
- **Iso-parameter ablation:** 30B model with the same architecture as the 750B base, ~10% more total training compute. Evaluated after 200K long-context SFT, thinking mode on. Read from the blog table:

| Benchmark | Baseline | + Loop | Improvement (points) | Avg. length change |
|---|---|---|---|---|
| AIME25 | 19.17 | 30.42 | +11.3 | −635 tokens (−2%) |
| GPQA-Diamond | 47.58 | 56.26 | +8.7 | −2,473 tokens (−11.7%) |
| AA-LCR | 40.33 | 47.67 | +7.3 | −539 tokens (−9.7%) |
| MMLU-Pro | 71.65 | 75.05 | +3.4 | −863 tokens (−14.9%) |
| IFBench | 50.20 | 53.47 | +3.3 | −763 tokens (−13.0%) |

  - **Correction:** a secondary source (via VentureBeat) gave "+15% MMLU-Pro, +12% GPQA". The primary table shows +3.4 and +8.7 points.
  - The largest gains are on math, science reasoning and long context; the smallest are on knowledge (MMLU-Pro) and instruction following.
- **Z.ai's framing:** "memory-intensive tasks benefit from more parameters, while reasoning-intensive tasks benefit from more effective compute."
- **Limitations stated by Z.ai:** it falls into overly long "marathon thinking" loops. Adaptive compute (more iterations for harder tokens) is listed as open future work.
- **Input:** the figure's "Input Embedding" box reads "Text Embedding + Projected 24-layer ViT Features". GLM-5.4 therefore uses a separate ViT encoder whose features are projected into the token stream; it is not encoder-free.
- **Modalities and limits:** input video, image, text and file; output text. Context 1M; max output 128K.
- **Serving speed:** up to 200 tok/s off-peak and 70–80 tok/s at peak. Z.ai credits fused kernels for this.
- **Open weights:** "We plan to open-source the model weights responsibly after completing necessary safety hardening." No date, no license.
- **No arXiv paper.** The blog is the research write-up. Parameter count: the blog says "at the 750B scale"; it does not give a separate active-parameter figure.

## Takeaways for Kestrel V4 (inference)
1. Kestrel already uses a prelude / loop / coda split (5 entry + 10 core × R + 5 exit). GLM-5.4 validates this shape at 750B. Its ratio is 26 : 28×2 : 24, so the loop is about 36% of unique layers; Kestrel's core is 50%.
2. **Adopt the Damp Gate:**
   - x ← x + σ(W·RMSNorm(x)) ⊙ (h − x), per token and per pass.
   - Cost: about d_model + 1 parameters per pass with a scalar gate, or d_model² for a vector gate. A 640→1 or 640→640 linear is ≤0.41M params.
   - Use the same zero-ish initialization as ELR / Inkling 2 Mini.
3. **Adopt the hybrid KV for the 2 attention blocks inside Kestrel's core:**
   - Pass 2+ reuses pass 1's KV, plus its own sliding window of 128–512 tokens.
   - This keeps the KV cache from multiplying by R at 32k–128k context. It matters for the C# CPU engine.
   - The GLA blocks keep their per-loop recurrent state (fixed size).
4. GLM-5.4's iso-parameter gains are biggest on reasoning and long context and smallest on knowledge. This matches Ouro's "looping does not add knowledge storage". Kestrel V4 should therefore still raise knowledge through data and tokens (and PKM), not through looping.
