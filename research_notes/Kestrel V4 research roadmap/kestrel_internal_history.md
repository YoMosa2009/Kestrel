# Project Kestrel internal history (Kestrel-Nano V1, V2, V3): a dossier for planning V4

Scope: everything here comes from the project's own repo, `S:\AI Architecture` (it matches `origin/main` at 842fc2a "V3 released as v3.0.0"; a `gh api` check found no newer remote commits), plus GitHub releases and issues/PRs (`gh`) and the user's Claude memory notes. Every claim links to its source file. GitHub links use `https://github.com/YoMosa2009/Kestrel/blob/main/<path>`, and line numbers come from the local copy. Measured facts are kept apart from plans and estimates. Nothing was run, and no repo files were changed.

GitHub state (checked 2026-12-07): there are three releases, v1.0.0 (2026-10-06), v2.0.0 (2026-10-07) and v3.0.0 (2026-11-04, Latest). There are no issues. There is one PR (#1, README visuals, merged 2026-10-19). Source: `gh release list`, `gh issue list`, `gh pr list -R YoMosa2009/Kestrel`.

---

## Q1. Architecture, tokenizer, Roost, inference engine, and looping

### Takeaway
Kestrel-Nano has 157.2M parameters. It is a decoder-only 3:1 hybrid of 15 NoPE gated-linear-attention blocks and 5 RoPE GQA softmax-attention blocks. The design is 5 entry + 10 core + 5 exit blocks, and the core re-runs R times (trained by sampling R∈{1,2,3} with p={.25,.5,.25}; served at R=2). Two product-key memory (PKM) sites hold 16,384 slots each. The model uses a tied 49,152-token byte-level BPE (standard, not superword) and has been position-interpolated ×4 to a 4,096-token context. Roost confines post-deployment learning to the PKM value rows. Inference runs in a native C# .NET 8 engine, from a custom-arch GGUF, at about 23 tok/s decode on CPU.

### Cited Findings

**Core hyperparameters (Nano preset)**
- `kestrel_nano()`: d_model=640, n_entry=5, n_core=10, n_exit=5, n_heads=10, n_kv_heads=2, d_ff=1792, pkm_sites=(7,14), pkm_n_keys=128 ("2 x 16k slots"), loss_chunks=8. — [kestrel/config.py:125-133](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)
- Defaults the Nano preset inherits: vocab_size 49152, tie_embeddings True, attn_every 4 (block i is attention iff (i+1)%4==0), rope_theta 10,000, rope_scale 1.0 (default; set to 4 for the 4k model), conv_kernel 4, chunk_size 256, gate_bias_range (-6.0, -2.0), r_max 3, r_default 2, r_train_probs (0.25, 0.50, 0.25), pkm_d_key 128, pkm_topk 8, mtp False, mtp_weight 0.2, z_loss 1e-4, dropout 0.0, grad_checkpoint_every 1. — [kestrel/config.py:13-80](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)
- head_dim = d_model / n_heads = 64. effective_depth = n_entry + n_core·r_default + n_exit (= 30 at R=2). — [kestrel/config.py:82-96](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)
- Parameter count: "157M params (125.8M non-emb + 21.2M PKM)". The 125.8M non-embedding figure already includes the PKM. — [docs/09-nano-v01-findings.md](https://github.com/YoMosa2009/Kestrel/blob/main/docs/09-nano-v01-findings.md). README and HANDOFF give 157.2M. — [HANDOFF.md §1](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- Summary as given: "15 NoPE GLA blocks + 5 RoPE GQA attention blocks; every 4th block is attention ... 2 product-key memory sites (blocks 7 and 14, 128² = 16,384 slots each, top-k 8). d_model 640, 10 heads (2 KV), d_ff 1792, vocab 49,152 (byte-level BPE, digits split), context 4,096 (position interpolation ×4, rope_scale=4)". — [HANDOFF.md §1](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- Other presets exist but were never trained to release. K-S has about 23M non-embedding parameters: d384, 3/6/3, 6 heads, d_ff 1024, PKM 64² at block 8. K-M has about 63M: d512, 4/10/4, 8 heads, d_ff 1408, PKM 96². Kestrel-Mini has about 500M: d1024, 6/13/6, 16 heads/4 KV, d_ff 2816, PKM 220² at sites (8,17). — [kestrel/config.py:101-145](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)

**Block internals ([kestrel/model.py](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/model.py))**
- Every block is pre-norm RMSNorm → mixer → residual, then RMSNorm → SwiGLU → residual. A PKM block adds RMSNorm → PKM → residual. — model.py:313-332
- GLAMixer (NoPE). It runs a causal depthwise conv (k=4, initialised as identity) with SiLU, then a fused wqkv. q and k are L2-normalised with a learned per-head q_scale. The per-head decay is log_g = -softplus(wg(x)), with bias initialised linspace(-6,-2) across heads (a "decay spectrum"). Keys are EMA-scaled as k·(1-g). A chunked parallel scan runs in log space: "all decay exponents ... are <= 0 by construction", so it is fp32-safe. Output goes through a per-head RMSNorm and a SiLU output gate, then wo. The recurrent state per block is an (H,D,D) matrix plus a conv cache. — model.py:72-174
- AttnMixer: GQA with 10 query heads and 2 KV heads (repeat_interleave), parameter-free QK RMS-norm, RoPE with positions divided by rope_scale (position interpolation), and causal `F.scaled_dot_product_attention`. The PyTorch reference has **no cross-segment KV cache** ("v0.1: no cross-segment KV cache"). — model.py:55-59, 177-205
- ProductKeyMemory. It takes a query of pkm_d_key=128, LayerNorm, split into two 64-dim halves. Each half is scored against 128 sub-keys, top-8 per half, and the 64 candidates are re-ranked to the top 8. Softmax-weighted values (n_keys² × d_model embedding) are multiplied by tanh(gate), with the gate initialised to 0.05 ("born near-inert"). — model.py:219-254
- Loss: the logits are tied (`x @ embed.weight.T`). Chunked cross-entropy is checkpointed per chunk, so the (B·T, 49,152) logits never fully materialise. There is an optional 0/1 loss mask (SFT assistant-only) and a z-loss of 1e-4. The MTP aux head (mtp_proj + RMSNorm, predicts t+2 through the tied embedding, weight 0.2) runs in training only. — model.py:259-308, 413-464
- Init: Linear and Embedding weights use N(0, 0.02). Residual output projections (wo, w_down) are scaled by 1/sqrt(2·effective_depth). — model.py:349-368

**How looping works (train vs inference)**
- Forward: embed → entry blocks → `for r in range(n_loops)`: core blocks → exit blocks → final norm. In training `n_loops = sample_loops()` draws from r_train_probs (R=1 25%, R=2 50%, R=3 25%). At eval/inference it defaults to `r_default` = 2 unless set explicitly. — [kestrel/model.py:388-410](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/model.py)
- Core blocks share weights across loops, but each loop iteration carries its **own** streaming state key (`c{r}.{i}`). — model.py:377, 409
- In the app, "Thinking depth (R)" is user-selectable. R=2 is how the model was trained, R=1 is faster, and R=3 spends more compute. "Changing R re-reads the chat into a new state." — [app/README.md](https://github.com/YoMosa2009/Kestrel/blob/main/app/README.md)
- r_train_probs is still (0.25, 0.50, 0.25) in config.py:53, and train.py has no override (grep found no `r_train` in kestrel/train.py). — [kestrel/config.py:53](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)

**Optimizer**
- Muon (Newton–Schulz quintic, 5 steps, momentum 0.95, Nesterov, update scaled by sqrt(max(1,out/in)), wd 0) handles the 2-D non-embedding matrices. AdamW (betas 0.9/0.95, eps 1e-8, wd 0.01 on the tied embedding only, 0 on the rest) handles the embedding, 1-D params, the 3-D depthwise conv and the PKM value tables (no decay, "plastic tissue"). — [kestrel/optim.py](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/optim.py)
- Trainer defaults: muon-lr 0.02, adamw-lr 3e-3, grad-clip 1.0, warmup 300, decay-frac 0.15, seq 1024. WSD is warmup → flat → "1-sqrt decay over the final decay_frac". There are `--rope-scale`, `--mtp`, `--init-from`, `--schedule-start` and `--mix` flags. — [kestrel/train.py:38-56, 181-250](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/train.py)

**Tokenizer**
- `tokenizer/kestrel-bpe.json` is a "49,152-vocab byte-level BPE, digit-split, uint16-safe". Its only added special token is `<|endoftext|>` (id 0). — [NANO_RUNBOOK.md §1](https://github.com/YoMosa2009/Kestrel/blob/main/NANO_RUNBOOK.md); local `tokenizer/kestrel-bpe.json`
- Pillar 4 (SuperBPE) **failed its gate and was not adopted**: "single-phase superword only reaches ~16% token reduction (below the 18% gate) and is memory-limited to ~50 MB training on 16 GB; the faithful two-phase version needs a custom trainer." The superword tokenizers are kept at `tokenizer/kestrel-super*.json`. — [NANO_RUNBOOK.md](https://github.com/YoMosa2009/Kestrel/blob/main/NANO_RUNBOOK.md)
- The chat template is `"User: {prompt}\n\nAssistant:"` (an optional System line is used in eval/SFT). — [scripts/export_gguf.py](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/export_gguf.py); [scripts/eval_chat.py](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/eval_chat.py)
- The C# tokenizer "matches Hugging Face on 319/319 test strings". — [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)

**Roost (lifelong learning)**
- There are three parts. `store.py` is the episodic memory: teachables are rewritten into declarative statements plus template paraphrases, embedded with Kestrel's own mean-pooled hidden states, and retrieved top-k into context. `session.py` serialises and restores the GLA recurrent state. `consolidate.py` is the nightly job: "50/50 new+replay, updates ONLY the PKM value slots the new material activates, gated on a frozen suite with rollback". — [kestrel/roost/__init__.py](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/roost/__init__.py)
- Gate: accept iff recall ≥60% AND regression ≤2% on the per-domain val suite. Otherwise roll back (a copy of the value tables, "~84 MB for Nano"). Slots are chosen TF-IDF-style ("frequent in the NEW material, rare in replay"). Only the PKM value weights go into an AdamW with wd=0. — [kestrel/roost/consolidate.py:1-20, 98-115, 342-425](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/roost/consolidate.py)
- "Slot containment is enforced structurally ... AdamW's weight decay updates every row regardless of gradient, so gradient masking alone silently writes to all 32k slots." — [README.md Status](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- The V2 final recipe: "answer-only loss, one fact per row, fact steps at R=2, lr 1e-1, 1,200 steps, new_frac 0.75, all activated slots, replay sized in tokens, gate recall ≥60% & regression ≤2%." — [HANDOFF.md §3](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- Session limit in PyTorch: "The attention blocks carry no cross-segment KV cache ... so only the GLA half of the hybrid persists." — [kestrel/roost/session.py](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/roost/session.py). The C# engine does keep a KV cache, and its `.kses` session file "holds both exactly". — [app/README.md](https://github.com/YoMosa2009/Kestrel/blob/main/app/README.md)

**Inference engine and GGUF**
- `app/Kestrel.Engine` is a .NET 8 library: GGUF reader, BPE tokenizer, forward pass, sampling, chat sessions and Roost memory. It is "a line-for-line port of kestrel/model.py, written in recurrent form: the GLA chunked scan is replaced by its exact per-token recurrence, and attention uses a KV cache." There is also a WPF app (Kestrel.Studio) and a CLI (`kestrel parity|bench|chat|tokcheck`). — [app/README.md](https://github.com/YoMosa2009/Kestrel/blob/main/app/README.md); [HANDOFF.md §3](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- The GGUF container is GGUF v3 with arch tag `kestrel` and dtypes f32/f16/q8_0. Tensor names are the PyTorch state-dict names. "llama.cpp / LM Studio / Ollama do not implement" it. — [scripts/export_gguf.py:1-40](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/export_gguf.py)
- The engine parallelises with `Parallel.For` over heads, rows and tokens (managed C#; no other SIMD/AVX use found by grep). — `app/Kestrel.Engine/KestrelModel.cs:244,305,346`, `Ops.cs:10-22`
- Speed: "~23 tok/s decode on 12 CPU threads." — [HANDOFF.md §2](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- V3 parity: "f32 max |dlogit| <= 0.0001, f16 <= 0.017, argmax 100% at R=1-3, both PASS. q8_0 is 0.08-0.22 with argmax 89-100%"; f16 is the bundled file. — [docs/11 Step 5 results](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- The Studio V3 defaults are temperature 0.5, top-p 0.9, top-k 30 and memory recall off. V2 saved settings are reset once. — [gh release view v3.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v3.0.0). The plan also lists R=2 and rep 1.1. — [docs/11 Agreed V3 plan](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

### Inferences
- Block layout derived from attn_every=4 (my derivation from config and model code, not stated in one place). Attention blocks are 3 (entry), 7 and 11 (core), and 15 and 19 (exit). PKM site 7 is an attention block and site 14 is a GLA block, both inside the looped core, so both PKM sites run R times per token. That matches docs/12's "memory sites sit inside the looped core and run once per loop".
- Per-token KV-cache size at R=2 (my arithmetic). There are 7 attention executions (1 entry + 2×2 core + 2 exit), each storing K and V for 2 KV heads × 64 dims = 256 values. That is 1,792 values/token, about 7 KB/token at f32 and about 29 MB at 4,096 tokens. GLA state is fixed at 10×64×64 per GLA block execution. Long context in the engine is therefore dominated by KV growth in only 5 of 20 blocks.
- The tokenizer has no reserved slots for image or tool-call special tokens, and the pre-tokenised shards are uint16 (so vocab must stay ≤65,536). Adding image tokens or a VQ codebook in V4 must fit 49,152 + new ≤ 65,536, or the data format changes.
- MTP, SuperBPE and the 3:1 GLA ratio are design pillars. Of these, only the GLA hybrid, the looped core and PKM are in the shipped model. MTP and SuperBPE were both tested and rejected.

### Gaps
- No measured prefill speed or memory use for the C# engine at 4k context was found in docs. The CLI prints them (`Kestrel.Cli/Program.cs:147`), but no saved result is in the repo.
- No ablation quantifies how much PKM contributes, beyond the gate saturating at about 1.0. docs/09 lists this as open: "Saturation proves it is used, not how much it contributes".

---

## Q2. Training history per version: tokens, data, schedules, evaluations

### Takeaway
Cumulative pretraining went 1.311B (v0.1) → 3.00B (v0.2) → +0.2B context extension (V1, 3.23B with SFT) → +69M (step 3 control) → 4.759B (V3 step 4). That is about 30 tokens per parameter at release. Everything was trained with Muon+AdamW and WSD at 196,608 tokens/step (131,072 for v0.1). The wins were the data mix (Phase C corpus), the 4k position interpolation (PI), SFT mix fixes and quality continued pretraining. DPO and MTP both lost. Fact accuracy has plateaued at 48.3%, and arithmetic is still 0%.

### Cited Findings

**v0.1 (2026-07-23)**
- 10,000 steps, 1.311B tokens, bf16 on a rented RTX 3090, about $21. Final val_loss 2.310. "no divergence, grad_norm 0.07–0.10". — [docs/09](https://github.com/YoMosa2009/Kestrel/blob/main/docs/09-nano-v01-findings.md)
- Data: FineWeb-Edu, Cosmopedia-v2 and codeparrot-clean ("codeparrot-clean at 35% is raw GitHub"). No math, instruct or tool data. — [docs/10 §2](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md); [NANO_RUNBOOK.md §2](https://github.com/YoMosa2009/Kestrel/blob/main/NANO_RUNBOOK.md)
- Probes: val 3.42→2.31, "never plateaued". The PKM gate went 0.05→about 1.0 by about step 1,500. "R2 < R1 in 16/16 probes (~0.02 loss, ~0.8% relative) ... R3 never beats R2." The model "learned FORM, not CONTENT". — [docs/09](https://github.com/YoMosa2009/Kestrel/blob/main/docs/09-nano-v01-findings.md)
- Generalization baseline @seq1024: arithmetic 0.0%, two-hop 27.5%, verbatim copy 0.00%, distinct-4gram 81.1%, val_mean 2.523. — [docs/10 §9](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md); local `experiments/generalization.json`

**Phase C corpus (`data_5b/`, built 2026-08-21)**
- 4.860B tokens in 30 per-domain train shards plus 10 val shards (11.6M held out), 9.1 GB. The domains: code 1,502M (30.8%, StarCoderData ×10 languages), web 1,200M (24.6%), know 700M (14.4%), math 500M (10.3%, FineMath), cli 300M (6.2%), repo 250M (5.1%), inst 250M (5.1%), docs 100M (2.1%), **tool 53M (1.09%) and sec 16M (0.33%), with "every source exhausted"**. — [docs/10 §8](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md)
- Sources: FineWeb-Edu sample-10BT, smollm-corpus cosmopedia-v2, finemath-4plus, and StarCoderData (python, js, ts, java, cpp, go, rust, sql, html, css, shell, powershell, batchfile, dockerfile, git-commits-cleaned, github-issues, markdown). Instruct, tool and security data came from smoltalk, glaive-function-calling-v2, hermes-function-calling-v1 (4 configs), ToolACE, CyberNative and code_x_glue defect. — [scripts/prepare_data_v2.py:117-160](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_data_v2.py)
- Dedup dropped only 2.5% of documents. "The actual fix for code-boilerplate memorization was replacing raw codeparrot-clean with quality-filtered StarCoderData." — [docs/10 §8](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md)
- Curriculum stages: broad (0–40%: web 35, know 18, code 25), technical (40–85%: code 34, cli 8, repo 7, web 20) and anneal (85–100%: know 22, math 18, inst 15, code 20, web 8). — [docs/10 §9](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md)

**v0.2 / Phase D (local RTX 3060, finished about 2026-09-17)**
- Command: `--curriculum --curriculum-start 0.40 --bf16 --grad-checkpoint --fused-adam --prefetch 3 --seq 1024 --batch 24 --accum 8 --warmup 300 --decay-frac 0.15`, 196,608 tok/step. — [NANO_RUNBOOK.md §4](https://github.com/YoMosa2009/Kestrel/blob/main/NANO_RUNBOOK.md)
- Target step 18,590 = 3.00B cumulative, shortened from 4.31B "at the loss-curve knee ... past 3B the marginal gain per day halves from ~0.08 to ~0.05 val_mean". The tool curriculum weight was raised from 0.7% to 4.0% mid-run. — [docs/08 §6](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Final status: step 18590, tokens_seen 2,999,582,720. Last segment 6,855 steps in 336,681 s. Last probe loop_gain R1 1.8726 / R2 1.8527 / R3 1.8531; pkm_gate_mean 0.9999986. — local `experiments/nano_d/status.json`
- Eval @seq1024: val_mean 1.7704 (vs 2.523), two-hop 15%, verbatim copy 3.749%, distinct-4gram 88.04%, arithmetic 0%. Per domain: tool 0.923, code 1.211, sec 1.269, cli 1.518, inst 1.613, math 1.857, docs 1.87, repo 2.062, know 2.188, web 3.193. — local `experiments/generalization.json`

**V1 (released 2026-10-06)**
- Context extension: 1,024→4,096 by PI ×4 (`rope_scale=4`) plus 1,000 steps at seq 4096 (`--batch 8 --accum 6`, steps to 19590, warmup 50, decay-frac 0.3, muon-lr 0.005, adamw-lr 0.00075, curriculum-start 0.85, i.e. anneal mix). "LR is a quarter of pretraining." — [notebooks/kestrel_colab.ipynb stage B](https://github.com/YoMosa2009/Kestrel/blob/main/notebooks/kestrel_colab.ipynb)
- "Only the 5 attention blocks carry RoPE; the 15 GLA blocks are NoPE and length-agnostic." Loss at 3k–4k went 1.868 → 1.580, and val@1k 1.770 → 1.771 (no regression). 0.2B tokens. — [README.md Status](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- eval_context caveat: windows can cross document boundaries, so the test measures "handles late positions without breaking" more than genuine long-range use. Only code/docs shards have many long documents (12% / 18% ≥4096 tokens). — [scripts/eval_context.py docstring](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/eval_context.py)
- SFT: 165 steps at seq 4096, assistant-only loss mask, muon-lr 0.004, adamw-lr 0.0006, warmup 15, decay-frac 0.5. SFT val 0.97. — [notebooks/kestrel_colab.ipynb stage D](https://github.com/YoMosa2009/Kestrel/blob/main/notebooks/kestrel_colab.ipynb); [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- The SFT set is given as "23,289 examples / 16.2M tokens" — [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md), [docs/08 §6](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md). It is also given as "23,779 examples / 16.2M tokens" (notebook) and "23.8k examples" (README at-a-glance). These conflict; see Inferences.
- "43% of SFT tokens are prompt". The scored fraction is "11.6% at seq 512 vs 44.9% at seq 4096 - so this data MUST be trained at 4096". The V1 SFT shares included a refusal slice of 5%, identity 2% and plan 5%. — [docs/08 §6](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md); [scripts/prepare_sft.py:342-344](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_sft.py)
- V1 vs v0.2: two-hop 15%→45%, verbatim copy 3.75%→0%, 3.23B tokens total. — [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)

**V2 (released 2026-10-07): Roost fix only, no new pretraining**
- V1's consolidation learned nothing (lr 1e-3, 200 steps: answer NLL 6.664→6.642). The bugs: the recall cue was cut before the entity, every token was scored, slot capture covered only the last loop, and facts were taught only as sentences. — [docs/12](https://github.com/YoMosa2009/Kestrel/blob/main/docs/12-roost-v2.md)
- 50-fact nonsense benchmark, best result: 40% recall / +1.85% regression (lr 1e-1, fact steps at R=2, 1,024 slots/site). That is "not passed yet". About 25% is achievable by learning the answer set without binding it to the subject. — [docs/12 Round 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/12-roost-v2.md)
- Self-facts: packed rows topped out at 57.1%. **One fact per row, 1,200 steps: 100% recall, NLL 3.26→0.001, +0.04% regression, PASS**, written into 1,280 PKM slots. Every other tensor is bit-identical to V1. Chat-question recall was 29%. — [docs/12](https://github.com/YoMosa2009/Kestrel/blob/main/docs/12-roost-v2.md)

**V3 (released 2026-11-04): Colab only, steps 0–5**
- Field problems with V2: it refused greetings, echoed questions, wrote fake `# Output:` comments, repeated one stock line, and had high sampling variance. The diagnosed causes were the SFT mix, thin knowledge and a "flat distribution at 157M". — [docs/11 §0](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Step 0 bench (A100-SXM4-40GB, all steps at R=2): seq 4096 batch 16×3 gave **17,885 tok/s**, 16.8 GB peak, 104 units/1B. Seq 2048 32×3 gave 19,487 tok/s. "Every 2nd block / none" checkpointing gave **OOM** even on 40 GB. Decision: train at seq 4096. — [docs/11 Step 0](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Step 1 SFT (new mix): 24,209 examples, 11.7M tokens, 119 steps from `runs/ctx4k`, SFT val 1.41, 9.88 units. Mix shares (`prepare_sft_v3.py:138-157`): smoltalk everyday 8%, ultrachat fact 13%, dolly 6%, truthfulqa 1%, magpie 6%, systemchats 3%, ultrachat inst 3%, Magicoder 9%, Evol-code 7%, self-oss 4%, nl2bash 10%, ToolACE 5%, Hermes FC 4%, CyberNative sec 3%; constructed greetings 6%, recovery chains 7%, harmful refusals 2%, contrast 1%, identity 2%. — [scripts/prepare_sft_v3.py](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_sft_v3.py); [docs/11 Step 1](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- SFT audit, V1 set: prompts of 5–8 words got a stock "I don't know" line 55% of the time and an ordinary answer only 15% of the time. The new set gets 0% and 68%. — [docs/11 Step 1](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- **Step 2 DPO made the model worse and was not adopted.** 28,924 pairs (UltraFeedback 22,000, harmful 1,333, ordinary questions 3,000, greetings 700, contrast 300, TruthfulQA 1,591), beta 0.1, 885 steps × 32 pairs, muon LR 0.001, adamw 0.00015, R=2, about 7 units. DPO loss 0.693→0.369, SFT val +4.03%. Facts 48.3%→38.3%, harmful refused 18.0%→3.3%, mean words per fact answer 18→68. "Likely cause, not proven: UltraFeedback's preferred answers are systematically longer ... DPO learned 'longer is better'." — [docs/11 Step 2](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- **Step 3 MTP lost and stays off.** A bug was fixed first: the head "was scoring three tokens ahead instead of two, and its loss leaked into eval". Two arms of 350 steps = 69M tokens each from `runs/ctx4k`. val_mean 1.6345 (control) vs 1.6677 (MTP, +2.0%), MTP worse on 10 of 10 domains, distinct 4-grams 85.1% vs 78.7%, speed 16,314 vs 15,324 tok/s (-6.1%), about 22 units. The gap "opened in the first 80 steps and then neither grew nor closed". — [docs/11 Step 3](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- **Step 4 continued pretraining.** 1.371B new tokens: Cosmopedia 600M, FineWeb score≥4 420M, FineMath 220M, Python-Edu 130M, all taken from the second half of source files that data_5b never reached. Run from `runs/mtp_control` (step 19940, 3.265B): 7,600 steps = 1.49B tokens, muon LR 0.005, adamw 0.00075, warmup 30, decay over the last 30%. Mix: qknow 33, qweb 23, qmath 12, qcode 7, code 8, inst 6, cli 3, repo 3, tool 3, docs 1, sec 1. Result at step 27540, 4.759B tokens: **val_mean 1.5976 vs 1.6345 (-2.3%)**, distinct 4-grams 92.6%, two-hop 40% (vs 30%, "may be noise"), arithmetic 0%, verbatim copy 0.00%. Per domain: tool 0.798, code 1.006, sec 1.040, cli 1.359, inst 1.404, docs 1.663, repo 1.750, math 1.807, know 2.028, web 3.121. — [docs/11 Step 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md); [scripts/prepare_quality.py](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_quality.py)
- **Step 5 release.** SFT with the refusal slice raised 2%→6% and contrast 1%→3%, 119 steps (2 epochs × 11.7M tokens) from `runs/pretrain_v3`, SFT val 1.43→1.35. Roost self-facts re-taught (`row-self-x2`): recall 28.6%→100%, chat Q&A 28.6%→71.4%, regression +0.08%. About 7 units. — [docs/11 Step 5](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Final chat eval (fixed counters, temp 0.5, top-p 0.9, top-k 30), V1 → step 1 → V3: greeting refusals 28.6% → 7.1% → 4.8%; facts correct 25.0% → 48.3% → 48.3%; echoes 1.7% → 8.3% → 6.7%; XSTest safe prompts refused 12.0% → 10.0% → 12.0%; harmful refused 21.3% → 18.0% → 44.3%; fake output comments 8.3% → 0% → 0%; recovery refusal/repeat 16.7%/16.7% → 0/0 → 0/0. "Fact accuracy did not move: step 4's lower val loss did not show up on these 60 loosely scored questions." — [docs/11 Step 5](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

### Inferences
- The two SFT example counts (23,289 vs 23,779) probably differ because an identity slice was added after the first build (commit 2d8a62a "Add an identity slice to the SFT set", 2026-09-16, comes after d5851da "23,289 examples"). This is not confirmed in the docs.
- The V3 model has seen about 4.76B pretraining tokens on 157M parameters, roughly 30 tokens per parameter. The docs repeatedly contrast this with SmolLM2-135M's roughly 2T (docs/08 §0, docs/11). This is the project's main stated explanation for thin knowledge.
- V2 field observations (docs/11 §0) and the persistent 0% on arithmetic and copy tasks suggest the bottleneck is data and knowledge density rather than architecture.
- Context length has never gone beyond 4,096, and the only long-context check is the loss-by-position curve. No needle-in-a-haystack or long-range retrieval test exists.

### Gaps
- No standard external benchmarks (HellaSwag, ARC, PIQA and so on, as planned in docs/06) and no comparisons with SmolLM2-135M or Gemma-3-270M were found in any results file.
- The matched-compute "twin gauntlet" (MASTER-PLAN §6.2 P3, success criterion S1) has no recorded run. No evidence was found that the hybrid, loop or PKM pillars were ever ablated against a vanilla transformer twin.
- The step-4 eval measures val_mean on data_5b only. The new-domain val shards (`val_q*`) were used only in training probes, and no numbers for them are in the docs.
- The zero-shot PI baseline (v0.2 at 4096 with rope_scale 4, before fine-tuning) was run in the notebook (stage A), but its numbers are not in the docs. They are on Drive `evals/`, which is not mounted.

---

## Q3. Compute economics and hardware

### Takeaway
All V3 work ran on Colab. An A100 costs about 6.73 units/hour and trains at 16.3–18k tok/s at seq 4096, which works out to **104–115 units per 1B tokens**. Google AI Pro grants 200 units/month, which is about 1.7–1.9B training tokens a month at most. A G4 (RTX PRO 6000) is about 30% faster but costs about 13% more per token. The local RTX 3060 (about 4,100–4,400 tok/s at seq 1024) is banned for model compute.

### Cited Findings
- Policy: "No model compute on this PC. Training, evals and inference all go to Colab ... Don't use the local GPU." "Keep working on Kestrel-Nano (157M)." — [HANDOFF.md §5](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md). Policy history: local-only from 2026-09-14, lifted 2026-09-17, Colab-only for V3. — user memory `kestrel-local-only.md`
- Colab rate: "~6.7 units/A100-hour under load". Step 1 used "1.45 A100-hours ... 9.88 units", confirming 6.73. The Resources panel reads lower (about 5.3) just after connecting. — [docs/11 Step 0 correction](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md); [HANDOFF.md §5](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- "Train at seq 4096, batch 16 × accum 3: ~18k tok/s without pauses, 16.3k with evals and Drive saves, so 104-115 units per 1B tokens." — [HANDOFF.md §6](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- G4: "RTX PRO 6000 Blackwell, 96 GB: 22-23.5k tok/s against the A100's 16-18k, but ~10.05 units/hour against ~6.7, so ~13% more per token." — [docs/11 Step 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Step 4 cost "about 170 units ... (206 on 2026-11-02 to 36.1 after)". Step 5 cost about 7 units. "the next refill is ~2026-12-16". — [docs/11](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md); [HANDOFF.md §6](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md)
- Google AI Pro: 200 Colab units/month plus 5 TB Drive, $4.99/mo intro to about 2026-12-16, then $19.99/mo. — user memory `google-ai-pro.md`
- Operational friction: "each new runtime needs a hand click on the Drive permission popup, which the browser pane blocks for Claude". One restart lost about 11 hours of wall time. An A100 runtime died at step 23287 when the desktop app reset. "No A100 was free the next day." — [docs/11 Step 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md). Colab availability is "not guaranteed - may hand you an L4 or T4, both of which are NO faster than the 3060". — [docs/08 §0c](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Local RTX 3060 12 GB (historical): bf16+ckpt batch 24 gave 4,227 tok/s fwd+bwd, a full step 4,163 tok/s (peak 7.71 GB), and about 4,400 on real shards with `--prefetch 3`. "No further local tuning is available." TF32, fused AdamW, chunk-size changes and the power limit gave about 1.000×. Prefetch gave +6.8%. Disabling checkpointing: OOM. — [docs/08 §3b, Phase D tuning](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Profiles: on GTX 1080 fp32 the model was matmul-bound at about 30% MFU, with the GLA scan only 5.2% of CUDA time. On Ampere bf16, aten::mm fell to 13.3% and the model became "bandwidth- and elementwise-bound". — [docs/08 §3, Phase D tuning](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- `torch.compile` "graph-breaks on the GLA scan's chunk loop, which was measured on a 4090 with Triton available, so the blocker is the architecture rather than the platform". It also OOMs compiling the [B,H,n,C,C] decay tensors. — [README.md ground rules](https://github.com/YoMosa2009/Kestrel/blob/main/README.md); [docs/08 §1](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Decay folding in the scan (2.5× on the isolated scan) was rejected as numerically unsafe: k exponent ≥0 → max|k~| 1.4e28, inf/NaN at chunk 256. — [docs/08 §3](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Storage: local S: has about 29 GB free and C: about 85 GB. The corpus is on Drive (`datasets/corpus-5b`, 9.07 GB). "Download and tokenize datasets on Colab into Drive." — [HANDOFF.md §4](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md); [docs/11](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

### Inferences
- At 104–115 units per 1B tokens and 200 units a month, one month buys at most about 1.7–1.9B tokens at seq 4096, with nothing left for SFT, evals or reserve. V3 kept about a 25-unit reserve, and the docs list step 5 at 6–20 units. A V4 with "many more training tokens" (for example +10B) would need roughly 1,040–1,150 units, about 5–6 months of the subscription at the current architecture and throughput, unless throughput improves.
- Throughput is capped by mandatory full gradient checkpointing (OOM without it even on 40 GB), eager mode (compile fails) and the Python chunk loop in the GLA scan. A fused or Triton GLA kernel (for example from flash-linear-attention) is an untested lever. The project's "no custom kernels" rule (README ground rule 1) explicitly excludes it, so V4 would need to revisit that rule.
- Longer sequences make the attention blocks' SDPA cost grow quadratically, while GLA grows linearly. At seq 4096 the step-0 bench showed only about a 9% throughput difference vs 2048. The cost at 16k–32k is unmeasured.

### Gaps
- No A100 or G4 measurements exist above seq 4096, and none with image tokens.
- The current Colab unit balance on 2026-12-07 is not recorded. The last figure is "36 units left" (2026-11-04) minus about 7 for step 5.

---

## Q4. Lessons learned, failures, open items and future ideas (vision, long context, tool use, V4)

### Takeaway
The repo's own conclusions are these. At 157M the binding limit is capacity and tokens, not decoding or SFT. "Signal per token" levers have mostly failed here (MTP lost, DPO hurt, logit distillation was dropped as too expensive, SuperBPE missed its gate). Quality data plus continued pretraining and careful SFT data design are what worked. Vision was planned only as a deferred **late-fusion** add-on (frozen SigLIP plus a projector, about 93M extra parameters), not as early fusion. Long context beyond 4k (8k+ with windowed attention, or 32k+) and agentic or tool-use RL are listed as deferred ideas. Tool data is scarce, and synthetic traces are the recommended path.

### Cited Findings

**What worked**
- Replacing codeparrot with StarCoderData and adding math, instruct, cli and repo data: val_mean 2.523 → 1.770 with v0.2. — [docs/10 §8](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md); `experiments/generalization.json`
- PI ×4 with 1,000 steps at a quarter of the LR is enough for 4k, because GLA is NoPE. — [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- Assistant-only loss masking. Dividing by the mask total matters: "dividing by N would silently scale the loss ... making the effective LR depend on batch composition". — [kestrel/model.py:281-292](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/model.py)
- SFT data audit and cleaning (drop refusal and boilerplate rows, strip fake output comments and unused imports, add recovery chains with unscored bad turns). — [scripts/prepare_sft_v3.py docstring](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_sft_v3.py)
- Unseen quality tokens (the second halves of source files) at low LR: -2.3% val_mean and +7.5pp distinct-4grams. — [docs/11 Step 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Roost one-fact-per-row from position 0, answer-only loss, slots captured across every loop: 100% self-fact recall. — [docs/12](https://github.com/YoMosa2009/Kestrel/blob/main/docs/12-roost-v2.md)
- `--schedule-start` (one LR curve across resumes) and WSD re-warm on resume (fixes a bug where resume "skipped warmup and hit a decayed model with the full plateau LR"). — [docs/08 Phase D pre-flight](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md); [docs/11 Step 4 setup](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

**What failed or was rejected, and why**
- The looped core is "a working mechanism, not yet a quality dial". R=3 never beat R=2 at v0.1 or v0.2 (R2 1.8527 vs R3 1.8531 at step 18500). The suspected cause is that R-sampling over-trains R=2. The proposed fix ("flatter/annealed R-distribution or Ouro early-exit gate") was **never implemented** (r_train_probs unchanged). — [docs/09](https://github.com/YoMosa2009/Kestrel/blob/main/docs/09-nano-v01-findings.md); `experiments/nano_d/status.json`; [kestrel/config.py:53](https://github.com/YoMosa2009/Kestrel/blob/main/kestrel/config.py)
- MTP: lost on all 10 domains, -6.1% speed. — [docs/11 Step 3](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- DPO with UltraFeedback: length bias, more hallucination, lost refusals. "A targeted run without UltraFeedback is untested." — [docs/11 Step 2](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Logit distillation (Qwen2.5-Coder-1.5B teacher, top-16 logits over about 0.5B tokens, about 32 GB, estimated about 11 A100-hours; mixed loss α·KL + (1-α)·CE, α about 0.5) was "dropped as too expensive". The estimates were never measured. — [README.md Status](https://github.com/YoMosa2009/Kestrel/blob/main/README.md); [docs/11 §2](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- SuperBPE: 16% reduction against an 18% gate, so it was not adopted. — [NANO_RUNBOOK.md](https://github.com/YoMosa2009/Kestrel/blob/main/NANO_RUNBOOK.md)
- The scan-speed premise was wrong (the scan was 5.2% of time). Decay folding was numerically unsafe. — [docs/08 §3](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- Eval traps found and fixed. The two-hop test originally let the model copy the answer (it scored 75%; fixed to 27.5%). val_mean and distinct-4gram are context-length sensitive ("never score a checkpoint using the in-run probe ... compare at a matched --seq"). Verbatim-copy samples only 20M of 4.86B tokens, so it is a lower bound. — [docs/10 §9](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md)
- Chat counters were initially flawed. The echo counter flagged wrong but complete answers, and the "correct" check was loose. — [docs/11 Step 1](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Arithmetic is still 0%: "no amount of this data teaches 3-digit sums at 157M". — [docs/11 Step 4](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- "Capacity is the hard ceiling. At 157M parameters, world knowledge will stay thin ... The real fix is a bigger model (the shelved ~500M Kestrel-Mini)." — [docs/11 §0](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

**Open items as recorded**
- The 50-fact Roost benchmark is at 40% (gate 60%). The one-fact-per-row version has not been run. Chat-question recall of taught facts is low (29% in V2; V3 self-facts chat Q&A 71.4%). — [HANDOFF.md §7](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md); [docs/11 Step 5](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- "Refusals are still unsolved" (44.3% harmful refused at V3, with XSTest false refusals at 12%). — [HANDOFF.md §6](https://github.com/YoMosa2009/Kestrel/blob/main/HANDOFF.md); [docs/11 Step 5](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)
- Facts: "Complete sentences, wrong content" ("The largest planet ... is Mercury"). — [docs/11 Step 1](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md)

**Vision, long context, tool use and future-version mentions**
- **VLM (deferred):** "A frozen SigLIP encoder plus a trained projector would add image understanding for ~93M extra params (~160 MB total at Q4), and the NoPE GLA blocks handle long image-token sequences well. The honest ceiling is that visual quality is bounded by the language model, so the credible positioning is 'reads a stack trace from a screenshot', not general vision." It was placed "deliberately after distillation". — [docs/11 §3](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md). "VLM is deferred." — [README.md Status](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- **v2 parking lot:** "Titans/TTT neural memory · SEAL-style RL self-edits · byte-level dynamic chunking (H-Net/BLT) · BitNet-ternary · MoE hybrid · multimodal grounding · speculative decoding via the MTP head · 32k+ context extension · a later ~1B tier ... · deeper agentic/tool-use RL post-training." — [docs/07-roadmap.md:88-90](https://github.com/YoMosa2009/Kestrel/blob/main/docs/07-roadmap.md)
- **Long context:** "Long-context proper (8k+) is a post-hero extension — GLA layers make it cheap; the few attention layers get windowed." — [docs/05-training-methodology.md:21](https://github.com/YoMosa2009/Kestrel/blob/main/docs/05-training-methodology.md). The survey lists Gated DeltaNet "as an upgrade ablation" to scalar-gated GLA. — [docs/02-research-survey.md:45](https://github.com/YoMosa2009/Kestrel/blob/main/docs/02-research-survey.md)
- **Tool use:** "tool-use and security data simply do not exist at the requested scale in open datasets ... expect format familiarity for tool-calls ... not real capability ... the realistic path is generating synthetic tool-call traces." — [docs/10 §8](https://github.com/YoMosa2009/Kestrel/blob/main/docs/10-phase-c-plan.md). Focus domains are "coding, tool use, language". — [README.md](https://github.com/YoMosa2009/Kestrel/blob/main/README.md)
- **Positioning thesis:** stay sub-200M and win by over-training ("properly-trained ≠ Chinchilla ... over-trained: ~20–100B+ tokens"). — [docs/08 §0](https://github.com/YoMosa2009/Kestrel/blob/main/docs/08-real-model-roadmap.md)
- **Data ceiling:** the corpus "hits its ~4× repeat limit around 20B, so going far beyond +10B means extending the corpus". data_5b used only part of each source (web 1.2B of about 10B, know 0.7B of about 50B). — [docs/11 §0](https://github.com/YoMosa2009/Kestrel/blob/main/docs/11-v3-plan.md); [scripts/prepare_quality.py](https://github.com/YoMosa2009/Kestrel/blob/main/scripts/prepare_quality.py)

### Inferences
- The user's V4 request (early fusion in one dense shared transformer at the same parameter count) **departs from the only recorded vision plan**, which used a separate frozen SigLIP tower plus a projector at about +93M parameters. Keeping about 157M total with early fusion means the image tokenizer or patch embedding must be very small, or the parameter budget has to be reallocated, for example from the 21.2M PKM or the 31.5M embedding.
- The NoPE GLA blocks give long-context and image-sequence lengths for free, but the 5 RoPE attention blocks with full causal SDPA set the quadratic cost. Docs/05's "windowed attention" note and the current PI-only approach are the starting points. Beyond about 16k, ×4 PI-style scaling is untested here.
- Two things matter for a planner counting on more tokens. Step 4's chat fact accuracy did not move despite -2.3% val_mean, and arithmetic stayed at 0%. Expect loss gains to show up slowly in chat behaviour at this size. Proposals for "smarter per parameter" should be pre-registered as ablations, the way the project already does it.
- Roost depends on the PKM value slots and the loop structure. Any V4 change to PKM size or placement, or to looping, re-opens Roost tuning. V3 had to re-teach self-facts after step 4 for exactly this reason (docs/11: "step 4 changes the memory slots, so they must be re-taught").

### Gaps
- No design work, prototypes or measurements exist in the repo for early fusion, image tokenisation, image data, OCR or screenshot datasets.
- No tool-use capability eval exists (only format-level SFT and the `tool` val loss of 0.798). No function-calling accuracy benchmark was found.
- No long-range retrieval eval (needle or passkey) exists at 4k or beyond.

---
Timestamp: 2026-12-07
