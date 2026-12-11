<p align="center">
  <img src=".github/assets/banner.svg" alt="Project Kestrel: a small, dense, adaptively-learning LLM built from scratch" width="100%">
</p>

<p align="center">
  <a href="https://github.com/YoMosa2009/Kestrel/releases/tag/v4.1.0"><img alt="Release V4.1" src="https://img.shields.io/badge/release-V4.1.0-E58A4B?style=flat-square"></a>
  <img alt="Kestrel-Nano 157M" src="https://img.shields.io/badge/Kestrel--Nano-157M%20params-6F8FD8?style=flat-square">
  <img alt="Context 4k" src="https://img.shields.io/badge/context-4k-6F8FD8?style=flat-square">
  <img alt="Windows 10/11 x64" src="https://img.shields.io/badge/runs%20on-Windows%2010%2F11%20x64-0F1528?style=flat-square">
  <img alt="PyTorch training on Colab" src="https://img.shields.io/badge/training-PyTorch%20on%20Colab-0F1528?style=flat-square">
  <img alt=".NET 8 engine" src="https://img.shields.io/badge/engine-.NET%208%20%2F%20C%23-0F1528?style=flat-square">
  <a href="docs/15-v4-results.md"><img alt="V4.1 results" src="https://img.shields.io/badge/V4.1-results-5A6C9A?style=flat-square"></a>
</p>

# Project Kestrel

**A small, dense, adaptively-learning LLM, built from scratch. Kestrel-Nano (157M) is released (latest: V4.1) and runs natively on any Windows PC in Kestrel Studio. No Python, no GPU, no cloud.**

## ⬇ Download

| release | what's in it | get it |
|---|---|---|
| **Kestrel V4.1** (latest, 2026-12-11) | Kestrel Studio V4.1 + **Kestrel-Nano V4.1**: ~1.1B more training tokens (knowledge, code, math, tool use), tool calls (BFCL 0.32 → 0.435), passkey retrieval at 8k 0% → 100%, harmful-request refusals 44% → 51% | [Releases → v4.1.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v4.1.0): `Kestrel-V4.1-Windows-x64.zip` (bundles `kestrel-nano-v4.1-q8_0.gguf`; exact file: `-f16.gguf`) |
| Kestrel V3 (2026-11-04) | Kestrel Studio V3 + **Kestrel-Nano V3**: ~1.5B more pretraining tokens of quality data, a new SFT mix (answers greetings, no fake code output), harmful-request refusals 21% → 44% | [Releases → v3.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v3.0.0): `Kestrel-V3-Windows-x64.zip` (model files alone: `kestrel-nano-v3-f16.gguf`, `-q8_0.gguf`) |
| Kestrel V2 (2026-10-07) | V1 + **Roost consolidation fixed**: the model can learn new facts after training | [Releases → v2.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v2.0.0): `Kestrel-V2-Windows-x64.zip` |
| Kestrel V1 (2026-10-06) | Kestrel Studio app + Kestrel-Nano V1 (4k context, instruction-tuned), plus PyTorch weights and the Roost benchmark data | [Releases → v1.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v1.0.0): `Kestrel-V1-Windows-x64.zip` |

Unzip and run `KestrelStudio.exe`. The bundled model loads automatically. It runs on any 64-bit Windows 10/11 PC.

**Naming:** **V1**, **V2**, **V3** and **V4.1** are the public releases. `v0.1`/`v0.2` name the internal pretraining checkpoints. **V4.1** is the latest release. **V4** was trained but not released: it lost base quality against V3 ([docs/15](docs/15-v4-results.md)).

### Kestrel-Nano V4.1 at a glance
- **Architecture:** 157.2M parameters, the same shape since V1: a gated-linear-attention hybrid (15 linear-attention blocks, 5 RoPE attention blocks), a looped core (R=1–3, "thinking depth", default 2) and 2 product-key-memory sites with 16,384 slots each.
- **Training:** 5.84B tokens seen (V3: 4.76B), all on Google Colab (L4 and A100):
  - **~0.8B tokens of knowledge, code, math and tool-use data** (FineWeb-Edu, Ultra-FineWeb, Stack-Edu, Python, FineMath, Wikipedia, ToolACE, Hermes and Glaive function calling, When2Call), one `<tool_call>` format.
  - **A 16k long-context stage** (books, arXiv, synthetic retrieval) with RoPE θ = 1e6, then a decay on a quality-heavy mix.
  - **SFT** on a new mix with tool calls, then **Roost** re-taught its 7 self-facts (7/7 recalled).
- **What got better than V3:** tool use (BFCL simple 0.32 → **0.435**, parallel 0.01 → **0.19**, When2Call 0.375 → **0.48**), retrieval at 8k tokens (passkey 0% → **100%**), harmful requests refused (44.3% → **50.8%**), questions echoed back (6.7% → **0%**), probes 0.766 → **0.778**.
- **What stayed level:** facts correct (48.3%), benchmark mean (0.370 → 0.363, within noise).
- **What got worse:** it refuses more harmless prompts: greetings 4.8% → 11.9%, XSTest safe prompts 12% → 22%.
- **Native engine:** `app/Kestrel.Engine` (C#) matches PyTorch on V4.1: f32 max |Δlogit| 0.0007 and f16 0.0043 with the same top token 23/23; q8_0 0.119 and 22/23 (one near-tie). Studio bundles q8_0 (169 MB); the exact f16 file (316 MB) is on the release page. The tokenizer matches Hugging Face on 319/319 test strings. See [app/README.md](app/README.md).
- **Limits:** it's a 157M model. It hallucinates confidently (facts are scored with a loose keyword match), 3-digit arithmetic is 0%, and the file advertises a 4,096-token context (retrieval is good to 8k but key-value retrieval at 8k is 83%, under the 90% bar).

<p align="center"><img src=".github/assets/evals-v41.svg" alt="Bar charts. Chat, V1 / V3 / V4.1: harmful requests refused 21.3 / 44.3 / 50.8%; facts correct 25.0 / 48.3 / 48.3%; greetings refused 28.6 / 4.8 / 11.9%; safe prompts refused 12 / 12 / 22%. Tool use and long context, V3 / V4.1: When2Call 37.5 / 48%; BFCL simple 32 / 43.5%; BFCL parallel 1 / 19%; passkey at 8k 0 / 100%." width="100%"></p>

### Every release at a glance

| | V1 | V2 | V3 | **V4.1** |
|---|---|---|---|---|
| Released | 2026-10-06 | 2026-10-07 | 2026-11-04 | **2026-12-11** |
| Training tokens seen | 3.23B | 3.23B | 4.76B | **5.84B** |
| What it added | first release: 4k context, SFT, Kestrel Studio | Roost: learns new facts after training | +1.5B quality tokens, new SFT mix | knowledge, code and tool data, 16k stage, tool calls |
| Harmful requests refused | 21.3% | = V1 | 44.3% | **50.8%** |
| Facts correct | 25.0% | = V1 | 48.3% | 48.3% |
| Greetings refused (lower is better) | 28.6% | = V1 | **4.8%** | 11.9% |
| Safe prompts refused, XSTest (lower is better) | 12.0% | = V1 | 12.0% | 22.0% |
| Function calls, BFCL simple / parallel | – | – | 0.32 / 0.01 | **0.435 / 0.19** |
| Passkey found at 8k tokens | – | – | 0% | **100%** |
| Self-facts recalled (Roost) | 0% | 100% | 100% | 100% |

V2 changed only the memory slots that store its self-facts, so its chat numbers are V1's. "–" means not measured on that release. Chat numbers come from the same prompts for every release (`scripts/eval_chat.py`); tool use and retrieval from `scripts/eval_v4.py`. Every number: [docs/15](docs/15-v4-results.md) (V4/V4.1), [docs/11](docs/11-v3-plan.md) (V3), [docs/12](docs/12-roost-v2.md) (V2).

<details>
<summary>Why there is no V4 release</summary>

V4 (trained 2026-12-08 → 12-10) switched the attention blocks from RoPE to NoPE for long context. It reached 0.9 passkey retrieval at 16k and 0.4 at 32k, but lost general quality against V3 (benchmark mean 0.359 vs 0.370, probes 0.711 vs 0.766). A same-start A/B showed NoPE alone cost +0.085 val loss that RoPE did not. V4.1 continued the RoPE arm instead. Details: [docs/15 §2](docs/15-v4-results.md#2-why-v4-lost-base-quality-nope).
</details>

<details>
<summary>Kestrel-Nano V3 (previous release)</summary>

- **Architecture:** 157.2M parameters, unchanged since V1. It is a gated-linear-attention hybrid with 15 linear-attention blocks and 5 attention blocks. It has a looped core (R=1–3, "thinking depth", default 2) and 2 product-key-memory sites with 16,384 slots each.
- **Training:**
  - **Pretraining:** 4.76B tokens seen. V1's base had 3.0B on an RTX 3060, then a 1k → 4k context extension on a Colab A100. V3 added ~1.5B tokens of continued pretraining on quality data (Cosmopedia v2, FineWeb-Edu, Python-Edu, FineMath).
  - **Fine-tuning (SFT):** a new SFT mix with a 6% refusal slice.
  - **Roost:** re-taught its self-facts.
  - **Compute:** all V3 training ran on Colab (A100, or a G4 when none was free).
- **Evals:**
  - **Validation loss:** val_mean 1.6345 → **1.5976** (−2.3%) against the matched control, and distinct 4-grams 85.1% → 92.6%.
  - **Chat (V1 → V3):** greeting refusals 28.6% → **4.8%**, facts correct 25.0% → **48.3%**, harmful prompts refused 21.3% → **44.3%**, and code with a fake output comment 8.3% → **0%**.
  - **Roost:** self-facts recall **100%**; asked as chat questions, 71.4%.
- **Native engine:** `app/Kestrel.Engine` is a C# port, checked against PyTorch on V3:
  - f32 max |Δlogit| ≤ 0.0001 and f16 ≤ 0.017.
  - It picks the same top token as PyTorch 100% of the time at R=1–3.
  - The tokenizer matches Hugging Face on 319/319 test strings. See [app/README.md](app/README.md).
- **Limits:** it's a 157M model.
  - It hallucinates confidently; facts are scored with a loose keyword match.
  - 3-digit arithmetic is 0%.
  - Refusing harmful requests is still unsolved (44%).
  - Two things tried for V3 did not help, and neither ships: DPO made answers worse, and a multi-token-prediction head lost to the control.

<p align="center"><img src=".github/assets/evals-v3.svg" alt="Bar charts, V1 vs V3 in chat: greeting refusals 28.6% to 4.8%, facts correct 25.0% to 48.3%, harmful prompts refused 21.3% to 44.3%, fake output comments 8.3% to 0%" width="100%"></p>
</details>

<details>
<summary>Kestrel-Nano V1 evals (vs the v0.2 checkpoint)</summary>

V1 = 3.0B pretraining tokens + 4k context extension + SFT (165 steps). Loss at positions 3k–4k 1.868 → 1.580; val loss at 1k 1.770 → 1.771 (no regression); two-hop composition 15% → 45%; verbatim 20-gram copying from the training data 3.75% → 0% (a memorization measure: lower is better).

<p align="center"><img src=".github/assets/evals.svg" alt="Bar charts: V1 vs v0.2 on loss at 3k-4k, val loss at 1k, two-hop composition and verbatim copying" width="100%"></p>
</details>

**Next:** vision (text and image in one shared model) is planned for V4.x. Plan and research: [docs/14](docs/14-v4-plan.md), [docs/13](docs/13-v4-research.md), [the V4 design paper](docs/papers/kestrel-v4-paper.md).

> Background reading: **[MASTER-PLAN.md](MASTER-PLAN.md)** has the original plan (names Kestrel / Fledge / Roost, architecture, training methodology, risks). [docs/09](docs/09-nano-v01-findings.md) is the honest v0.1 evaluation, [docs/11](docs/11-v3-plan.md) is V3 with every result, and [docs/12](docs/12-roost-v2.md) covers the Roost V2 fix.

**Focus domains:** coding, tool use, language. These are deliberately skill- and reasoning-heavy, where a small looped, memory-augmented model can punch above its weight.

A kestrel is a small falcon that hunts by hovering: reading the wind and adjusting continuously. That is the design thesis. A small model that stays light but *adapts in place*, instead of a frozen giant.

## Why this project exists

- **Independence from the cloud.** People in low-connectivity regions (and anyone who values privacy/ownership) deserve capable local models. Deployment: **Nano (~157M; 169 MB as q8_0, 316 MB as f16)** runs on a CPU-only Windows PC. Mini (~500M) is shelved. Nano's base was pretrained on a local RTX 3060; everything since (context extension, SFT, V3, V4.1) trains on Google Colab.
- **Small ≠ shallow.** Recent evidence (Ouro looped models, MobileLLM, SmolLM2/3, Qwen3-Next hybrids) shows small models close the gap through *architecture shape, data quality, and adaptive compute* — not just scale.
- **The "common sense & frozen weights" critique.** Melanie Mitchell's *AI: A Guide for Thinking Humans* argues today's models lack grounded common sense and — unlike humans — stop learning the moment training ends. Kestrel's memory subsystem (recurrent session state → sparse memory layers → nightly consolidation) is a direct engineering response.

## The five pillars (design) and what shipped

<p align="center"><img src=".github/assets/architecture.svg" alt="Kestrel-Nano architecture: 5 entry, 10 looped core and 5 exit blocks; every 4th block is attention; PKM sites on blocks 7 and 14" width="100%"></p>

| # | Pillar | What it buys us | Key evidence | Status |
|---|--------|-----------------|--------------|--------|
| 1 | **Hybrid sequence mixer**: 3 gated linear-attention blocks to 1 full-attention block | O(1) inference state per token, long context on small hardware, persistent "mind-state" | Qwen3-Next, Kimi Linear, Samba | **shipped** (15 GLA + 5 GQA) |
| 2 | **Looped core**: the middle block group re-runs R times | Deeper effective reasoning without more parameters; adaptive compute | Ouro (1.4B ≈ 4B dense), Huginn, GLM-5.4 | **shipped** (R=1–3, default 2). Not yet a quality dial (R=3 never beat R=2). V4 tested gated loop updates with R up to 4: no gain, so they stay off (Gate 1, [docs/15](docs/15-v4-results.md)) |
| 3 | **Product-key memory layers**: large sparse key-value banks | Knowledge capacity without FLOPs; the *plastic tissue* for continual learning | Meta Memory Layers at Scale; Sparse Memory Finetuning (11% forgetting vs 89% full-FT) | **shipped** (2 × 16,384 slots; the only weights Roost writes) |
| 4 | **Token efficiency**: superword BPE tokenizer + multi-token-prediction aux head | ~20–30% more text per FLOP and per context window; speculative decoding later | SuperBPE (COLM 2025) | **not adopted**: SuperBPE reached ~16% reduction against an 18% gate; the MTP head lost to the control in V3 (val 1.668 vs 1.635) |
| 5 | **Layered memory & consolidation**: context → recurrent state → memory slots → nightly sparse consolidation | A model that *learns from use* without catastrophic forgetting | Titans, SEAL, Meta sparse-memory-FT | **shipped** as Roost (fixed in V2) |

<p align="center"><img src=".github/assets/memory-hierarchy.svg" alt="Memory hierarchy: working, session, episodic, semantic and core-competence tiers, with Roost consolidating episodic facts into memory slots" width="100%"></p>

## Repository map

```
docs/
  01-goals-and-constraints.md   Mission, hard constraints, success criteria, honesty section
  02-research-survey.md         Annotated survey (the "study" backbone, with links)
  03-hardware-reality.md        Original GTX 1080 analysis (SUPERSEDED — lab GPU is now an RTX 3060; see docs/08 §3b)
  04-architecture-spec.md       Kestrel v0.1 spec: blocks, presets (Nano/Mini), parameter budgets
  05-training-methodology.md    Scale ladder, optimizer, data curriculum, continual-learning protocol
  06-evaluation-plan.md         Probes, benchmarks, baselines, "teach-me-today" tests
  07-roadmap.md                 Phases P0–P7, compute ledger, risk register (cloud parts SUPERSEDED)
  08-real-model-roadmap.md      The forward plan: local-only decision, Phase D tuning, what was rejected
  09-nano-v01-findings.md       Honest v0.1 evaluation
  10-phase-c-plan.md            The 4.86B corpus + the dual-context v0.1 baseline
  11-v3-plan.md                 V3 plan: multi-token prediction, then distillation from a local teacher
  12-roost-v2.md                Roost V2: what was wrong with consolidation, the fixes, the measurements
  13-v4-research.md             V4 research survey: looping (GLM-5.4), long context, early-fusion vision, data, components
  14-v4-plan.md                 V4 plan: text-only ~157.3M, gated phases (as planned; results in docs/15)
  15-v4-results.md              V4 and V4.1 results: why NoPE cost base quality, V4.1 with RoPE
  papers/kestrel-v4-paper.md    V4 design paper (the proposal, written before training)
reports/                        V4 research roadmap (the synthesized report)
research_notes/                 the cited source notes behind it (looping, vision, long context, data, ...)
kestrel/                        the model and trainer, trained and running
  config.py                     Model configs + presets (test/s/m/nano/mini)
  model.py                      Implementation: GLA hybrid, looped core, PKM, masked chunked CE
  data.py                       Sharded/curriculum/prefetch loaders + SFTLoader (token+mask)
  train.py                      Trainer: Muon+WSD, resumable, pause/stop controls, live status
  optim.py  generate.py  smoke_test.py  test_sft.py
  roost/                        lifelong learning: store.py, session.py, consolidate.py, test_roost.py
scripts/
  prepare_data_v2.py            the 4.86B corpus builder
  prepare_sft.py                the SFT set builder (emits a loss mask)
  prepare_sft_v3.py             V3 SFT mix (greetings, small talk, full answers, refusal slice)
  prepare_quality.py            V3 continued-pretraining corpus (Cosmopedia v2, FineWeb-Edu, Python-Edu, FineMath)
  prepare_dpo.py  train_dpo.py  V3 step 2 DPO (tried, not adopted)
  eval_chat.py                  chat counters: greeting refusals, facts, echoes, XSTest, harmful refused
  bench_step.py                 FULL-step benchmark (bench_throughput.py excludes the optimizer)
  profile_step.py               op breakdown + MFU on the current card and precision
  stopping_point.py             fits the loss curve to find where more training stops paying
  eval_generalization.py        the scoreboard — always compare at a matched --seq
  roost.py                      teach / ask / sleep / teach-me-today / absorb
  roost_v2.py                   Roost V2 benchmark sweep + builds Kestrel-Nano V2 (assemble_v2.py, roost_v2_release.py)
  export_gguf.py                checkpoint -> .gguf (arch "kestrel"; f32/f16/q8_0) + parity fixture
  eval_context.py               loss by position out to 4k
  v4_pipeline.py  v4_finish.py  V4 end to end on Colab (resumable, gated); bench_v4.py, eval_v4.py, prepare_v4.py, prepare_sft_v4.py
  v41.py                        V4.1: RoPE 16k extension, decay, SFT, Roost, export
notebooks/
  kestrel_colab.ipynb           Colab A100: 4k context extension -> SFT -> Roost -> release export
  kestrel_v2_roost.ipynb        Colab: Roost V2 sweep + V2 build, from the public release (no Drive)
  kestrel_v3_step0..5_*.ipynb   Colab: V3 steps (bench, SFT, DPO, MTP ablation, continued pretraining, release)
app/                            Kestrel Studio (WPF) + Kestrel.Engine (native C# inference) + kestrel CLI
tools/KestrelMonitor/           WPF live monitor: charts, probes, Pause/Resume/Stop
monitor.cmd                     launches it
requirements.txt
```

## Status

<p align="center"><img src=".github/assets/timeline.svg" alt="Timeline from the research sweep in July 2026 through Kestrel V1, V2 and V3 (October to November 2026) and V4.1 (December 2026)" width="100%"></p>


- [x] Research sweep (2026-07-19)
- [x] Design docs 01–07 + [MASTER-PLAN.md](MASTER-PLAN.md)
- [x] **Implementation** — model, trainer (Muon + WSD, resumable), memmap data pipeline, tokenizer, inference (`kestrel/`, `scripts/`); all CPU smoke tests pass
- [x] **Kestrel-Nano v0.1 trained** (2026-07-23) — 157M params, **1.311B tokens**, bf16 on a rented RTX 3090, final val_loss **2.310**, ~$21
- [x] **Honest evaluation** — [docs/09](docs/09-nano-v01-findings.md). Product-key memory validated (gate → ~1.0); the looped core changes computation but is not yet a quality dial; **the model learned form, not content** (undertrained)
- [x] **Phase B — scan optimization** — [docs/08 §3](docs/08-real-model-roadmap.md). `chunk_size` 64→256 (~1.12× end-to-end); decay-folding **rejected as numerically unsafe**; profiling shows the model is matmul-bound at ~30% MFU, so the scan was never the bottleneck
- [x] **Phase C complete** ([docs/10](docs/10-phase-c-plan.md)) — **4.86B-token dataset** (`data_5b/`, 30 per-domain shards): StarCoderData x10 languages, **shell/PowerShell/cmd**, git-commits + GitHub issues, FineMath, SmolTalk, tool-calling, secure-coding. Plus **curriculum staging + anneal** in the trainer and a **generalization eval suite** with v0.1 baselined as the control
- [x] **Hardware change** (2026-08-27) — lab GPU is now an **RTX 3060 12 GB (Ampere)**. bf16 gives **1.95x** the GTX 1080 (fp32 alone is only 1.17x). Local Phase D: **3B tokens in ~8.5 days**. See [docs/08 §3b](docs/08-real-model-roadmap.md)
- [x] **LOCAL ONLY** (2026-09-14) — no cloud compute for any phase until that changes. Supersedes every cloud budget in docs/01/03/07 and docs/08 §4; **Kestrel-Mini is shelved** (~87 days locally). See [docs/08 §0b](docs/08-real-model-roadmap.md). *Later reversed:* from the 4k context extension (2026-10) all training runs on Colab, and since 2026-10-28 no model compute runs on the local PC
- [x] **Phase D, done (v0.2)**: **3.00B cumulative tokens** on the RTX 3060 (step 18590). val_mean @1024 **1.770 vs the 2.523 v0.1 control**
- [x] **Roost built** (`kestrel/roost/`) — episodic store with template paraphrases, GLA session-state serialize/restore, and the eval-gated nightly consolidation job. Slot containment is enforced **structurally**, not by optimizer settings: AdamW's weight decay updates every row regardless of gradient, so gradient masking alone silently writes to all 32k slots
- [x] **SFT set + loss masking** — 23,289 examples / 16.2M tokens (`data_sft/`), built for a 4k context, using the exact template pretraining already saw. Loss is scored on Assistant tokens only; **43% of SFT tokens are prompt**, so without masking half the compute teaches the model to ask questions
- [x] **Context extension to 4k** (Colab A100, 2026-10-05): position interpolation ×4 + 1,000 steps (0.2B tokens). Only the 5 attention blocks carry RoPE; the 15 GLA blocks are NoPE and length-agnostic. Loss at 3k–4k **1.868 → 1.580**, no regression at 1k (1.770 → 1.771)
- [x] **SFT + release: Kestrel V1** (2026-10-06): 165 steps at seq 4096 on the masked SFT set (val 0.97). Exported to `.gguf` and shipped with **Kestrel Studio**, a native WPF app with a C# engine checked against PyTorch ([v1.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v1.0.0))
- [x] **Kestrel V2: Roost consolidation**: V1's consolidation learned nothing, and its test couldn't have shown it if it had. Fixed and measured in [docs/12](docs/12-roost-v2.md): V1 recalled **0%** of taught facts. V2's consolidation recalls **100%** of the 7 self-facts it was taught (answer NLL 3.26 → 0.001) at **+0.04%** regression, with every non-memory weight bit-identical. The 50-fact nonsense benchmark reaches 40% (gate 60%), so that one is **not passed yet** ([v2.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v2.0.0))
- [x] **V3** ([docs/11 "Agreed V3 plan"](docs/11-v3-plan.md)): fix what V2 gets wrong in chat (refuses greetings, echoes questions, fake code output). Steps: new SFT mix (done, greetings and stock lines fixed), **DPO** (tried, made answers worse, not adopted), an **MTP head** ablation (lost to the control, stays off), **continued pretraining on ~1.5B quality tokens** (Cosmopedia v2, FineWeb-Edu, Python-Edu, FineMath; done, val loss 1.635 → 1.598), then re-SFT, Roost and release. All training runs on Colab (A100, or a G4 when none is free), steps 0–5 are done: V3 is built (harmful requests refused 18% → 44%, greeting refusals 7% → 5%, f16 engine parity passes) and is released as [v3.0.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v3.0.0). Logit distillation from a local teacher was dropped as too expensive. VLM is deferred
- [x] **V4 research** (2026-12-07): survey of looped transformers (incl. Z.ai's GLM-5.4), long context, early-fusion vision, data and 2026 open-weight releases ([docs/13](docs/13-v4-research.md), [paper](docs/papers/kestrel-v4-paper.md))
- [x] **V4** ([docs/14](docs/14-v4-plan.md), [docs/15](docs/15-v4-results.md), 2026-12-08 → 12-10): trained on Colab (L4, then A100). Tool use and long context up (passkey 1.0 at 8k, 0.9 at 16k), but the NoPE switch cost base quality (benchmark mean 0.370 → 0.359), so **V4 is not released**
- [x] **V4.1** (2026-12-11): V4 with RoPE instead of NoPE: benchmark mean 0.363 (V3 0.370, level within noise), probes 0.778, When2Call 0.48, BFCL 0.435, passkey 1.0 at 8k; f16 parity passes. ~32 L4 units
- [x] **V4.1 released** as [v4.1.0](https://github.com/YoMosa2009/Kestrel/releases/tag/v4.1.0) (2026-12-11): Kestrel Studio V4.1 bundled with the q8_0 model; f16 attached

<p align="center"><img src=".github/assets/roost-recall.svg" alt="Roost recall per consolidation run against the 60% gate; the V2 one-fact-per-row build reaches 100% and passes" width="100%"></p>

### Trained artifacts
Model files are attached to the [GitHub releases](https://github.com/YoMosa2009/Kestrel/releases),
not committed:
- **Every release (V1–V4.1):** `.gguf` files (f16 / q8_0) for Kestrel Studio, plus the Windows bundle.
- **V1 only:**
  - `kestrel-nano-v1-weights.pt`, the PyTorch cfg + state dict, for `python -m kestrel.generate --ckpt ... --interactive`.
  - `roost-data.zip`, the Roost benchmark's replay and validation shards.
- **V2 only:** `results.json`, the Roost V2 measurements.

The training corpora (~10 GB for the 5B corpus) and checkpoints stay on Google Drive and the
local disk. The 5B corpus is reproducible with `scripts/prepare_data_v2.py`.

## Ground rules baked into every decision

1. **Portable by construction:** pure PyTorch, matmul-heavy, no custom kernels of our own. Since V4, training uses the open-source flash-linear-attention GLA kernels, adopted after a trial showed 1.65× (4k) to 2.07× (16k) the throughput with matching loss and logits ([docs/15](docs/15-v4-results.md)); the C# engine doesn't need them. Originally written FP32/Pascal-safe for a GTX 1080; now runs bf16 on the RTX 3060 with the same code. `torch.compile` is *not* used — it graph-breaks on the GLA scan's chunk loop, which was measured on a 4090 with Triton available, so the blocker is the architecture rather than the platform.
2. **Evidence or ablation:** every deviation from a vanilla transformer must beat the matched-compute baseline or it gets cut.
3. **Honest scale & budget:** the v0.1/v0.2 base was trained on one RTX 3060 for the cost of electricity. Since V1, training runs on Google Colab (Google AI Pro: 200 compute units a month; an A100 costs ~104–115 units and a G4 ~119–127 units per 1B tokens), and no model compute runs on the local PC. In December 2026 an L4 cost 2.73 units/hour and an A100 13.1; per token at 16k they cost about the same (~140–150 units per 1B tokens). V4.1's own stages took ~32 units on an L4. WSD means every rung resumes the last one, so no work is ever thrown away.
