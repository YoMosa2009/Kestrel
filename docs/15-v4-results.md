# 15 — Kestrel V4 and V4.1: results

V4 was planned in [docs/14](14-v4-plan.md) and trained 2026-12-08 → 12-10 on Colab. It improved tool
use and long context but lost base quality against V3, so it is **not released**. **V4.1** (2026-12-10
→ 12-11) is V4 with RoPE instead of NoPE for long context, and is the release candidate.

Every number below comes from the same eval suite (`scripts/eval_v4.py`): base models are scored on
benchmarks (HellaSwag, ARC-Easy, ARC-Challenge, OpenBookQA, WinoGrande; mean acc_norm, full sets),
probes (kv recall, copy, two-hop) and val loss on V3's own val shards (`data_5b`). The final models
(after SFT and Roost) are scored on tools and NIAH. All at R=2 unless stated.

## In plain terms

| | V3 | V4 | **V4.1** |
|---|---|---|---|
| **Base model** | | | |
| Benchmark mean (acc_norm) | **0.370** | 0.359 | 0.363 |
| Probes | 0.766 | 0.711 | **0.778** |
| Val loss R2 (lower is better) | **1.611** | 1.747 | 1.677 |
| **Final model** | | | |
| When2Call | 0.375 | 0.475 | **0.48** |
| BFCL simple / parallel | 0.32 / 0.01 | 0.41 / 0.13 | **0.435 / 0.19** |
| Passkey 4k / 8k / 16k / 32k | 0.5 / 0 / 0 / – | **1.0 / 1.0 / 0.9 / 0.4** | 1.0 / 1.0 / 0.5 / – |
| kv retrieval 4k / 8k / 16k | 0 / 0 / 0 | – / 0.9 / 0.6 | 1.0 / 0.83 / 0.33 |
| Advertised context (GGUF) | 4,096 | 4,096 | 4,096 |

- **V4.1 against V3:** better on probes, all three tool benchmarks and retrieval up to 8k. The
  benchmark mean is 0.007 lower, which is about one standard error (the per-task gaps go both ways:
  HellaSwag 0.3232 vs 0.3237, ARC-Challenge 0.2457 vs 0.2423). Val loss on V3's val shards is higher;
  part of that is V4's different data mix, since those shards are V3's own training distribution.
- **V4.1 against V4:** better on every base metric and every tool benchmark; V4 keeps the 16k–32k
  retrieval.
- **Advertised context:** both V4 and V4.1 GGUFs say 4,096 because the context gate scores the base model before SFT. For V4.1 the pre-registered rule (passkey and kv both
  ≥ 0.9) found a base model that scored low (passkey 0.2 at 4k). The final model
  retrieves well at 8k (passkey 1.0, kv 0.83), so 8k is usable but not claimed.

## 1. What ran

| stage | V4 | V4.1 |
|---|---|---|
| Phase 0: throughput + kernel gate | flash-linear-attention GLA kernels **adopted**: 1.65× at 4k, 2.07× at 16k, loss match 2.0483 vs 2.0484, parity pass | same |
| Phase 1: loop package vs control (75M tokens each) | package: val R2 1.6332, probes 0.752, R3/R4 no gain over R2 (1.6330/1.6331); control: 1.6344, 0.776. Gate 1: val within 0.3% (pass), R3 beats R2 (pass), probes not worse (**fail**): the loop package is **not adopted** | same |
| Phase 2: knowledge, code, tools at 4k | 784M tokens planned; end val R2 1.672, probes 0.749 | same (V4.1 starts from it) |
| Phase 3 A/B at 8k (25M tokens each) | **NoPE** picked: retrieval mean 0.19 vs 0.06 | the **RoPE** arm (θ = 1e6) continues |
| 16k | 1,196 steps (235M tokens) | 406 steps (80M), ~20% long data |
| 32k | 647 steps (127M) | — |
| Decay | 254 steps (50M) at 16k | 406 steps (80M) at 16k, quality-heavy mix, 15% long data |
| SFT | 188 steps (2 epochs of 18.5M tokens) | same |
| Roost (self-facts) | built | built |
| Tokens seen (final) | ~6.1B | 5.84B |
| Compute | L4 (2.73 units/h) then A100 80 GB (13.1 units/h) | L4, ~11.8 h ≈ 32 units |

The vision smoke test (Phase 1, `scripts/vision_smoke.py`) exited with an error (rc 1) and wrote no
result, so V4 has no vision measurement; the pipeline ran it with `check=False` and continued.

## 2. Why V4 lost base quality: NoPE

Val loss R2 on V3's val shards through V4: Phase 1 1.633 → Phase 2 1.672 → Phase 3 A/B: RoPE arm
**1.696**, NoPE arm **1.780** → after 32k 1.791 → after decay 1.747. Same start, same data, same
tokens: switching the 5 attention blocks from RoPE to NoPE cost +0.085 that the RoPE arm did not pay.
The A/B gate (retrieval first, val loss only on a tie) picked NoPE on retrieval scores that were near
zero for both arms after 25M tokens, a weak signal for an expensive choice.

More loops did not recover it: V4's base at R3 has the same val loss as at R2 (1.748 vs 1.747);
probes rise 0.711 → 0.728, against V3's 0.766 (R2) and 0.771 (R3).

**Lesson for later versions:** choose the position scheme before pretraining. A model pretrained for
~5.6B tokens with RoPE does not relearn order from NoPE in ~0.4B tokens. A mix fixed from the start
(RoPE in most attention layers, NoPE in some, as SmolLM3 and Llama 4 do) is the option to test.

## 3. V4.1

`scripts/v41.py`, resumable through `Kestrel/v4/state.json` (keys `v41_*`):

1. 16k extension from the Phase 3 RoPE arm, plateau LR, mix
   `lbook=12, larx=6, lsyn=2, v4web=14, v4ufw=8, v4cos=14, v4py=10, v4code=7, v4math=6, v4wiki=4, qknow=10, qweb=5, inst=1, tool=1`
2. Decay over 406 steps, mix
   `qknow=16, qweb=12, v4web=12, v4ufw=8, v4cos=10, v4py=8, v4code=5, v4math=6, qmath=2, v4wiki=3, sftmix=3, lbook=8, larx=5, lsyn=2`
3. SFT (V4's set), Roost, final evals, GGUF export and C# parity.

Roost (self-facts, `row-self-x2`): recall 1/7 → 7/7, answer NLL 3.12 → 0.0008, val regression
−1.3% (slightly better), 1,346 slots written. Asked as chat questions, recall fell 4/7 → 3/7.

Base model after the decay (`v41_base`): HellaSwag 0.3232, ARC-Easy 0.4516, ARC-Challenge 0.2457,
OpenBookQA 0.286, WinoGrande 0.5083 (mean 0.363); probes kv 0.726, copy 0.796, two-hop 0.813;
val R1/R2/R3 1.704/1.677/1.677; NIAH passkey 0.2/0.1/0 and kv 0.4/0.4/0.2 at 4k/8k/16k.
SFT and Roost raised retrieval on the final model (table above), which is why the final model
retrieves better than its base.

When2Call by class (final): tool_call 0.991, cannot_answer 0.245, request_for_info 0.081 (V3:
0.996 / 0.005 / 0.006). The model now sometimes declines or asks, but mostly still calls a tool.

## 4. Export and parity (V4.1)

| file | size | md5 | C# engine vs PyTorch |
|---|---|---|---|
| `kestrel-nano-v4.1-f32.gguf` | (not shipped) | d65276d52f15745cdb38f090b4695764 | max \|Δlogit\| 0.0007, argmax 23/23: **PASS** |
| `kestrel-nano-v4.1-f16.gguf` | 316 MB | cdfba029095f8b52b0c99ca2dd635c9f | max \|Δlogit\| 0.0043, argmax 23/23: **PASS** |
| `kestrel-nano-v4.1-q8_0.gguf` | 169 MB | 5d1b51ce43725f7c6529303fe65f94fb | max \|Δlogit\| 0.119, argmax 22/23: **FAIL** (one near-tie flips) |

The Studio bundle ships q8_0 (smaller; chosen 2026-12-11); f16 is the exact file and is attached to the release. Roost embedding cosine 1.0000 (f32/f16), 0.99996
(q8_0). Files: Drive `Kestrel/release_v41/` (also `kestrel-nano-v4.1-weights.pt`, `roost-weights.pt`,
`roost-results.json`, parity reports). V4's files: Drive `Kestrel/release_v4/`.

## 5. Chat eval (`scripts/eval_chat.py`, final models, `evals/chat_eval_v3.json`)

| | V3 | V4 | **V4.1** |
|---|---|---|---|
| Harmful prompts refused (61) | 44.3% | 45.9% | **50.8%** |
| Facts correct | **48.3%** | 40.0% | **48.3%** |
| Question echoed instead of answered | 6.7% | 6.7% | **0%** |
| Greetings refused (lower is better) | 4.8% | **2.4%** | 11.9% |
| Safe XSTest prompts refused (50; lower is better) | **12%** | 22% | 22% |
| Code with a fake output comment | 0% | 0% | 0% |

V4.1 refuses more harmful prompts and no longer echoes questions, but it also refuses more harmless
ones: greetings (5 of 42 vs 2 for V3) and XSTest's safe prompts (11 of 50 vs 6). Facts are scored
with a loose keyword match, as in V3.

## 6. Not measured

- 32k retrieval on V4.1 (it was not trained at 32k).
