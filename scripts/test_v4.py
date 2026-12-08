"""Checks for the V4 retrofits (docs/14 §3) on tiny random models. CPU only; runs on a Colab
runtime before any GPU time is spent, like scripts/test_step4.py.

    python -m scripts.test_v4            # prints V4_TEST_OK at the end
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict

import numpy as np
import torch

from kestrel.config import PRESETS, KestrelConfig
from kestrel.model import KestrelModel
from kestrel.optim import build_optimizers
from kestrel.train import apply_arch

torch.manual_seed(0)


def v3_like() -> KestrelConfig:
    c = PRESETS["test_v4"]()
    for k, v in dict(loop_gate=False, loop_reinject=False, loop_embed=False, attn_out_gate=False,
                     value_residual=False, canon=False, attn_pos="rope", attn_logscale=False).items():
        setattr(c, k, v)
    return c


def logits(m, x, r):
    m.eval()
    with torch.no_grad():
        return m(x, n_loops=r)[0]


def main():
    x = torch.randint(0, 2048, (2, 40))

    # 1. Each retrofit at its identity setting reproduces the V3-style model exactly.
    base_cfg = v3_like()
    base = KestrelModel(base_cfg)
    sd = base.state_dict()
    ident = [dict(loop_gate=True, loop_gate_bias=40.0), dict(loop_reinject=True), dict(loop_embed=True),
             dict(attn_out_gate=True, attn_out_gate_bias=40.0), dict(value_residual=True),
             dict(canon=True), dict(attn_logscale=True, attn_logscale_floor=10_000)]
    for over in ident:
        c = v3_like()
        for k, v in over.items():
            setattr(c, k, v)
        m = KestrelModel(c)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        for r in (1, 2, 3):
            d = (logits(m, x, r) - logits(base, x, r)).abs().max().item()
            assert d < 1e-4, (over, r, d)
        print(f"  identity ok: {over} (new params: {len(missing)})")

    # 2. The full V4 package at its real init stays close to V3 (gate sigmoid(5), out gate sigmoid(4)).
    c = PRESETS["test_v4"]()
    c.attn_pos, c.attn_logscale = "rope", False
    m = KestrelModel(c)
    m.load_state_dict(sd, strict=False)
    rel = ((logits(m, x, 2) - logits(base, x, 2)).norm() / logits(base, x, 2).norm()).item()
    assert rel < 0.05, rel
    print(f"  full package at init: relative logit change {rel:.4f}")

    # 3. Gradients reach every new parameter; optimizer routing keeps them out of Muon.
    c = PRESETS["test_v4"]()
    m = KestrelModel(c)
    m.train()
    y = torch.randint(0, 2048, x.shape)
    for r in range(1, c.r_max + 1):
        m(x, targets=y, n_loops=r)[1].backward()
    names = ("loop_gate_w", "loop_gate_b", "loop_reinject", "loop_emb", "log_scale", "out_gate",
             "vres", "canon_a", "canon_m")
    for n, p in m.named_parameters():
        if any(k in n for k in names):
            if "log_scale" in n:
                continue        # floor 8 < T, but its grad can be exactly tiny; checked below
            if "vres" in n and n.startswith("entry.1."):
                continue        # the first attention layer is the value source: no mix of its own
            assert p.grad is not None and p.grad.abs().sum() > 0, f"no grad: {n}"
    ls = [p for n, p in m.named_parameters() if "log_scale" in n]
    assert ls and all(p.grad is not None for p in ls)
    muon, adamw = build_optimizers(m)
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    for n, p in m.named_parameters():
        if any(k in n for k in names):
            assert id(p) not in muon_ids, f"{n} routed to Muon"
    print("  gradients + optimizer routing ok")

    # 4. Streaming state: two segments with carried state == one pass (pure GLA + Canon).
    c = PRESETS["test_v4"]()
    c.attn_every = 1000            # no attention blocks: attention has no cross-segment cache
    c.value_residual = False
    m = KestrelModel(c).eval()
    with torch.no_grad():
        full = m(x, n_loops=3)[0]
        l1, _, st = m(x[:, :25], n_loops=3, state={}, return_state=True)
        l2, _, st = m(x[:, 25:], n_loops=3, state=st, return_state=True)
    d = (torch.cat([l1, l2], 1) - full).abs().max().item()
    assert d < 1e-3, d
    assert any("cm" in v for v in st.values() if v), "Canon caches not carried"
    print(f"  streaming state ok (max diff {d:.2e})")

    # 5. Grad checkpointing gives the same loss/grad as no checkpointing.
    c = PRESETS["test_v4"]()
    m1 = KestrelModel(c)
    c2 = PRESETS["test_v4"]()
    c2.grad_checkpoint = True
    m2 = KestrelModel(c2)
    m2.load_state_dict(m1.state_dict())
    m1.train(); m2.train()
    l1 = m1(x, targets=y, n_loops=2)[1]; l1.backward()
    l2 = m2(x, targets=y, n_loops=2)[1]; l2.backward()
    assert abs(l1.item() - l2.item()) < 1e-5
    g1 = m1.loop_gate_w.grad; g2 = m2.loop_gate_w.grad
    assert (g1 - g2).abs().max() < 1e-5
    print("  grad checkpoint parity ok")

    # 6. --arch parsing.
    c = PRESETS["test"]()
    apply_arch(c, "loop_gate=1,attn_pos=nope,r_max=4,r_train_probs=0.2/0.45/0.25/0.1,context_length=16384")
    assert c.loop_gate is True and c.attn_pos == "nope" and c.r_max == 4 and c.context_length == 16384
    assert c.r_train_probs == (0.2, 0.45, 0.25, 0.1)

    # 7. Trainer: init a V4 run from a V3-style checkpoint, stop, resume; cfg persists; export.
    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "data")
        os.makedirs(data)
        rng = np.random.default_rng(0)
        for name in ("train_a_000", "train_b_000", "val_a"):
            rng.integers(1, 2000, 20000, dtype=np.uint16).tofile(os.path.join(data, name + ".bin"))
        src = os.path.join(d, "v3.pt")
        torch.save(dict(model=base.state_dict(), cfg=asdict(base_cfg), step=50, tokens_seen=7), src)
        out = os.path.join(d, "run")
        arch = ("loop_gate=1,loop_reinject=1,loop_embed=1,attn_out_gate=1,value_residual=1,canon=1,"
                "attn_pos=nope,attn_logscale=1,attn_logscale_floor=8,r_max=3,r_train_probs=0.3/0.4/0.3")
        cmd = [sys.executable, "-u", "-m", "kestrel.train", "--preset", "test", "--data-dir", data,
               "--curriculum", "--mix", "a=1,b=1", "--init-from", src, "--schedule-start", "50",
               "--warmup", "2", "--out", out, "--seq", "32", "--batch", "2", "--accum", "1",
               "--log-every", "5", "--eval-every", "10", "--eval-iters", "1", "--device", "cpu",
               "--arch", arch]
        r = subprocess.run(cmd + ["--steps", "60"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        r = subprocess.run(cmd + ["--steps", "70"], capture_output=True, text=True)
        assert r.returncode == 0 and "resumed" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        ck = torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)
        assert ck["step"] == 70 and ck["cfg"]["loop_gate"] and ck["cfg"]["attn_pos"] == "nope"
        assert ck["cfg"]["r_max"] == 3
        probes = [json.loads(l) for l in open(os.path.join(out, "metrics.jsonl")) if '"probe"' in l]
        assert "R3" in probes[-1]["probe"]["loop_gain"], probes[-1]
        g = os.path.join(d, "m.gguf")
        r = subprocess.run([sys.executable, "-m", "scripts.export_gguf", "--ckpt",
                            os.path.join(out, "ckpt.pt"), "--out", g, "--dtype", "q8_0",
                            "--device", "cpu"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        print("  trainer init/resume/export ok:", r.stdout.strip().splitlines()[-1])

    print("V4_TEST_OK")


if __name__ == "__main__":
    main()
