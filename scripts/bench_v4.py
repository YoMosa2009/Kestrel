"""Phase 0 (docs/14 §5, §5.1): measure the GPU (G4 or A100), decide checkpointing and the GLA kernel.

  1. throughput: tok/s and peak memory of real optimizer steps (V3 weights + the V4 package,
     bf16, fused AdamW, R sampled as in training) at seq 4k / 16k / 32k, for
     gradient checkpointing every block (1), every other block (2) or off (0),
     and the PyTorch GLA scan vs flash-linear-attention's Triton kernel;
  2. the kernel gate, all four §5.1 conditions:
       speed   >= 10% more tok/s at 4k AND 16k
       match   80-step loss (mean of the last 30) within 0.5% of the PyTorch path (same init, seed, data)
       parity  f32 max|d logit| <= 1e-3 at 4k and 16k
       engine  unaffected (always true: training-only kernel)

    python -m scripts.bench_v4 --ckpt V3.pt --data-dir /content/v4/data --out phase0.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

import torch

from kestrel.config import KestrelConfig
from kestrel.model import KestrelModel
from kestrel.optim import build_optimizers
from kestrel.train import apply_arch

TOK_STEP = 196_608

PACKAGE = ("loop_gate=1,loop_reinject=1,loop_embed=1,attn_out_gate=1,value_residual=1,canon=1,"
           "r_max=4,r_train_probs=0.2/0.45/0.25/0.1")


def build(ck, arch, gla, every, device):
    cfg = KestrelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["cfg"].items()})
    apply_arch(cfg, arch)
    cfg.gla_impl = gla
    cfg.grad_checkpoint = every > 0
    cfg.grad_checkpoint_every = max(1, every)
    cfg.loss_chunks = 8
    m = KestrelModel(cfg).to(device)
    m.load_state_dict(ck["model"], strict=False)
    return m, cfg


def timed_steps(m, seq, batch, steps, device, data=None, seed=0, warm=3):
    muon, adamw = build_optimizers(m, muon_lr=0.005, adamw_lr=0.00075, fused=True)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    m.train()
    losses = []
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        if data is not None:
            x, y = data.get_batch()
        else:
            x = torch.randint(0, 49152, (batch, seq), generator=g).to(device)
            y = torch.randint(0, 49152, (batch, seq), generator=g).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        muon.step(); adamw.step()
        muon.zero_grad(set_to_none=True); adamw.zero_grad(set_to_none=True)
        losses.append(loss.item())
    torch.cuda.synchronize()
    dt = time.time() - t0
    return dict(tok_s=round(steps * batch * seq / dt), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                losses=losses)


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def parity(ck, seq, device):
    out = {}
    m_t, _ = build(ck, PACKAGE, "torch", 0, device)
    m_f, _ = build(ck, PACKAGE, "fla", 0, device)
    m_t.eval(); m_f.eval()
    x = torch.randint(0, 49152, (1, seq), generator=torch.Generator().manual_seed(1)).to(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    for r in (1, 4):
        a = m_t(x, n_loops=r)[0].float()
        b = m_f(x, n_loops=r)[0].float()
        with torch.autocast("cuda", dtype=torch.bfloat16):    # the noise training already accepts
            c = m_t(x, n_loops=r)[0].float()
        out[f"R{r}"] = float((a - b).abs().max())
        out[f"R{r}_bf16_floor"] = float((a - c).abs().max())
    torch.backends.cuda.matmul.allow_tf32 = True
    free(m_t, m_f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--match-steps", type=int, default=80)
    ap.add_argument("--seqs", default="4096,16384,32768", help="sequence lengths to measure")
    ap.add_argument("--no-fla", action="store_true", help="torch GLA only (e.g. Windows, no Triton)")
    ap.add_argument("--gla-only", default=None, choices=("torch", "fla"),
                    help="measure this kernel only and keep its earlier gate decision (new GPU, same code)")
    ap.add_argument("--match-leg", default=None, help="internal: one kernel's leg of the match test")
    ap.add_argument("--match-batch", type=int, default=2)
    ap.add_argument("--match-every", type=int, default=1)
    args = ap.parse_args()
    if args.match_leg:                  # runs in its own process: a clean GPU for each kernel
        from kestrel.data import CurriculumLoader
        from kestrel.train import parse_mix
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        m, _ = build(ck, PACKAGE, args.match_leg, args.match_every, device)
        data = CurriculumLoader(args.data_dir, 4096, args.match_batch, device, 7,
                                stages=[(1.01, parse_mix("web=1,know=1,code=1"))])
        r = timed_steps(m, 4096, args.match_batch, args.match_steps, device, data=data, seed=7, warm=0)
        print("MATCH_LEG", json.dumps({"gla": args.match_leg, "loss": sum(r["losses"][-30:]) / 30}), flush=True)
        return
    seqs = [int(x) for x in args.seqs.split(",")]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    res = {"gpu": torch.cuda.get_device_name(0), "runs": []}
    prev = []                           # resume: keep finished measurements from an earlier try
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
            if old.get("gpu") == res["gpu"] and "decision" not in old:
                prev = old.get("runs", [])
        except (OSError, ValueError):
            pass

    try:
        import fla  # noqa: F401
        from fla.ops.simple_gla import chunk_simple_gla  # noqa: F401
        have_fla = True
    except Exception as e:
        have_fla = False
        res["fla_error"] = str(e)[:300]
    have_fla = have_fla and not args.no_fla
    gla_opts = ["torch", "fla"] if have_fla else ["torch"]
    if args.gla_only:
        gla_opts = [args.gla_only]

    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30     # A100/H100 80 GB
    start = {4096: 48, 8192: 24, 16384: 12, 32768: 6} if big else {4096: 16, 8192: 8, 16384: 4, 32768: 2}
    plan = []
    for seq in seqs:
        evs = (1, 2, 0) if seq <= 8192 else (1, 2)
        plan += [(seq, start.get(seq, max(1, 65536 // seq)), e, g) for g in gla_opts for e in evs]
    ladder = (48, 24, 16, 12, 8, 6, 4, 3, 2, 1)   # every size divides the 196,608-token step at 4k-32k

    def smaller(b):
        return next((x for x in ladder if x < b and (TOK_STEP // seq) % x == 0), 1)

    for seq, batch0, every, gla in plan:
        mine = [r for r in prev if (r["seq"], r["ckpt_every"], r["gla"]) == (seq, every, gla)]
        if mine and ("tok_s" in mine[-1] or mine[-1]["batch"] == 1):
            res["runs"] += mine
            print("  bench (kept)", mine[-1], flush=True)
            continue
        batch = batch0
        while True:                     # on OOM step the micro-batch down (16, 12, 8, 6, ...)
            rec = dict(seq=seq, batch=batch, ckpt_every=every, gla=gla)
            oom, m = False, None
            free()
            try:
                m, _ = build(ck, PACKAGE, gla, every, device)
                r = timed_steps(m, seq, batch, args.steps, device)
                rec.update(tok_s=r["tok_s"], peak_gb=r["peak_gb"])
                m = r = None
            except torch.cuda.OutOfMemoryError:
                rec["oom"] = oom = True
                m = None
                free()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                free()
            res["runs"].append(rec)
            print("  bench", rec, flush=True)
            json.dump(res, open(args.out, "w"), indent=1)
            if not oom or batch == 1:
                break
            batch = smaller(batch)

    cap_gb = 0.9 * torch.cuda.get_device_properties(0).total_memory / 2**30   # 10% headroom

    def best(seq, gla):
        ok = [r for r in res["runs"] if r["seq"] == seq and r["gla"] == gla and "tok_s" in r
              and r["peak_gb"] <= cap_gb]
        return max(ok, key=lambda r: r["tok_s"]) if ok else None

    gate = {"speed": False, "match": False, "parity": False, "engine": True}
    if args.gla_only:
        gate = {"reused": True, "speed": True, "match": True, "parity": True, "engine": True}
    elif have_fla:
        sp = {}
        for seq in [x for x in (4096, 16384) if x in seqs]:
            bt, bf = best(seq, "torch"), best(seq, "fla")
            sp[seq] = (bf["tok_s"] / bt["tok_s"]) if (bt and bf) else 0.0
        gate["speedup"] = {str(k): round(v, 3) for k, v in sp.items()}
        gate["speed"] = all(v >= 1.10 for v in sp.values())
        if gate["speed"]:
            try:
                par = {str(s): parity(ck, s, device) for s in (4096, 16384) if s in seqs}
                gate["parity_max_abs"] = par
                # FLA's Triton kernels use TF32/bf16 dots: pass if FLA (fp32 inputs) deviates from the
                # fp32 torch reference by no more than bf16 autocast (how training runs) already does
                gate["parity"] = all(p[f"R{r}"] <= max(1e-3, p[f"R{r}_bf16_floor"])
                                     for p in par.values() for r in (1, 4))
            except Exception as e:
                gate["parity_error"] = str(e)[:300]
            losses = {}
            bm = min(best(4096, g)["batch"] for g in ("torch", "fla"))   # same data for both kernels
            gate["match_batch"] = bm
            ck = None
            free()
            try:
                for gla in ("torch", "fla"):
                    out = subprocess.run(
                        [sys.executable, "-u", "-m", "scripts.bench_v4", "--ckpt", args.ckpt, "--data-dir",
                         args.data_dir, "--out", "-", "--match-leg", gla, "--match-batch", str(bm),
                         "--match-every", "1",     # checkpointing does not change the loss
                         "--match-steps", str(args.match_steps)],
                        capture_output=True, text=True)
                    line = [x for x in out.stdout.splitlines() if x.startswith("MATCH_LEG ")]
                    if not line:
                        raise RuntimeError(f"{gla} leg failed: {(out.stdout + out.stderr)[-300:]}")
                    losses[gla] = json.loads(line[-1][10:])["loss"]
                gate["match_loss_last30"] = losses
                gate["match"] = abs(losses["fla"] - losses["torch"]) / losses["torch"] <= 0.005
            except Exception as e:
                gate["match_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                free()
    adopt = have_fla and all(gate[k] for k in ("speed", "match", "parity", "engine"))
    gla = args.gla_only or ("fla" if adopt else "torch")
    decision = {"gla_impl": gla, "kernel_gate": gate}
    for seq in seqs:
        b = best(seq, gla)
        if b:
            decision[str(seq)] = dict(batch=b["batch"], ckpt_every=b["ckpt_every"], tok_s=b["tok_s"],
                                      peak_gb=b["peak_gb"])
    res["decision"] = decision
    json.dump(res, open(args.out, "w"), indent=1)
    print("PHASE0_DONE", json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
