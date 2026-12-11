"""Kestrel V4.1 (2026-12-10): V4 with RoPE instead of NoPE for long context.

Why: at the same point of Phase 3 the RoPE arm's val loss was 1.696 against NoPE's 1.780 (Phase 2
end: 1.672); NoPE won the A/B only on near-zero retrieval after 25M tokens, and V4's base ended
below V3. V4.1 continues the RoPE arm instead:

  1. 16k extension: from p3ab_rope (RoPE theta 1e6, 8k), ~80M tokens at 16k, ~20% long data
  2. decay: ~80M tokens at 16k on a quality-heavy mix, 15% long data
     gate evals (bench, probes, loops, NIAH 4k-16k) against the V3 base; context to advertise
  3. SFT, Roost, final evals, GGUF export -> $KD/release_v41 (V4's files stay untouched)

Resumable through $KD/v4/state.json (keys v41_*).

    python -u -m scripts.v41
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time

import scripts.v4_pipeline as P
from scripts.v4_pipeline import (DATA, DSV4, EV, KD, LOCAL, RUNS, TOK_STEP, VAL5B, batch_for,
                                 ck_step, done, ensure_base_data, ensure_v4_tags, finish, fork_run,
                                 load_state, save_state, sh, status, train)

SUITE = f"{EV}/v41_suite.json"
AB = f"{RUNS}/p3ab_rope"
EXT = f"{RUNS}/v41_16k"
DEC = f"{RUNS}/v41_decay"
SFT = f"{RUNS}/sft_v41"
OUT = f"{KD}/release_v41"
MIX_EXT = ("lbook=12,larx=6,lsyn=2,v4web=14,v4ufw=8,v4cos=14,v4py=10,v4code=7,v4math=6,v4wiki=4,"
           "qknow=10,qweb=5,inst=1,tool=1")
MIX_DEC = ("qknow=16,qweb=12,v4web=12,v4ufw=8,v4cos=10,v4py=8,v4code=5,v4math=6,qmath=2,v4wiki=3,"
           "sftmix=3,lbook=8,larx=5,lsyn=2")
EXT_TOKENS = 80e6
DEC_TOKENS = 80e6


def ev(ckpt, label, tasks, extra=""):
    allr = json.load(open(SUITE)) if os.path.exists(SUITE) else {}
    if label in allr and all(t in allr[label] for t in tasks):
        return allr[label]
    sh(f"{sys.executable} -u -m scripts.eval_v4 --ckpt {ckpt} --label {label} --out {SUITE} "
       f"--tasks {' '.join(tasks)} {extra}", "v41.log")
    return json.load(open(SUITE))[label]


def main():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    st = load_state()
    st.setdefault("v41_sessions", []).append({"start": time.strftime("%Y-%m-%d %H:%M"), "gpu": gpu})
    save_state(st)
    p0 = st["phase0"]["decision"]                       # measured on the L4
    if "A100" in gpu:
        p0 = st["phase0_gpu"]["NVIDIA_A100_SXM4_80GB"]
    elif "L4" not in gpu:
        raise SystemExit(f"no batch measurements for {gpu}: run on an L4 or A100")
    if p0.get("gla_impl") == "fla":
        sh("pip -q install --no-deps flash-linear-attention==0.6.1 fla-core==0.6.1 einops", check=False)

    status("V4.1: data")
    ensure_base_data()
    ensure_v4_tags(P.PHASE2_TAGS + P.PHASE3_TAGS)
    os.makedirs(f"{LOCAL}/sft_local", exist_ok=True)
    for f in glob.glob(f"{DSV4}/sft/*"):
        out = f"{LOCAL}/sft_local/{os.path.basename(f)}"
        if not os.path.exists(out):
            shutil.copy(f, out)
    if not os.path.lexists(f"{DATA}/train_sftmix_000.bin"):
        os.symlink(f"{LOCAL}/sft_local/train_tokens.bin", f"{DATA}/train_sftmix_000.bin")
    b, a = batch_for(16384, p0, 4)
    p2_end = ck_step(f"{RUNS}/p2/ckpt.pt")

    # 1. 16k extension, plateau LR (same schedule origin as V4's 16k stage)
    if not done(st, "v41_ext"):
        fork_run(AB, EXT)
        s0 = ck_step(f"{AB}/ckpt.pt")
        n = int(EXT_TOKENS // TOK_STEP)
        status(f"V4.1 1/3: RoPE 16k extension, {n} steps")
        train(EXT, steps=s0 + n, seq=16384, batch=b, accum=a, mix=MIX_EXT, arch="context_length=16384",
              sched_start=p2_end, p0=p0, eval_every=10_000, logname="v41_16k.log")
        finish(st, "v41_ext", steps=n, mix=MIX_EXT)

    # 2. decay + gate evals
    if not done(st, "v41_decay"):
        fork_run(EXT, DEC)
        s0 = ck_step(f"{EXT}/ckpt.pt")
        n = int(DEC_TOKENS // TOK_STEP)
        status(f"V4.1 2/3: decay, {n} steps at 16k")
        train(DEC, steps=s0 + n, seq=16384, batch=b, accum=a, mix=MIX_DEC, sched_start=s0, warmup=1,
              decay_frac=1.0, p0=p0, eval_every=10_000, logname="v41_decay.log")
        finish(st, "v41_decay", steps=n, mix=MIX_DEC)
    if not done(st, "v41_gate"):
        status("V4.1 2/3: base evals")
        r = ev(f"{DEC}/ckpt.pt", "v41_base", ["bench", "probes", "loops", "niah"],
               f"--data-dir {VAL5B} --lengths 4096,8192,16384 --niah-per 10")
        v3 = json.load(open(f"{EV}/local_v3_base.json"))["v3_base"]
        v4 = json.load(open(f"{EV}/v4_suite.json"))["v4_base"]
        ok_ctx = [L for L in (4096, 8192, 16384)
                  if min(r["niah"]["passkey"][str(L)] or 0, r["niah"]["kv"][str(L)] or 0) >= 0.9]
        cmp = {k: {"bench": x["bench"]["mean_acc_norm"], "probes": x["probes"]["mean"],
                   "val_r2": x["loops"]["R2"]} for k, x in (("v3", v3), ("v4", v4), ("v41", r))}
        finish(st, "v41_gate", compare=cmp, niah=r["niah"], context=max(ok_ctx) if ok_ctx else 4096)
        P.log("V4.1 BASE", json.dumps(st["v41_gate"]))
    ctx = st["v41_gate"]["context"]

    # 3. SFT, Roost, evals, export
    if not done(st, "v41_sft"):
        m = json.load(open(f"{LOCAL}/sft_local/manifest.json"))
        s0 = ck_step(f"{DEC}/ckpt.pt")
        n = max(50, round(2 * m["tokens"]["train"] / TOK_STEP))
        status(f"V4.1 3/3: SFT {n} steps")
        train(SFT, steps=s0 + n, seq=16384, batch=b, accum=a, sft_dir=f"{LOCAL}/sft_local",
              init_from=f"{DEC}/ckpt.pt", sched_start=s0, warmup=15, decay_frac=0.5,
              muon=0.004, adamw=0.0006, p0=p0, eval_every=50, logname="sft_v41.log")
        finish(st, "v41_sft", steps=n)
    os.makedirs(OUT, exist_ok=True)
    if not done(st, "v41_roost"):
        status("V4.1 3/3: Roost")
        a_ = "/content/assets"
        os.makedirs(a_, exist_ok=True)
        if not os.path.isdir(f"{a_}/roost-data"):
            sh(f"wget -q -O {a_}/roost-data.zip https://github.com/YoMosa2009/Kestrel/releases/download/v1.0.0/roost-data.zip"
               f" && unzip -q -o {a_}/roost-data.zip -d {a_}/roost-data")
        rc, _ = sh(f"{sys.executable} -u -m scripts.roost_v2 --ckpt {SFT}/ckpt.pt --replay-dir {a_}/roost-data "
                   f"--out /content/v41roost --skip-benchmark --v2-setting row-self-x2",
                   "v41.log", check=False, env={"KESTREL_CONTEXT": str(ctx)})
        built = os.path.exists("/content/v41roost/kestrel-nano-v2-weights.pt")
        if built:
            shutil.copy("/content/v41roost/kestrel-nano-v2-weights.pt", f"{OUT}/roost-weights.pt")
        if os.path.exists("/content/v41roost/results.json"):
            shutil.copy("/content/v41roost/results.json", f"{OUT}/roost-results.json")
        finish(st, "v41_roost", rc=rc, built=built)
    final = f"{OUT}/roost-weights.pt" if st["v41_roost"]["built"] else f"{SFT}/ckpt.pt"
    if not done(st, "v41_final_evals"):
        status("V4.1 3/3: final evals")
        ev(final, "v41_final", ["tools", "niah"], "--lengths 1024,4096,8192,16384 --niah-per 6")
        finish(st, "v41_final_evals")
    if not done(st, "v41_export"):
        status("V4.1 3/3: export + C# parity")
        g = "/content/gguf41"
        os.makedirs(g, exist_ok=True)
        name = '--name "Kestrel-Nano V4.1" --version V4.1'
        sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4.1-f32.gguf "
           f"--dtype f32 {name} --context {ctx} --fixture {g}/parity-v41.json "
           f"--save-pt {g}/kestrel-nano-v4.1-weights.pt", "v41.log")
        for q in ("f16", "q8_0"):
            sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4.1-{q}.gguf "
               f"--dtype {q} {name} --context {ctx}", "v41.log")
        dn = os.path.expanduser("~/.dotnet/dotnet")
        if not os.path.exists(dn):
            sh("curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 8.0 > /dev/null")
        for q in ("f32", "f16", "q8_0"):
            sh(f"DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 {dn} run -c Release --project app/Kestrel.Cli "
               f"-- parity {g}/kestrel-nano-v4.1-{q}.gguf {g}/parity-v41.json | tee {g}/parity-v41-{q}.txt",
               "v41.log", check=False)
        sh(f"md5sum {g}/*.gguf | tee {g}/md5.txt")
        for f in os.listdir(g):
            if not f.endswith("f32.gguf"):
                shutil.copy(f"{g}/{f}", f"{OUT}/{f}")
        finish(st, "v41_export", files=sorted(os.listdir(OUT)), context=ctx)
    status("V41_DONE")


if __name__ == "__main__":
    main()
