"""Kestrel V4 repair (2026-12-10): recover the base quality V4 lost against V3 without a V4.1.

  1. loop sweep: the V4 base at R3/R4 and the V3 base at R3 on bench + probes (R2 already exist),
     to see whether more loops at inference close the gap; picks the release loop count.
  2. repair decay: Phase 4 again from the pre-decay V4 checkpoint (p3_32k, still at plateau LR),
     twice as long (~100M tokens) and on a short, quality-heavy mix with ~15% long data kept so
     the 32k ability is not forgotten. Gate: the repaired base must beat the V4 base, else stop.
  3. SFT, Roost, final evals, GGUF export -> $KD/release_v4r (V4's files stay untouched).

Resumable through $KD/v4/state.json (keys rep_*).

    python -u -m scripts.v4_repair --units-per-hour 13.1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

import scripts.v4_pipeline as P
from scripts.v4_pipeline import (DATA, DSV4, EV, KD, LOCAL, RUNS, TOK_STEP, V3_BASE, VAL5B,
                                 batch_for, ck_step, done, ensure_base_data, ensure_v4_tags,
                                 finish, fork_run, load_state, save_state, sh, status, train)

REP = f"{EV}/repair_suite.json"
V4_BASE = f"{RUNS}/p4_decay/ckpt.pt"
PRE = f"{RUNS}/p3_32k/ckpt.pt"
RUN = f"{RUNS}/p4_repair"
SFT = f"{RUNS}/sft_v4r"
OUT = f"{KD}/release_v4r"
# short quality data first (V3's qknow/qweb are what V3's val set and the benchmarks reward),
# 15% long data (lbook/larx/lsyn) so 16k-32k retrieval survives the decay
MIX_REP = ("qknow=16,qweb=12,v4web=12,v4ufw=8,v4cos=10,v4py=8,v4code=5,v4math=6,qmath=2,v4wiki=3,"
           "sftmix=3,lbook=8,larx=5,lsyn=2")
REP_TOKENS = 100e6


def ev(ckpt, label, tasks, extra="", out=REP):
    allr = json.load(open(out)) if os.path.exists(out) else {}
    if label in allr and all(t in allr[label] for t in tasks):
        return allr[label]
    sh(f"{sys.executable} -u -m scripts.eval_v4 --ckpt {ckpt} --label {label} --out {out} "
       f"--tasks {' '.join(tasks)} {extra}", "repair.log")
    return json.load(open(out))[label]


def score(r):
    return r["bench"]["mean_acc_norm"], r["probes"]["mean"]


def with_r_default(src, dst, r):
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ck["cfg"]["r_default"] = int(r)
    torch.save(ck, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units-per-hour", type=float, default=None)
    ap.add_argument("--stop-after", default=None)
    args = ap.parse_args()
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    if args.units_per_hour:
        P.UNITS_PER_HOUR = args.units_per_hour
    st = load_state()
    st.setdefault("rep_sessions", []).append({"start": time.strftime("%Y-%m-%d %H:%M"), "gpu": gpu})
    save_state(st)

    p0 = st["phase0"]["decision"]
    if p0.get("gla_impl") == "fla":
        sh("pip -q install --no-deps flash-linear-attention==0.6.1 fla-core==0.6.1 einops", check=False)
    p0_gpu = json.load(open(f"{EV}/phase0.json")).get("gpu", "")
    if gpu and gpu != p0_gpu:
        tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
        st.setdefault("phase0_gpu", {})
        if tag not in st["phase0_gpu"]:
            status(f"repair: phase 0 for {gpu}")
            sh(f"{sys.executable} -u -m scripts.bench_v4 --ckpt {V3_BASE} --data-dir {DATA} "
               f"--out {EV}/phase0_{tag}.json --gla-only {p0['gla_impl']}", "phase0.log")
            st["phase0_gpu"][tag] = json.load(open(f"{EV}/phase0_{tag}.json"))["decision"]
            save_state(st)
        p0 = st["phase0_gpu"][tag]

    # 1. loop sweep (R2 numbers come from the V4 run's own suite files)
    if not done(st, "rep_loops"):
        suite = json.load(open(f"{EV}/v4_suite.json"))
        v3 = json.load(open(f"{EV}/local_v3_base.json"))["v3_base"]
        res = {"v4_r2": score(suite["v4_base"]), "v3_r2": score(v3)}
        for ck, lab, r in ((V4_BASE, "v4_base_r3", 3), (V4_BASE, "v4_base_r4", 4), (V3_BASE, "v3_base_r3", 3)):
            status(f"repair 1/3: {lab}")
            res[lab.replace("_base", "")] = score(ev(ck, lab, ["bench", "probes"], f"--r {r}"))
        # release loop count: the R with the best bench mean, if it beats R2 by >= 0.005
        best = max((2, 3, 4), key=lambda r: res[f"v4_r{r}"][0])
        rdef = best if res[f"v4_r{best}"][0] >= res["v4_r2"][0] + 0.005 else 2
        finish(st, "rep_loops", scores=res, r_default=rdef)
        P.log("LOOP SWEEP", json.dumps(st["rep_loops"]))
    rdef = st["rep_loops"]["r_default"]
    if args.stop_after == "loops":
        return

    # 2. repair decay from the plateau checkpoint
    ensure_base_data()
    ensure_v4_tags(P.PHASE2_TAGS + P.PHASE3_TAGS)
    os.makedirs(f"{LOCAL}/sft_local", exist_ok=True)
    for f in glob.glob(f"{DSV4}/sft/*"):
        out = f"{LOCAL}/sft_local/{os.path.basename(f)}"
        if not os.path.exists(out):
            shutil.copy(f, out)
    if not os.path.lexists(f"{DATA}/train_sftmix_000.bin"):
        os.symlink(f"{LOCAL}/sft_local/train_tokens.bin", f"{DATA}/train_sftmix_000.bin")
    if not done(st, "rep_decay"):
        if not os.path.exists(f"{RUN}/ckpt.pt"):
            fork_run(f"{RUNS}/p3_32k", RUN)
        s0 = ck_step(PRE)
        n = int(REP_TOKENS // TOK_STEP)
        status(f"repair 2/3: decay {n} steps at 16k from p3_32k")
        b, a = batch_for(16384, p0, 4)
        train(RUN, steps=s0 + n, seq=16384, batch=b, accum=a, mix=MIX_REP, sched_start=s0, warmup=1,
              decay_frac=1.0, p0=p0, eval_every=10_000, logname="p4_repair.log")
        finish(st, "rep_decay", steps=n, mix=MIX_REP)
    if not done(st, "rep_gate"):
        status("repair 2/3: gate evals")
        r = ev(f"{RUN}/ckpt.pt", "v4r_base", ["bench", "probes", "loops", "niah"],
               f"--data-dir {VAL5B} --lengths 4096,8192,16384,32768 --niah-per 10")
        if rdef != 2:
            rr = ev(f"{RUN}/ckpt.pt", f"v4r_base_r{rdef}", ["bench", "probes"], f"--r {rdef}")
            if score(rr)[0] < score(r)[0] + 0.005:
                rdef = 2                         # the extra loop doesn't pay on the repaired base
        old = score(json.load(open(f"{EV}/v4_suite.json"))["v4_base"])
        new = score(r)
        ok = new[0] >= old[0] + 0.003 or (new[1] >= old[1] + 0.01 and new[0] >= old[0] - 0.002)
        pk16 = r["niah"]["passkey"].get("16384") or 0
        ok = ok and pk16 >= 0.8
        ok_ctx = [L for L in (4096, 8192, 16384, 32768)
                  if min(r["niah"]["passkey"][str(L)] or 0, r["niah"]["kv"][str(L)] or 0) >= 0.9]
        finish(st, "rep_gate", passed=ok, old=old, new=new, val_r2=r["loops"]["R2"], passkey16=pk16,
               r_default=rdef, context=max(ok_ctx) if ok_ctx else 4096)
        P.log("REPAIR GATE", json.dumps(st["rep_gate"]))
    if not st["rep_gate"]["passed"]:
        status("REPAIR_DONE: the repaired base did not beat the V4 base; V4 stays as it is")
        return
    rdef, ctx = st["rep_gate"]["r_default"], st["rep_gate"]["context"]

    # 3. SFT, Roost, evals, export
    if not done(st, "rep_sft"):
        m = json.load(open(f"{LOCAL}/sft_local/manifest.json"))
        s0 = ck_step(f"{RUN}/ckpt.pt")
        n = max(50, round(2 * m["tokens"]["train"] / TOK_STEP))
        status(f"repair 3/3: SFT {n} steps")
        b, a = batch_for(16384, p0, 4)
        train(SFT, steps=s0 + n, seq=16384, batch=b, accum=a, sft_dir=f"{LOCAL}/sft_local",
              init_from=f"{RUN}/ckpt.pt", sched_start=s0, warmup=15, decay_frac=0.5,
              muon=0.004, adamw=0.0006, p0=p0, eval_every=50, logname="sft_v4r.log")
        finish(st, "rep_sft", steps=n)
    os.makedirs(OUT, exist_ok=True)
    if not done(st, "rep_roost"):
        status("repair 3/3: Roost")
        a = "/content/assets"
        os.makedirs(a, exist_ok=True)
        if not os.path.isdir(f"{a}/roost-data"):
            sh(f"wget -q -O {a}/roost-data.zip https://github.com/YoMosa2009/Kestrel/releases/download/v1.0.0/roost-data.zip"
               f" && unzip -q -o {a}/roost-data.zip -d {a}/roost-data")
        rc, _ = sh(f"{sys.executable} -u -m scripts.roost_v2 --ckpt {SFT}/ckpt.pt --replay-dir {a}/roost-data "
                   f"--out /content/v4rroost --skip-benchmark --v2-setting row-self-x2",
                   "repair.log", check=False, env={"KESTREL_CONTEXT": str(ctx)})
        built = os.path.exists("/content/v4rroost/kestrel-nano-v2-weights.pt")
        if built:
            shutil.copy("/content/v4rroost/kestrel-nano-v2-weights.pt", f"{OUT}/roost-weights.pt")
        if os.path.exists("/content/v4rroost/results.json"):
            shutil.copy("/content/v4rroost/results.json", f"{OUT}/roost-results.json")
        finish(st, "rep_roost", rc=rc, built=built)
    final = f"{OUT}/roost-weights.pt" if st["rep_roost"]["built"] else f"{SFT}/ckpt.pt"
    if rdef != 2:
        with_r_default(final, "/content/v4r_final.pt", rdef)
        final = "/content/v4r_final.pt"
    if not done(st, "rep_final_evals"):
        status("repair 3/3: final evals")
        ev(final, "v4r_final", ["tools", "niah"])
        finish(st, "rep_final_evals")
    if not done(st, "rep_export"):
        status("repair 3/3: export + C# parity")
        g = "/content/gguf_r"
        os.makedirs(g, exist_ok=True)
        name = '--name "Kestrel-Nano V4" --version V4'
        sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4-f32.gguf "
           f"--dtype f32 {name} --context {ctx} --fixture {g}/parity-v4.json --save-pt {g}/kestrel-nano-v4-weights.pt",
           "repair.log")
        for q in ("f16", "q8_0"):
            sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4-{q}.gguf "
               f"--dtype {q} {name} --context {ctx}", "repair.log")
        dn = os.path.expanduser("~/.dotnet/dotnet")
        if not os.path.exists(dn):
            sh("curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 8.0 > /dev/null")
        for q in ("f32", "f16", "q8_0"):
            sh(f"DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 {dn} run -c Release --project app/Kestrel.Cli "
               f"-- parity {g}/kestrel-nano-v4-{q}.gguf {g}/parity-v4.json | tee {g}/parity-v4-{q}.txt",
               "repair.log", check=False)
        sh(f"md5sum {g}/*.gguf | tee {g}/md5.txt")
        for f in os.listdir(g):
            if not f.endswith("f32.gguf"):
                shutil.copy(f"{g}/{f}", f"{OUT}/{f}")
        finish(st, "rep_export", files=sorted(os.listdir(OUT)), r_default=rdef, context=ctx)
    status("REPAIR_DONE")


if __name__ == "__main__":
    main()
