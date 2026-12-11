"""Kestrel V4 finishing stages (docs/14 §5 Phase 4 tail): context gate, Roost, final evals, GGUF
export and C# parity. Run by scripts/v4_pipeline.py after SFT, as its own process so it is always
the latest code on the v4 branch. Resumable through the same $KD/v4/state.json.

    python -u -m scripts.v4_finish
"""

from __future__ import annotations

import os
import shutil
import sys

from scripts.v4_pipeline import (EV, KD, LOCAL, RUNS, VAL5B, done, evalv4, finish, git_pull,
                                 load_state, sh, status)


def main():
    st = load_state()
    sft_ck = f"{RUNS}/sft_v4/ckpt.pt"

    # context length to advertise: the longest length whose passkey + kv NIAH is >= 90%
    if not done(st, "ctx_gate"):
        r = evalv4(f"{RUNS}/p4_decay/ckpt.pt", "v4_decay", ["niah"],
                   "--lengths 4096,8192,16384,32768 --niah-per 10")
        ok = [L for L in (4096, 8192, 16384, 32768)
              if min(r["niah"]["passkey"][str(L)] or 0, r["niah"]["kv"][str(L)] or 0) >= 0.9]
        ctx = max(ok) if ok else 4096
        finish(st, "ctx_gate", context=ctx, niah=r["niah"])
    ctx = st["ctx_gate"]["context"]

    git_pull()
    if not done(st, "roost"):
        status("Roost: re-teach the self-facts")
        a = "/content/assets"
        os.makedirs(a, exist_ok=True)
        if not os.path.isdir(f"{a}/roost-data"):
            sh(f"wget -q -O {a}/roost-data.zip https://github.com/YoMosa2009/Kestrel/releases/download/v1.0.0/roost-data.zip"
               f" && unzip -q -o {a}/roost-data.zip -d {a}/roost-data")
        rc, _ = sh(f"{sys.executable} -u -m scripts.roost_v2 --ckpt {sft_ck} --replay-dir {a}/roost-data "
                   f"--out /content/v4roost --skip-benchmark --v2-setting row-self-x2",
                   "roost.log", check=False, env={"KESTREL_CONTEXT": str(ctx)})
        built = os.path.exists("/content/v4roost/kestrel-nano-v2-weights.pt")
        os.makedirs(f"{KD}/release_v4", exist_ok=True)
        if built:
            shutil.copy("/content/v4roost/kestrel-nano-v2-weights.pt", f"{KD}/release_v4/roost-weights.pt")
        if os.path.exists("/content/v4roost/results.json"):
            shutil.copy("/content/v4roost/results.json", f"{KD}/release_v4/roost-results.json")
        finish(st, "roost", rc=rc, built=built)
    final = f"{KD}/release_v4/roost-weights.pt" if st["roost"]["built"] else sft_ck

    if not done(st, "final_evals"):
        status("final evals")
        evalv4(f"{RUNS}/p4_decay/ckpt.pt", "v4_base", ["bench", "probes", "loops"], f"--data-dir {VAL5B}")
        evalv4(final, "v4_final", ["tools", "niah"])
        sh(f"{sys.executable} -u -m scripts.eval_chat --ckpt {final} --label v4 --out {KD}/evals/chat_eval_v3.json",
           "evals.log", check=False)
        sh(f"{sys.executable} -u -m scripts.eval_generalization --ckpt {RUNS}/p4_decay/ckpt.pt "
           f"--data-dir {LOCAL}/data_5b --seq 4096 --label v4_base --out {EV}/v4_generalization.json",
           "evals.log", check=False)
        finish(st, "final_evals")

    if not done(st, "export"):
        status("export + C# parity")
        g = "/content/gguf"
        os.makedirs(g, exist_ok=True)
        name = '--name "Kestrel-Nano V4" --version V4'
        sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4-f32.gguf "
           f"--dtype f32 {name} --context {ctx} --fixture {g}/parity-v4.json --save-pt {g}/kestrel-nano-v4-weights.pt",
           "export.log")
        for q in ("f16", "q8_0"):
            sh(f"{sys.executable} -m scripts.export_gguf --ckpt {final} --out {g}/kestrel-nano-v4-{q}.gguf "
               f"--dtype {q} {name} --context {ctx}", "export.log")
        dn = os.path.expanduser("~/.dotnet/dotnet")
        if not os.path.exists(dn):
            sh("curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 8.0 > /dev/null")
        for q in ("f32", "f16", "q8_0"):
            sh(f"DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 {dn} run -c Release --project app/Kestrel.Cli "
               f"-- parity {g}/kestrel-nano-v4-{q}.gguf {g}/parity-v4.json | tee {g}/parity-v4-{q}.txt",
               "export.log", check=False)
        sh(f"md5sum {g}/*.gguf | tee {g}/md5.txt")
        for f in os.listdir(g):
            if not f.endswith("f32.gguf"):
                shutil.copy(f"{g}/{f}", f"{KD}/release_v4/{f}")
        finish(st, "export", files=sorted(os.listdir(f"{KD}/release_v4")))
    status("V4_PIPELINE_DONE")


if __name__ == "__main__":
    main()
