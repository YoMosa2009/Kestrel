"""Kestrel V4 local worker: runs jobs from the Colab pipeline on this PC's GPU (RTX 3060).

The Colab pipeline (scripts/v4_pipeline.py) writes job files to Drive at Kestrel/v4/jobs/<key>.json;
Google Drive for desktop syncs them here. This worker claims each job, fetches its inputs from Drive
to local disk, runs it under kestrel.vramcap (PyTorch hard-capped below free VRAM: no spill into
system RAM), uploads its outputs to Drive, and writes <key>.done.json. Both machines therefore work
at the same time: the Colab GPU on the main line, this GPU on side arms, baselines and evals.

Job file fields:
    module     python module to run (e.g. kestrel.train, scripts.eval_v4)
    args       list; placeholders {DATA} {VAL5B} {LRUNS} {KD} {CACHE} {PY} are substituted
    inputs     Drive-relative paths (under Kestrel/) copied to {CACHE}/<same path> first
    tags       v4 data tags whose train/val shards are copied from datasets/v4 into {DATA}
    outputs    [[local path with placeholders, Drive-relative destination], ...] uploaded after
    then       [[module, [args]], ...] run after the main command (same placeholders)
    bench      true: run the local throughput bench first (once) to pick batch/checkpointing

    python -m scripts.v4_local                    # loop forever (Ctrl+C to stop)
    python -m scripts.v4_local --once             # one pass, then exit
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time

DRIVE = os.environ.get("KESTREL_DRIVE", "I:/My Drive/Kestrel")
WORK = os.environ.get("KESTREL_LOCAL", "C:/kestrel_v4")
DATA = f"{WORK}/data"
VAL5B = f"{WORK}/val5b"
LRUNS = f"{WORK}/runs"
CACHE = f"{WORK}/cache"
JOBS = f"{DRIVE}/v4/jobs"
LOGS = f"{DRIVE}/v4/logs"
DSV4 = f"{DRIVE}/datasets/v4"
LOCAL_DATA_SRC = ["S:/AI Architecture/data_5b", f"{DRIVE}/datasets/quality_v3"]
PY = sys.executable
HOST = socket.gethostname()
RESUME = True          # first pass after start: re-run jobs this host claimed but never finished


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def copy_if_needed(src, dst):
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)
    return True


def ensure_base_data():
    """data_5b (local copy) + quality_v3 (Drive) into one local SSD dir; val shards of data_5b
    also into VAL5B, the suite behind every V1-V3 number."""
    n = 0
    for src in LOCAL_DATA_SRC:
        for f in sorted(glob.glob(f"{src}/*.bin")):
            n += copy_if_needed(f, f"{DATA}/{os.path.basename(f)}")
    for f in sorted(glob.glob(f"{LOCAL_DATA_SRC[0]}/val*.bin")):
        n += copy_if_needed(f, f"{VAL5B}/{os.path.basename(f)}")
    if n:
        log(f"base data: {n} files copied to {DATA}")


def ensure_tags(tags):
    for t in tags:
        if not os.path.exists(f"{DSV4}/done_{t}.json"):
            raise RuntimeError(f"data tag {t} not finished on Drive yet")
        for f in glob.glob(f"{DSV4}/train_{t}_*.bin") + glob.glob(f"{DSV4}/val_{t}.bin"):
            copy_if_needed(f, f"{DATA}/{os.path.basename(f)}")


def subst(x):
    return (str(x).replace("{DATA}", DATA).replace("{VAL5B}", VAL5B).replace("{LRUNS}", LRUNS)
            .replace("{KD}", DRIVE).replace("{CACHE}", CACHE).replace("{PY}", PY))


def run_logged(cmd, logpath):
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    with open(logpath, "a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, encoding="utf-8", errors="replace",
                             env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        tail = []
        for line in p.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
            tail = (tail + [line])[-30:]
        p.wait()
    return p.returncode, "".join(tail)


def local_bench(logpath):
    """Pick batch/checkpointing for this GPU at 4k and 8k (largest batch that fits under the cap)."""
    out = f"{DRIVE}/v4/evals/phase0_local.json"
    if os.path.exists(out) and "decision" in json.load(open(out)):
        return json.load(open(out))["decision"]
    ck = f"{CACHE}/runs/pretrain_v3/ckpt.pt"
    copy_if_needed(f"{DRIVE}/runs/pretrain_v3/ckpt.pt", ck)
    rc, tail = run_logged([PY, "-u", "-m", "kestrel.vramcap", "scripts.bench_v4", "--ckpt", ck,
                           "--data-dir", DATA, "--out", f"{WORK}/phase0_local.json",
                           "--seqs", "4096,8192"], logpath)
    if rc != 0:
        raise RuntimeError(f"local bench failed: {tail[-600:]}")
    shutil.copyfile(f"{WORK}/phase0_local.json", out)
    return json.load(open(out))["decision"]


def run_job(path):
    key = os.path.basename(path)[:-5]
    job = json.load(open(path))
    claim = f"{JOBS}/{key}.claimed.json"
    json.dump({"host": HOST, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, open(claim, "w"))
    logpath = f"{WORK}/logs/local_{key}.log"
    log(f"job {key}: {job['module']}")
    t0 = time.time()
    rc, tail, info = 1, "", {}
    try:
        ensure_base_data()
        ensure_tags(job.get("tags", []))
        for rel in job.get("inputs", []):
            copy_if_needed(f"{DRIVE}/{rel}", f"{CACHE}/{rel}")
        args = [subst(a) for a in job["args"]]
        if job.get("bench"):
            dec = local_bench(logpath)
            d = dec.get(job.get("seq_key", "4096"), {})
            if dec.get("gla_impl") == "fla":          # FLA's Triton kernels passed this GPU's gate
                if "--arch" in args:
                    i = args.index("--arch") + 1
                    args[i] = ",".join(x for x in (args[i], "gla_impl=fla") if x)
                else:
                    args += ["--arch", "gla_impl=fla"]
                info["gla_impl"] = "fla"
            b = int(d.get("batch", 1))
            every = int(d.get("ckpt_every", 1))
            seq = int(job.get("seq_key", "4096"))
            args += ["--batch", str(b), "--accum", str(max(1, job.get("tok_step", 196608) // (b * seq)))]
            if every > 0:
                args += ["--grad-checkpoint", "--grad-checkpoint-every", str(every)]
            info["batch"], info["ckpt_every"] = b, every
        # nocap: the job is a coordinator that launches its own capped GPU processes (v4_diloco)
        cap = [] if job.get("nocap") else ["kestrel.vramcap"]
        rc, tail = run_logged([PY, "-u", "-m", *cap, job["module"], *args], logpath)
        for mod, extra in job.get("then", []):
            if rc != 0:
                break
            rc, tail = run_logged([PY, "-u", "-m", "kestrel.vramcap", mod, *[subst(a) for a in extra]],
                                  logpath)
        if rc == 0:
            for src, rel in job.get("outputs", []):
                src = subst(src)
                for f in (glob.glob(src) if any(c in src for c in "*?") else [src]):
                    dst = f"{DRIVE}/{rel}"
                    if rel.endswith("/"):
                        dst += os.path.basename(f)
                    if os.path.exists(f):
                        copy_if_needed(f, dst)
    except Exception as e:
        tail = f"{type(e).__name__}: {e}"
        log("job error:", tail)
    finally:
        try:
            shutil.copyfile(logpath, f"{LOGS}/local_{key}.log")
        except OSError:
            pass
    done = {"rc": rc, "host": HOST, "minutes": round((time.time() - t0) / 60, 1),
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), "tail": tail[-1500:], **info}
    json.dump(done, open(f"{JOBS}/{key}.done.json", "w"), indent=1)
    log(f"job {key} finished rc={rc} in {done['minutes']} min")


def pending():
    out = []
    for p in sorted(glob.glob(f"{JOBS}/*.json")):
        b = os.path.basename(p)
        if b.endswith((".claimed.json", ".done.json")):
            continue
        key = b[:-5]
        if os.path.exists(f"{JOBS}/{key}.done.json"):
            continue
        c = f"{JOBS}/{key}.claimed.json"
        if os.path.exists(c) and not (RESUME and json.load(open(c)).get("host") == HOST):
            continue                    # claimed elsewhere; our own unfinished claims are resumed
        out.append(p)
    return sorted(out, key=lambda p: json.load(open(p)).get("priority", 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(JOBS, exist_ok=True)
    for d in (DATA, VAL5B, LRUNS, CACHE, f"{WORK}/logs"):
        os.makedirs(d, exist_ok=True)
    log(f"local worker on {HOST}, Drive {DRIVE}, work dir {WORK}")
    while True:
        with open(f"{DRIVE}/v4/local_worker.txt", "w") as f:      # heartbeat for the pipeline
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {HOST}\n")
        global RESUME
        jobs = pending()
        RESUME = False
        if jobs:
            run_job(jobs[0])
            continue
        if args.once:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
