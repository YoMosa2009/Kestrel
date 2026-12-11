"""Kestrel V4 end to end on one Colab G4 (docs/14 §5): every phase, its gate, and the export.

Resumable: each stage records itself in $KD/v4/state.json when it finishes, and every training
run resumes from its own checkpoint, so after a disconnect the notebook just starts this again.
Gates are the pre-registered rules of docs/14 §5, applied automatically and logged.

    python -u -m scripts.v4_pipeline --units-left 249 2>&1 | tee -a $KD/v4/logs/pipeline.log
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import os
import shutil
import subprocess
import sys
import time

KD = "/content/drive/MyDrive/Kestrel"
V4 = f"{KD}/v4"
RUNS = f"{V4}/runs"
EV = f"{V4}/evals"
LOGS = f"{V4}/logs"
DSV4 = f"{KD}/datasets/v4"
LOCAL = "/content/v4"
DATA = f"{LOCAL}/data"            # every domain, symlinked
VAL5B = f"{LOCAL}/val5b"          # data_5b val shards only: the suite behind every V1-V3 number
NEW = f"{LOCAL}/new"              # this runtime's prepare_v4 output
V3_BASE = f"{KD}/runs/pretrain_v3/ckpt.pt"
V3_FINAL = f"{KD}/release_v3/roost-weights.pt"
V3_STEP = 27540                   # V3 base: 19,940 + 7,600 steps
UNITS_PER_HOUR = 10.05            # G4, HANDOFF.md §5; set from the GPU in main()
UNITS_PER_HOUR_BY_GPU = {"A100": 6.7, "RTX PRO 6000": 10.05, "H100": 13.0, "L4": 2.73}  # A100/G4: HANDOFF.md §5; L4: estimate, pass --units-per-hour
TOK_STEP = 196_608                # tokens per optimizer step in every phase (V3's)
ROUND_MIN = 60                    # shared Phase 2: Colab round length (minutes)
LOCAL_ROUND_MIN = 50              # the 3060's training time per round (it also syncs via Drive)
LOCAL_WAIT_S = 15 * 60            # how long the Colab GPU waits for the 3060's half of a round

PACKAGE = ("loop_gate=1,loop_reinject=1,loop_embed=1,attn_out_gate=1,value_residual=1,canon=1,"
           "r_max=4,r_train_probs=0.2/0.45/0.25/0.1")
MIX_P1 = "qknow=33,qweb=23,qmath=12,qcode=7,code=8,inst=6,cli=3,repo=3,tool=3,docs=1,sec=1"
MIX_P2 = ("v4web=21,v4ufw=14,v4cos=23,v4py=12.5,v4code=12.5,v4math=8,v4wiki=5,"
          "qknow=1,qweb=1,code=0.5,inst=0.5,tool=0.5,cli=0.5")
MIX_P3 = ("lbook=35,larx=20,lsyn=3,v4web=10,v4cos=8,v4py=6,v4code=5,v4math=4,v4wiki=3,"
          "qknow=3,inst=2,tool=1")
MIX_P4 = ("v4web=16,v4ufw=10,v4py=14,v4code=9,v4cos=10,v4wiki=5,sftmix=15,v4math=9,"
          "lbook=4,larx=3,qknow=2,inst=1,tool=1,lsyn=1")
PREP_GROUPS = [["v4web", "v4ufw"], ["v4cos", "v4math", "v4wiki"], ["v4py"], ["v4code"],
               ["lbook", "larx", "lsyn"]]
PHASE2_TAGS = ["v4web", "v4ufw", "v4cos", "v4math", "v4wiki", "v4py", "v4code"]
PHASE3_TAGS = ["lbook", "larx", "lsyn"]

T0 = time.time()


# ------------------------------------------------------------------ plumbing

def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def load_state():
    p = f"{V4}/state.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def save_state(st):
    p = f"{V4}/state.json"
    json.dump(st, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def status(msg):
    with open(f"{V4}/status.txt", "w") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}\n")
    log("STATUS", msg)


def sh(cmd, logname=None, check=True, env=None, poll=None):
    """Run a command, streaming its output to stdout and (optionally) a log on Drive.
    poll(): checked about once a minute; returning True stops the command (rc -15)."""
    log("$", cmd if isinstance(cmd, str) else " ".join(cmd))
    lf = open(f"{LOGS}/{logname}", "a") if logname else None
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, **(env or {})})
    tail, last = [], time.time()
    for line in p.stdout:
        sys.stdout.write(line)
        if lf:
            lf.write(line); lf.flush()
        tail = (tail + [line])[-40:]
        if poll and time.time() - last > 60:
            last = time.time()
            if poll():
                log("poll asked to stop:", cmd if isinstance(cmd, str) else " ".join(cmd[:6]))
                p.terminate()
                break
    p.wait()
    if lf:
        lf.close()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {''.join(tail)[-1500:]}")
    return p.returncode, "".join(tail)


def git_pull():
    subprocess.run("git pull -q", shell=True)


def done(st, key):
    return st.get(key, {}).get("done", False)


def finish(st, key, **info):
    st[key] = {"done": True, "at": time.strftime("%Y-%m-%d %H:%M"),
               "hours_this_session": round((time.time() - T0) / 3600, 2), **info}
    save_state(st)


def run_finished(run):
    p = f"{run}/status.json"
    return os.path.exists(p) and json.load(open(p)).get("state") == "done"


def ck_step(path):
    import torch
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"])


# ------------------------------------------------------------------ data

def link_dir(src, dst, pattern="*.bin"):
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f"{src}/{pattern}"):
        t = f"{dst}/{os.path.basename(f)}"
        if not os.path.lexists(t):
            os.symlink(f, t)


def copy_local(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(f"{src}/*.bin")):
        out = f"{dst}/{os.path.basename(f)}"
        if not os.path.exists(out) or os.path.getsize(out) != os.path.getsize(f):
            shutil.copy(f, out)


def ensure_base_data():
    t = time.time()
    copy_local(f"{KD}/datasets/corpus-5b", f"{LOCAL}/data_5b")
    copy_local(f"{KD}/datasets/quality_v3", f"{LOCAL}/data_q")
    link_dir(f"{LOCAL}/data_5b", DATA)
    link_dir(f"{LOCAL}/data_q", DATA)
    link_dir(f"{LOCAL}/data_5b", VAL5B, "val*.bin")
    log(f"base data ready ({time.time() - t:.0f}s)")


def tags_done(tags):
    return [t for t in tags if os.path.exists(f"{DSV4}/done_{t}.json")]


def ensure_v4_tags(tags):
    """Copy finished tags from Drive when this runtime didn't build them; link them in."""
    os.makedirs(f"{LOCAL}/v4got", exist_ok=True)
    for t in tags_done(tags):
        for f in glob.glob(f"{DSV4}/train_{t}_*.bin") + glob.glob(f"{DSV4}/val_{t}.bin"):
            local = f"{NEW}/{os.path.basename(f)}"
            if os.path.exists(local) and os.path.getsize(local) == os.path.getsize(f):
                src = local
            else:
                src = f"{LOCAL}/v4got/{os.path.basename(f)}"
                if not os.path.exists(src) or os.path.getsize(src) != os.path.getsize(f):
                    shutil.copy(f, src)
            dst = f"{DATA}/{os.path.basename(f)}"
            if not os.path.lexists(dst):
                os.symlink(src, dst)


def start_prep():
    """Data prep runs on this runtime's CPUs in the background while the GPU trains."""
    procs = []
    running = subprocess.run("pgrep -af '[s]cripts.prepare'", shell=True, capture_output=True,
                             text=True).stdout
    if running.strip():                      # a restarted pipeline must not start a second copy
        log("prep already running; not starting another copy")
        return procs
    nice = ["nice", "-n", "19"]              # prep must not starve the GPU job of CPU
    for grp in PREP_GROUPS:
        todo = [t for t in grp if not os.path.exists(f"{DSV4}/done_{t}.json")]
        if not todo:
            continue
        lf = open(f"{LOGS}/prep_{'_'.join(todo)}.log", "a")
        procs.append(subprocess.Popen(
            nice + [sys.executable, "-u", "-m", "scripts.prepare_v4", "--out", NEW, "--sync-dir", DSV4,
             "--only", *todo], stdout=lf, stderr=subprocess.STDOUT))
        log(f"prep started: {todo}")
    if not os.path.exists(f"{DSV4}/sft/manifest.json"):
        lf = open(f"{LOGS}/prep_sft.log", "a")
        procs.append(subprocess.Popen(
            f"nice -n 19 {sys.executable} -u -m scripts.prepare_sft_v4 --examples 30000 --seq 16384 "
            f"--out {LOCAL}/sft && mkdir -p {DSV4}/sft && cp {LOCAL}/sft/*.bin {LOCAL}/sft/*.json* {DSV4}/sft/",
            shell=True, stdout=lf, stderr=subprocess.STDOUT))
        log("SFT build started")
    return procs


def wait_tags(tags, what):
    t = time.time()
    while len(tags_done(tags)) < len(tags):
        missing = sorted(set(tags) - set(tags_done(tags)))
        status(f"waiting for data {missing} before {what} ({(time.time() - t) / 60:.0f} min)")
        time.sleep(120)
    ensure_v4_tags(tags)


# ------------------------------------------------------------------ training

def train_args(out, *, steps, seq, mix=None, sft_dir=None, init_from=None, arch="", sched_start=None,
               warmup=30, decay_frac=0.0, muon=0.005, adamw=0.00075, eval_every=500, data_dir=DATA):
    """kestrel.train arguments shared by the Colab and the local (3060) runs; batch, accumulation
    and checkpointing are added per GPU."""
    a = ["--preset", "nano", "--bf16", "--fused-adam", "--prefetch", "3", "--seq", str(seq),
         "--steps", str(steps), "--warmup", str(warmup), "--decay-frac", str(decay_frac),
         "--muon-lr", str(muon), "--adamw-lr", str(adamw), "--out", out, "--log-every", "20",
         "--eval-every", str(eval_every), "--eval-iters", "4", "--ckpt-every", "400",
         "--ckpt-secs", "2400"]
    if arch:
        a += ["--arch", arch]
    if mix:
        a += ["--data-dir", data_dir, "--curriculum", "--mix", mix]
    if sft_dir:
        a += ["--sft-dir", sft_dir]
    if init_from:
        a += ["--init-from", init_from]
    if sched_start is not None:
        a += ["--schedule-start", str(sched_start)]
    return a


def run_state(run):
    try:
        return json.load(open(f"{run}/status.json")).get("state")
    except (OSError, ValueError):
        return None


def train(run, *, steps, seq, batch, accum, mix=None, sft_dir=None, init_from=None, arch="",
          sched_start=None, warmup=30, decay_frac=0.0, muon=0.005, adamw=0.00075, p0=None,
          eval_every=500, logname=None, poll=None, max_minutes=None):
    """Returns "done", or "stopped" when max_minutes ran out or poll() asked to stop (the trainer
    checkpoints and exits cleanly via control.json, so no work is lost)."""
    os.makedirs(run, exist_ok=True)
    if run_finished(run):
        log(f"{run} already finished")
        return "done"
    sk = p0.get(str(seq), {}) if p0 else {}
    every = sk.get("ckpt_every", 1)
    if p0 and p0.get("gla_impl") == "fla":
        arch = ",".join(a for a in (arch, "gla_impl=fla") if a)
    cmd = [sys.executable, "-u", "-m", "kestrel.train", "--batch", str(batch), "--accum", str(accum)]
    cmd += train_args(run, steps=steps, seq=seq, mix=mix, sft_dir=sft_dir,
                      init_from=init_from if not os.path.exists(f"{run}/ckpt.pt") else None,
                      arch=arch, sched_start=sched_start, warmup=warmup, decay_frac=decay_frac,
                      muon=muon, adamw=adamw, eval_every=eval_every)
    if every > 0:
        cmd += ["--grad-checkpoint", "--grad-checkpoint-every", str(every)]
    if max_minutes:
        cmd += ["--max-minutes", str(max_minutes)]
    ctl = f"{run}/control.json"
    asked = {"v": False}

    def _poll():
        if not asked["v"] and poll():
            asked["v"] = True
            log(f"poll: stopping {os.path.basename(run)} at its next step")
            json.dump({"command": "stop"}, open(ctl, "w"))
        return False

    for attempt in range(3):
        if os.path.exists(ctl):
            os.remove(ctl)
        rc, tail = sh(cmd, logname or os.path.basename(run) + ".log", check=False,
                      poll=_poll if poll else None)
        if run_finished(run):
            return "done"
        if rc == 0 and run_state(run) == "stopped":
            return "stopped"
        log(f"training exited rc={rc} without finishing (attempt {attempt + 1}); retrying from ckpt")
        time.sleep(30)
    raise RuntimeError(f"{run} failed 3 times: {tail[-800:]}")


# ------------------------------------------------------------------ local GPU (scripts/v4_local.py)

JOBS = f"{V4}/jobs"
LOCAL_CLAIM_GRACE = 45 * 60      # unclaimed this long -> the Colab GPU does the job itself


def submit_local(key, job):
    os.makedirs(JOBS, exist_ok=True)
    p = f"{JOBS}/{key}.json"
    if not os.path.exists(p) and not os.path.exists(f"{JOBS}/{key}.done.json"):
        job.setdefault("submitted", time.time())
        json.dump(job, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)
        log(f"local job submitted: {key}")


def local_result(key):
    p = f"{JOBS}/{key}.done.json"
    return json.load(open(p)) if os.path.exists(p) else None


def local_claimed(key):
    return os.path.exists(f"{JOBS}/{key}.claimed.json")


def local_unclaimed_too_long(key):
    p = f"{JOBS}/{key}.json"
    if local_claimed(key) or local_result(key) or not os.path.exists(p):
        return False
    return time.time() - json.load(open(p)).get("submitted", time.time()) > LOCAL_CLAIM_GRACE


def withdraw_local(key):
    """Take an unclaimed job back so the Colab GPU runs it."""
    p = f"{JOBS}/{key}.json"
    if os.path.exists(p) and not local_claimed(key):
        os.replace(p, f"{JOBS}/{key}.withdrawn")
        log(f"local job {key} withdrawn: running it on the Colab GPU")
        return True
    return False


def local_eval_json(label):
    return f"{EV}/local_{label}.json"


def local_eval(label):
    return json.load(open(local_eval_json(label)))[label]


def local_train_job(key, *, seq, tok_step=TOK_STEP, inputs=(), tags=(), evals=None, priority=1, **kw):
    """A training run on the 3060: trains in C:/kestrel_v4/runs/<key>, evaluates there, then uploads
    ckpt.pt, status.json and metrics.jsonl to v4/runs/<key>/ for the Colab side."""
    out = "{LRUNS}/" + key
    job = dict(module="kestrel.train", args=train_args(out, seq=seq, data_dir="{DATA}", **kw),
               bench=True, seq_key=str(seq), tok_step=tok_step, inputs=list(inputs), tags=list(tags),
               priority=priority,
               outputs=[[f"{out}/{f}", f"v4/runs/{key}/{f}"] for f in ("ckpt.pt", "metrics.jsonl", "status.json")])
    if evals:
        job["then"] = [["scripts.eval_v4", ["--ckpt", f"{out}/ckpt.pt", "--label", key,
                                            "--out", "{KD}/v4/evals/local_" + key + ".json", *evals]]]
    submit_local(key, job)


def fork_run(src_run, dst_run):
    """Continue a finished run under a new name (keeps optimizer + loader state)."""
    os.makedirs(dst_run, exist_ok=True)
    if not os.path.exists(f"{dst_run}/ckpt.pt"):
        shutil.copy(f"{src_run}/ckpt.pt", f"{dst_run}/ckpt.pt")


def batch_for(seq, p0, default):
    b = p0.get(str(seq), {}).get("batch") if p0 else None
    b = b or default
    return b, max(1, TOK_STEP // (b * seq))


def evalv4(ckpt, label, tasks, extra=""):
    """Eval on the Colab GPU (blocking)."""
    sh(f"{sys.executable} -u -m scripts.eval_v4 --ckpt {ckpt} --label {label} --out {EV}/v4_suite.json "
       f"--tasks {' '.join(tasks)} {extra}", "evals.log")
    return json.load(open(f"{EV}/v4_suite.json"))[label]


# ------------------------------------------------------------------ budget

def plan_tokens(st, units_left, p0, spent=None):
    """Fit Phases 1-4 into the units left (docs/14 §5): measured tok/s replaces estimates;
    if the cost is over, Phase 2 and the 16k/32k stages shrink; if under, they grow
    (Phase 2 up to x1.3, 16k up to x1.3)."""
    def cost(tokens, seq):
        tps = p0.get(str(seq), {}).get("tok_s") or p0.get("4096", {}).get("tok_s", 22000) * {
            8192: 0.9, 16384: 0.75, 32768: 0.6}.get(seq, 1.0)
        return tokens / (tps / 1.08) / 3600 * UNITS_PER_HOUR      # 8% for evals + saves
    base = dict(p1=75e6, p2=0.80e9, ab=25e6, p16=0.24e9, p32=0.13e9, p4=0.05e9, sft=35e6)
    fixed = 2 + 1.5 + 3 + 2 + 1.5 + 8           # arm evals, A/B evals, final evals, roost+export, smoke, reserve
    fixed *= max(1.0, UNITS_PER_HOUR / 6.7)     # those were sized for a ~6.7 units/hour GPU
    spent = spent or {}               # a replan mid-run: tokens already trained are already paid for
    def total(t):
        return (cost(2 * max(0, t["p1"] - spent.get("p1", 0)), 4096)
                + cost(max(0, t["p2"] - spent.get("p2", 0)), 4096) + cost(2 * t["ab"], 8192)
                + cost(t["p16"], 16384) + cost(t["p32"], 32768) + cost(t["p4"], 16384)
                + cost(t["sft"], 16384))
    avail = units_left - fixed
    t = dict(base)
    over = total(t) - avail
    if over > 0:
        k = 1.0
        while total(t) > avail and k > 0.3:
            k -= 0.02
            t["p2"], t["p16"], t["p32"] = base["p2"] * k, base["p16"] * k, base["p32"] * max(k, 0.5)
            t["p2"] = max(t["p2"], spent.get("p2", 0) + 50 * TOK_STEP)
    else:
        for _ in range(30):
            n = dict(t)
            n["p2"] = min(base["p2"] * 1.3, t["p2"] * 1.02)
            n["p16"] = min(base["p16"] * 1.3, t["p16"] * 1.02)
            if total(n) > avail or n == t:
                break
            t = n
    t = {k: int(v) for k, v in t.items()}
    t["est_units"] = round(total(t) + fixed, 1)
    t["units_left_at_plan"] = units_left
    return t


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units-left", type=float, required=True,
                    help="Colab compute units left when this session started (Resources panel)")
    ap.add_argument("--stop-after", default=None, help="stage name to stop after (debug)")
    ap.add_argument("--units-per-hour", type=float, default=None,
                    help="measured Colab rate for this GPU (Resources panel); overrides the table")
    ap.add_argument("--replan", action="store_true", help="recompute the token plan")
    ap.add_argument("--local-gpu", action="store_true",
                    help="also use a local GPU worker (scripts/v4_local.py) through the Drive job queue; "
                         "default: everything runs on the Colab GPU")
    ap.add_argument("--no-shared-p2", action="store_true",
                    help="Phase 2 on the Colab GPU alone (no rounds with the local 3060)")
    args = ap.parse_args()
    global UNITS_PER_HOUR
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    UNITS_PER_HOUR = args.units_per_hour or next(
        (v for k, v in UNITS_PER_HOUR_BY_GPU.items() if k in gpu), UNITS_PER_HOUR)
    log(f"GPU {gpu}: planning at {UNITS_PER_HOUR} units/hour")
    for d in (V4, RUNS, EV, LOGS, DSV4, LOCAL, DATA, NEW):
        os.makedirs(d, exist_ok=True)
    st = load_state()
    st.setdefault("sessions", []).append({"start": time.strftime("%Y-%m-%d %H:%M"),
                                          "units_left": args.units_left})
    save_state(st)

    def stop_here(name):
        if args.stop_after == name:
            log(f"--stop-after {name}")
            sys.exit(0)

    # 0. tests on CPU, before any GPU time is spent
    if not done(st, "tests"):
        status("tests")
        rc, out = sh(f"{sys.executable} -m scripts.test_v4", "tests.log", check=False,
                     env={"CUDA_VISIBLE_DEVICES": ""})
        if "V4_TEST_OK" not in out:
            raise SystemExit("V4 tests failed - see logs/tests.log")
        finish(st, "tests")
    stop_here("tests")

    procs = start_prep()
    ensure_base_data()
    ensure_v4_tags(PHASE2_TAGS + PHASE3_TAGS)

    # 0. Phase 0: measure, kernel gate
    if not done(st, "phase0"):
        status("phase 0: GPU throughput matrix + kernel gate")
        sh("pip -q install --no-deps flash-linear-attention==0.6.1 fla-core==0.6.1 einops", "phase0.log", check=False)
        sh(f"{sys.executable} -u -m scripts.bench_v4 --ckpt {V3_BASE} --data-dir {DATA} "
           f"--out {EV}/phase0.json", "phase0.log")
        finish(st, "phase0", decision=json.load(open(f"{EV}/phase0.json"))["decision"])
    p0 = st["phase0"]["decision"]
    if p0.get("gla_impl") == "fla":
        sh("pip -q install --no-deps flash-linear-attention==0.6.1 fla-core==0.6.1 einops", check=False)
    p0_gpu = json.load(open(f"{EV}/phase0.json")).get("gpu", "")
    if gpu and gpu != p0_gpu:
        # a different GPU (e.g. the L4 session ended and an A100 came up): same kernel decision,
        # but batch sizes, checkpointing and tok/s are re-measured for this GPU (a few minutes)
        tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
        st.setdefault("phase0_gpu", {})
        if tag not in st["phase0_gpu"]:
            status(f"phase 0 again for {gpu}: throughput with gla={p0['gla_impl']}")
            sh(f"{sys.executable} -u -m scripts.bench_v4 --ckpt {V3_BASE} --data-dir {DATA} "
               f"--out {EV}/phase0_{tag}.json --gla-only {p0['gla_impl']}", "phase0.log")
            st["phase0_gpu"][tag] = json.load(open(f"{EV}/phase0_{tag}.json"))["decision"]
            save_state(st)
        p0 = st["phase0_gpu"][tag]
        log("phase 0 for this GPU", json.dumps(p0))
    if "plan" not in st or args.replan:
        spent = {}
        if done(st, "p1_pkg") and done(st, "p1_ctrl"):
            spent["p1"] = 75e6
        if done(st, "p2"):
            spent["p2"] = st["plan"]["p2"]
        elif os.path.exists(f"{RUNS}/p2/ckpt.pt"):
            n1_old = max(50, int(st.get("plan", {}).get("p1", 75e6)) // TOK_STEP)
            spent["p2"] = max(0, ck_step(f"{RUNS}/p2/ckpt.pt") - V3_STEP - n1_old) * TOK_STEP
        st["plan"] = plan_tokens(st, args.units_left - 4, p0, spent)
        st["plan"]["spent_at_plan"] = spent
        save_state(st)
    plan = st["plan"]
    log("plan", json.dumps(plan))
    stop_here("phase0")

    # 0b. V3 baselines on the same suite (they only feed the final report)
    v3f = V3_FINAL if os.path.exists(V3_FINAL) else f"{KD}/runs/sft_v5/ckpt.pt"
    v3f_rel = os.path.relpath(v3f, KD).replace(os.sep, "/")
    if not args.local_gpu:
        args.no_shared_p2 = True
        if not done(st, "base_v3"):
            status("V3 baselines on the V4 eval suite")

            def have(label):                  # a restart must not redo a finished eval
                f = f"{EV}/local_{label}.json"
                return os.path.exists(f) and label in json.load(open(f))
            if not have("v3_base"):
                sh(f"{sys.executable} -u -m scripts.eval_v4 --ckpt {V3_BASE} --label v3_base "
                   f"--out {EV}/local_v3_base.json --tasks bench probes loops niah --data-dir {VAL5B}",
                   "evals.log")
            if not have("v3_final"):
                sh(f"{sys.executable} -u -m scripts.eval_v4 --ckpt {v3f} --label v3_final "
                   f"--out {EV}/local_v3_final.json --tasks tools niah --lengths 1024,4096,8192,16384 "
                   f"--niah-per 6", "evals.log")
            finish(st, "base_v3", where="colab")
    if args.local_gpu:
        submit_local("base_v3_base", dict(
          module="scripts.eval_v4", priority=3, inputs=["runs/pretrain_v3/ckpt.pt"],
          args=["--ckpt", "{CACHE}/runs/pretrain_v3/ckpt.pt", "--label", "v3_base", "--out",
                "{KD}/v4/evals/local_v3_base.json", "--tasks", "bench", "probes", "loops", "niah",
                "--data-dir", "{VAL5B}"]))
        submit_local("base_v3_final", dict(
          module="scripts.eval_v4", priority=3, inputs=[v3f_rel],
          args=["--ckpt", "{CACHE}/" + v3f_rel, "--label", "v3_final", "--out",
                "{KD}/v4/evals/local_v3_final.json", "--tasks", "tools", "niah",
                "--lengths", "1024,4096,8192,16384", "--niah-per", "6"]))

    # 1. Phase 1: control arm on the local 3060, package arm on the Colab GPU, at the same time
    n1 = max(50, plan["p1"] // TOK_STEP)
    p1_kw = dict(steps=V3_STEP + n1, mix=MIX_P1, sched_start=V3_STEP, eval_every=200)
    if args.local_gpu and not done(st, "p1_ctrl") and not os.path.exists(f"{JOBS}/p1_ctrl.withdrawn"):
        local_train_job("p1_ctrl", seq=4096, inputs=["runs/pretrain_v3/ckpt.pt"],
                        init_from="{CACHE}/runs/pretrain_v3/ckpt.pt",
                        evals=["--tasks", "probes", "loops", "--data-dir", "{VAL5B}", "--r", "2"], **p1_kw)

    def p1_arm_on_colab(arm, arch):
        key = f"p1_{arm}"
        status(f"phase 1 arm {arm} on the Colab GPU: {n1} steps at 4k")
        run = f"{RUNS}/{key}"
        b, a = batch_for(4096, p0, 16)
        train(run, seq=4096, batch=b, accum=a, init_from=V3_BASE, arch=arch, p0=p0, **p1_kw)
        r = evalv4(f"{run}/ckpt.pt", key, ["probes", "loops"], f"--data-dir {VAL5B} --r 2")
        finish(st, key, probes=r["probes"], loops=r["loops"], where="colab")

    if not done(st, "p1_pkg"):
        p1_arm_on_colab("pkg", PACKAGE)
    if not args.local_gpu and not done(st, "p1_ctrl"):
        p1_arm_on_colab("ctrl", "")
    if not done(st, "vision_smoke") and not args.local_gpu:     # informs V4.x only
        status("vision smoke test (informs V4.x)")
        rc, _ = sh(f"{sys.executable} -u -m scripts.vision_smoke --ckpt {RUNS}/p1_pkg/ckpt.pt "
                   f"--out {EV}/vision_smoke.json --data-dir {DATA} --cache {LOCAL}/hf_vision",
                   "vision_smoke.log", check=False)
        finish(st, "vision_smoke", where="colab", rc=rc)
    if not done(st, "vision_smoke"):          # informs V4.x only; on the 3060, nobody waits for it
        submit_local("vision_smoke", dict(
            module="scripts.vision_smoke", priority=6, inputs=["v4/runs/p1_pkg/ckpt.pt"],
            args=["--ckpt", "{CACHE}/v4/runs/p1_pkg/ckpt.pt", "--out", "{KD}/v4/evals/vision_smoke.json",
                  "--data-dir", "{DATA}", "--cache", "C:/kestrel_v4/hf_vision", "--workers", "0"]))
        finish(st, "vision_smoke", where="local")

    def ctrl_ready():
        """Record the local control arm once it is back; True when it is."""
        if done(st, "p1_ctrl"):
            return True
        r = local_result("p1_ctrl")
        if r is None:
            return False
        if r["rc"] != 0:
            raise RuntimeError(f"local p1_ctrl failed: {r['tail'][-800:]}")
        e = local_eval("p1_ctrl")
        finish(st, "p1_ctrl", probes=e["probes"], loops=e["loops"], where="local",
               batch=r.get("batch"), minutes=r.get("minutes"))
        return True

    def gate1():
        if not done(st, "gate1"):
            c, p = st["p1_ctrl"], st["p1_pkg"]
            vc, vp = c["loops"]["R2"], p["loops"]["R2"]
            rules = {"val_within_0.3pct": vp <= vc * 1.003,
                     "probes_not_worse": p["probes"]["mean"] >= c["probes"]["mean"] - 0.01,
                     "R3_beats_R2": p["loops"]["R3"] < p["loops"]["R2"]}
            finish(st, "gate1", adopt_package=all(rules.values()), rules=rules, val_ctrl=vc, val_pkg=vp)
            log("GATE 1", json.dumps(st["gate1"]))
        return "pkg" if st["gate1"]["adopt_package"] else "ctrl"

    if not ctrl_ready() and local_unclaimed_too_long("p1_ctrl") and withdraw_local("p1_ctrl"):
        p1_arm_on_colab("ctrl", "")
    stop_here("phase1")

    def p2_rounds(run, arm, start, n2, kw):
        """Phase 2 in ~1 h rounds; the local 3060 trains a second replica and the weights are averaged
        after every round (Tier 2, scripts/v4_diloco.py). Phase 2's length counts the tokens of both.
        The first round with the 3060 must match the Colab-only weights' validation loss, or shared
        training is switched off and the Colab GPU finishes Phase 2 alone."""
        from scripts.v4_diloco import ColabSide, apply_delta, put_model
        D = ColabSide(f"{V4}/diloco", f"{LOCAL}/diloco_base.pt")
        ck = f"{run}/ckpt.pt"
        ds = st.get("diloco")
        if not ds or ds.get("arm") != arm:
            shutil.rmtree(D.root, ignore_errors=True)
            os.makedirs(D.root, exist_ok=True)
            ds = st["diloco"] = dict(arm=arm, on=not args.no_shared_p2, round=0, local_tokens=0,
                                     round_step=ck_step(ck), rounds=[])
            save_state(st)
            if ds["on"]:
                D.publish(0, ck)
        if ds["on"] and not D.stopped():
            targs = train_args("{LRUNS}/p2_local", steps=start + 20 * n2, data_dir="{DATA}", **{
                k: v for k, v in kw.items() if k in ("seq", "mix", "sched_start", "eval_every")})
            i = targs.index("--out")
            del targs[i:i + 2]
            submit_local(f"p2_local_{arm}", dict(
                module="scripts.v4_diloco", nocap=True, bench=True, seq_key="4096", tok_step=TOK_STEP,
                priority=2, tags=list(PHASE2_TAGS),
                args=["local", "--run", "{LRUNS}/p2_local", "--minutes", str(LOCAL_ROUND_MIN),
                      "--tok-step", str(TOK_STEP), "--", *targs]))
        while True:
            cur = ck_step(ck)
            credited = (cur - start) + ds["local_tokens"] // TOK_STEP
            if credited >= n2:
                break
            n = ds["round"]
            status(f"phase 2 from arm {arm}, round {n}: {credited}/{n2} steps of tokens in "
                   f"({ds['local_tokens'] / 1e9:.2f}B from the 3060)" + ("" if ds["on"] else " [Colab only]"))
            res = train(run, steps=cur + (n2 - credited), max_minutes=ROUND_MIN if ds["on"] else None, **kw)
            if not ds["on"]:
                if res == "done":
                    break
                continue
            after = ck_step(ck)
            meta = D.local_meta(n)
            if meta is None and D.joined(n):
                status(f"phase 2 round {n}: waiting for the 3060's half of the round")
                meta = D.wait_local(n, LOCAL_WAIT_S)
            base, ckd, delta, used = D.combine(n, ck, (after - ds["round_step"]) * TOK_STEP, meta)
            if "local" in used and not ds.get("validated"):
                tmp = f"{LOCAL}/p2_shared_check.pt"
                trial = dict(ckd)
                put_model(trial, apply_delta(base, delta))
                __import__("torch").save(trial, tmp)
                del trial
                solo = evalv4(ck, f"p2_r{n}_colab_only", ["loops"], f"--data-dir {VAL5B} --r 2")["loops"]["R2"]
                both = evalv4(tmp, f"p2_r{n}_shared", ["loops"], f"--data-dir {VAL5B} --r 2")["loops"]["R2"]
                os.remove(tmp)
                ds["check"] = dict(round=n, val_colab_only=solo, val_shared=both, ok=both <= solo * 1.002)
                log("SHARED PHASE 2 CHECK", json.dumps(ds["check"]))
                if not ds["check"]["ok"]:
                    ds["on"] = False
                    D.stop()
                    save_state(st)
                    continue                   # this round keeps the Colab replica's own weights
                ds["validated"] = True
            D.commit(n, base, ckd, delta, used, ck)
            del base, ckd, delta
            ds["round"], ds["round_step"] = n + 1, after
            ds["local_tokens"] += used.get("local", 0)
            ds["rounds"].append(dict(round=n, **used))
            save_state(st)
            log(f"phase 2 round {n} merged: {json.dumps(used)}")
            if res == "done":
                break
        D.stop()

    # 2. Phase 2: knowledge, code, math at 4k (stable LR, continues the adopted arm). If the local
    # control arm is still running, Phase 2 starts speculatively from the package arm so the Colab
    # GPU never idles; if Gate 1 then picks the control arm, that start is discarded and redone.
    if not done(st, "p2"):
        wait_tags(PHASE2_TAGS, "phase 2")
        run = f"{RUNS}/p2"
        start = V3_STEP + n1
        n2 = plan["p2"] // TOK_STEP
        b, a = batch_for(4096, p0, 16)
        p2_kw = dict(seq=4096, batch=b, accum=a, mix=MIX_P2, sched_start=V3_STEP, p0=p0, eval_every=500)
        while True:
            arm = gate1() if ctrl_ready() else "pkg"
            spec = not done(st, "gate1")
            if st.get("p2_from") and st["p2_from"] != arm:
                log(f"Gate 1 picked {arm}; discarding the Phase 2 start from {st['p2_from']}")
                shutil.rmtree(run, ignore_errors=True)
            st["p2_from"] = arm
            save_state(st)
            fork_run(f"{RUNS}/p1_{arm}", run)
            if spec:
                # until the local control arm reports, Phase 2 runs speculatively from the package arm;
                # once it reports, the trainer checkpoints and stops, and the loop re-decides the arm
                status(f"phase 2: {n2} steps ({n2 * TOK_STEP / 1e9:.2f}B tokens) at 4k from arm {arm} "
                       "(speculative: local control arm still running)")
                if train(run, steps=start + n2, poll=ctrl_ready, **p2_kw) == "stopped":
                    continue
                while not ctrl_ready():
                    status("phase 2 done; waiting for the local Phase 1 control arm (Gate 1)")
                    time.sleep(120)
                if gate1() != arm:
                    continue
                break
            p2_rounds(run, arm, start, n2, p2_kw)
            break
        shutil.copy(f"{run}/ckpt.pt", f"{RUNS}/p2_predecay.pt")      # V4.x continues from here
        r = evalv4(f"{run}/ckpt.pt", "v4_p2", ["probes", "loops"], f"--data-dir {VAL5B} --r 2")
        finish(st, "p2", steps=n2, probes=r["probes"], loops=r["loops"])
    stop_here("phase2")

    # 3. Phase 3: long context. A/B of the position scheme at 8k, then 16k and 32k.
    wait_tags(PHASE3_TAGS, "phase 3")
    p2_end = ck_step(f"{RUNS}/p2/ckpt.pt")
    nab = max(40, plan["ab"] // TOK_STEP)
    arms3 = {"nope": "attn_pos=nope,attn_logscale=1,attn_logscale_floor=4096,context_length=8192",
             "rope": "attn_pos=rope,rope_theta=1000000,rope_scale=1,context_length=8192"}
    # the RoPE arm runs on the local 3060 while the Colab GPU trains the NoPE arm
    rope_kw = dict(steps=p2_end + nab, mix=MIX_P3, arch=arms3["rope"], sched_start=p2_end, warmup=20,
                   eval_every=10_000)
    if args.local_gpu and not done(st, "p3ab_rope") and not os.path.exists(f"{JOBS}/p3ab_rope.withdrawn"):
        local_train_job("p3ab_rope", seq=8192, inputs=["v4/runs/p2/ckpt.pt"],
                        tags=[t for t in PHASE2_TAGS + PHASE3_TAGS if t in MIX_P3],
                        init_from="{CACHE}/v4/runs/p2/ckpt.pt",
                        evals=["--tasks", "niah", "loops", "--data-dir", "{VAL5B}", "--r", "2",
                               "--lengths", "4096,8192,16384", "--niah-per", "8"], **rope_kw)

    def rope_ready():
        if done(st, "p3ab_rope"):
            return True
        r = local_result("p3ab_rope")
        if r is None:
            return False
        if r["rc"] != 0:
            raise RuntimeError(f"local p3ab_rope failed: {r['tail'][-800:]}")
        e = local_eval("p3ab_rope")
        nm = sum(e["niah"][k][L] or 0 for k in ("passkey", "kv") for L in ("8192", "16384")) / 4
        finish(st, "p3ab_rope", niah_mean_8k_16k=round(nm, 3), val_r2=e["loops"]["R2"], niah=e["niah"],
               where="local")
        return True

    for a3, arch in arms3.items():
        key = f"p3ab_{a3}"
        if a3 == "rope" and args.local_gpu and not done(st, key):
            while not rope_ready():
                if local_unclaimed_too_long(key) and withdraw_local(key):
                    break                       # no local worker: run it here
                status("waiting for the local RoPE arm (Phase 3 A/B)")
                time.sleep(120)
        if not done(st, key):
            status(f"phase 3 A/B arm {a3}: {nab} steps at 8k")
            run = f"{RUNS}/{key}"
            b, ac = batch_for(8192, p0, 8)
            train(run, steps=p2_end + nab, seq=8192, batch=b, accum=ac, mix=MIX_P3,
                  init_from=f"{RUNS}/p2/ckpt.pt", arch=arch, sched_start=p2_end, warmup=20, p0=p0,
                  eval_every=10_000)
            r = evalv4(f"{run}/ckpt.pt", key, ["niah", "loops"],
                       f"--data-dir {VAL5B} --r 2 --lengths 4096,8192,16384 --niah-per 8")
            nm = sum(r["niah"][k][L] or 0 for k in ("passkey", "kv") for L in ("8192", "16384")) / 4
            finish(st, key, niah_mean_8k_16k=round(nm, 3), val_r2=r["loops"]["R2"], niah=r["niah"])
    if not done(st, "gate3ab"):
        n, r = st["p3ab_nope"], st["p3ab_rope"]
        if abs(n["niah_mean_8k_16k"] - r["niah_mean_8k_16k"]) > 0.05:
            win = "nope" if n["niah_mean_8k_16k"] > r["niah_mean_8k_16k"] else "rope"
        else:
            win = "nope" if n["val_r2"] <= r["val_r2"] else "rope"
        finish(st, "gate3ab", winner=win)
        log("GATE 3 A/B", json.dumps(st["gate3ab"]))
    win = st["gate3ab"]["winner"]
    stop_here("ab")

    if not done(st, "p16"):
        run = f"{RUNS}/p3_16k"
        fork_run(f"{RUNS}/p3ab_{win}", run)
        s0 = ck_step(f"{RUNS}/p3ab_{win}/ckpt.pt")
        n16 = plan["p16"] // TOK_STEP
        status(f"phase 3 16k: {n16} steps")
        b, a = batch_for(16384, p0, 4)
        train(run, steps=s0 + n16, seq=16384, batch=b, accum=a, mix=MIX_P3, arch="context_length=16384",
              sched_start=p2_end, p0=p0, eval_every=10_000)
        finish(st, "p16", steps=n16)
    if not done(st, "p32"):
        run = f"{RUNS}/p3_32k"
        fork_run(f"{RUNS}/p3_16k", run)
        s0 = ck_step(f"{RUNS}/p3_16k/ckpt.pt")
        n32 = plan["p32"] // TOK_STEP
        status(f"phase 3 32k: {n32} steps")
        b, a = batch_for(32768, p0, 2)
        train(run, steps=s0 + n32, seq=32768, batch=b, accum=a, mix=MIX_P3, arch="context_length=32768",
              sched_start=p2_end, p0=p0, eval_every=10_000)
        r = evalv4(f"{run}/ckpt.pt", "v4_p3", ["niah", "loops"], f"--data-dir {VAL5B} --r 2")
        finish(st, "p32", steps=n32, niah=r["niah"], val_r2=r["loops"]["R2"])
    stop_here("phase3")

    # 4. decay (with instruction-format data), SFT, Roost, evals, export
    while not os.path.exists(f"{DSV4}/sft/manifest.json"):
        status("waiting for the SFT set")
        time.sleep(120)
    os.makedirs(f"{LOCAL}/sft_local", exist_ok=True)
    for f in glob.glob(f"{DSV4}/sft/*"):
        out = f"{LOCAL}/sft_local/{os.path.basename(f)}"
        if not os.path.exists(out):
            shutil.copy(f, out)
    if not os.path.lexists(f"{DATA}/train_sftmix_000.bin"):
        os.symlink(f"{LOCAL}/sft_local/train_tokens.bin", f"{DATA}/train_sftmix_000.bin")
    if not done(st, "p4"):
        run = f"{RUNS}/p4_decay"
        fork_run(f"{RUNS}/p3_32k", run)
        s0 = ck_step(f"{RUNS}/p3_32k/ckpt.pt")
        n4 = max(60, plan["p4"] // TOK_STEP)
        status(f"phase 4 decay: {n4} steps at 16k")
        b, a = batch_for(16384, p0, 4)
        train(run, steps=s0 + n4, seq=16384, batch=b, accum=a, mix=MIX_P4, sched_start=s0, warmup=1,
              decay_frac=1.0, p0=p0, eval_every=10_000)
        finish(st, "p4", steps=n4)
    if not done(st, "sft"):
        run = f"{RUNS}/sft_v4"
        m = json.load(open(f"{LOCAL}/sft_local/manifest.json"))
        s0 = ck_step(f"{RUNS}/p4_decay/ckpt.pt")
        n = max(50, round(2 * m["tokens"]["train"] / TOK_STEP))
        status(f"SFT: {n} steps (2 epochs of {m['tokens']['train'] / 1e6:.1f}M tokens) at 16k")
        b, a = batch_for(16384, p0, 4)
        train(run, steps=s0 + n, seq=16384, batch=b, accum=a, sft_dir=f"{LOCAL}/sft_local",
              init_from=f"{RUNS}/p4_decay/ckpt.pt", sched_start=s0, warmup=15, decay_frac=0.5,
              muon=0.004, adamw=0.0006, p0=p0, eval_every=50)
        finish(st, "sft", steps=n)
    # 5. context gate, Roost, final evals, export: scripts/v4_finish.py (pulled fresh)
    git_pull()
    sh(f"{sys.executable} -u -m scripts.v4_finish", "finish.log")
    status("V4_PIPELINE_DONE")
    for p in procs:
        p.poll()


if __name__ == "__main__":
    main()
