"""Shared Phase 2 (Tier 2): the Colab GPU and the local 3060 train Phase 2 together.

Periodic weight averaging (local SGD; DiLoCo, Douillard et al. 2023, arXiv 2311.08105, with outer
learning rate 1 and no outer momentum). Each round both replicas start from the same weights
base_n, train on different data streams (different loader seeds) for about an hour with their own
optimizer state, and the Colab side merges:
    base_{n+1} = base_n + bf16( sum_k w_k * (theta_k - base_n) ),   w_k = tokens_k / sum(tokens)
Only bf16 deltas (~315 MB) cross Drive each round; both replicas add the identical bf16 delta to the
identical fp32 base, so they hold bit-identical weights after every merge. Phase 2 runs at a
constant learning rate (WSD stable phase), so the replicas' step counters need not agree.

Drive layout (Kestrel/v4/diloco/):
    base_latest.pt / .json   the Colab checkpoint after the last merge (+ round): joining point
    joined.json              written by the local side when it starts a round
    local_<n>.pt / .json     local bf16 delta for round n + its tokens
    merged_<n>.pt / .json    bf16 delta base_n -> base_{n+1} (+ which replicas were used)
    stop                     end of Phase 2 (or shared training switched off)

    python -m scripts.v4_diloco local --minutes 52 -- <kestrel.train args without --out>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch


def fp32_model(sd):
    return {k: v.float() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()}


def make_delta(theta, base):
    return {k: (theta[k].float() - base[k]).to(torch.bfloat16) for k in base}


def apply_delta(base, delta):
    return {k: base[k] + delta[k].float() for k in base}


def put_model(ck, weights):
    ck["model"] = {k: weights[k].to(v.dtype) if k in weights else v for k, v in ck["model"].items()}


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------ Colab side (used by v4_pipeline)

class ColabSide:
    """root: the shared Drive folder; local_base: fp32 base_n on the runtime's own disk."""

    def __init__(self, root, local_base):
        self.root, self.local_base = root, local_base
        os.makedirs(root, exist_ok=True)

    def stop(self):
        open(f"{self.root}/stop", "w").write(now())

    def stopped(self):
        return os.path.exists(f"{self.root}/stop")

    def round(self):
        p = f"{self.root}/base_latest.json"
        return json.load(open(p))["round"] if os.path.exists(p) else None

    def _share(self, ck_path, n):
        tmp = f"{self.root}/base_latest.pt.tmp"
        shutil.copyfile(ck_path, tmp)
        os.replace(tmp, f"{self.root}/base_latest.pt")
        json_atomic({"round": n, "at": now(), "t": time.time()}, f"{self.root}/base_latest.json")

    def publish(self, n, ck_path):
        """base_n = the weights in ck_path (the start of shared training)."""
        save_atomic(fp32_model(load(ck_path)["model"]), self.local_base)
        self._share(ck_path, n)

    def base(self):
        if not os.path.exists(self.local_base):          # a new runtime: rebuild from Drive
            save_atomic(fp32_model(load(f"{self.root}/base_latest.pt")["model"]), self.local_base)
        return load(self.local_base)

    def joined(self, n):
        p = f"{self.root}/joined.json"
        try:
            return json.load(open(p)).get("round") == n
        except (OSError, ValueError):
            return False

    def local_meta(self, n):
        m, d = f"{self.root}/local_{n}.json", f"{self.root}/local_{n}.pt"
        return json.load(open(m)) if os.path.exists(m) and os.path.exists(d) else None

    def wait_local(self, n, timeout_s):
        t = time.time()
        while True:
            meta = self.local_meta(n)
            if meta or time.time() - t > timeout_s:
                return meta
            time.sleep(20)

    def combine(self, n, ck_path, colab_tokens, meta):
        """The round-n delta from the Colab replica (and the local one, if it reported)."""
        base = self.base()
        ck = load(ck_path)
        d_colab = {k: ck["model"][k].float() - base[k] for k in base}
        used = {"colab": int(colab_tokens)}
        if meta and meta.get("tokens", 0) > 0:
            d_local = load(f"{self.root}/local_{n}.pt")
            w = colab_tokens / (colab_tokens + meta["tokens"])
            delta = {k: (w * d_colab[k] + (1 - w) * d_local[k].float()).to(torch.bfloat16) for k in base}
            used["local"] = int(meta["tokens"])
        else:
            delta = {k: v.to(torch.bfloat16) for k, v in d_colab.items()}
        return base, ck, delta, used

    def commit(self, n, base, ck, delta, used, ck_path):
        """Write base_{n+1} into the Colab checkpoint (its optimizer state stays) and post the delta."""
        merged = apply_delta(base, delta)
        put_model(ck, merged)
        save_atomic(ck, ck_path)
        save_atomic(delta, f"{self.root}/merged_{n}.pt")
        json_atomic({"round": n, "used": used, "at": now()}, f"{self.root}/merged_{n}.json")
        save_atomic(merged, self.local_base)
        self._share(ck_path, n + 1)
        for k in range(n - 1):                                   # keep Drive small
            for f in (f"local_{k}.pt", f"merged_{k}.pt"):
                if os.path.exists(f"{self.root}/{f}"):
                    os.remove(f"{self.root}/{f}")
        return merged


# ------------------------------------------------------------------ local side

FRESH_S = 10 * 60        # the 3060 starts a round only on a base published this recently


def local_main(a):
    root = f"{a.drive}/v4/diloco"
    run = a.run
    os.makedirs(run, exist_ok=True)
    ck_path = f"{run}/ckpt.pt"

    def stopped():
        return os.path.exists(f"{root}/stop")

    def info():
        try:
            return json.load(open(f"{root}/base_latest.json"))
        except (OSError, ValueError):
            return None

    def latest():
        i = info()
        return i["round"] if i else None

    def join():
        """Wait for a freshly published base (a round that just started), then take it."""
        while not stopped():
            i = info()
            if i and time.time() - i["t"] < FRESH_S:
                src = load(f"{root}/base_latest.pt")
                if latest() == i["round"]:                    # the file did not change under us
                    if not os.path.exists(ck_path):           # first join: take the optimizer state
                        src["loader"], src["torch_rng"] = None, None
                        save_atomic(src, ck_path)
                    print(f"[diloco] joined at round {i['round']}", flush=True)
                    return i["round"], fp32_model(src["model"])
            time.sleep(20)
        return None, None

    n, base = None, None
    while not stopped():
        if base is None:
            n, base = join()
            if base is None:
                break
        ck = load(ck_path)
        put_model(ck, base)
        step0 = ck["step"]
        save_atomic(ck, ck_path)
        del ck
        json_atomic({"round": n, "at": now(), "t": time.time()}, f"{root}/joined.json")
        ctl = f"{run}/control.json"
        if os.path.exists(ctl):
            os.remove(ctl)
        cmd = [sys.executable, "-u", "-m", "kestrel.vramcap", "kestrel.train", *a.train_args,
               "--out", run, "--max-minutes", str(a.minutes), "--seed", str(a.seed + n)]
        print("[diloco] $", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"[diloco] local training failed rc={rc}")
        if stopped():
            break
        ck = load(ck_path)
        steps = ck["step"] - step0
        if latest() == n:                       # the Colab side has not moved on without us
            save_atomic(make_delta(ck["model"], base), f"{root}/local_{n}.pt")
            json_atomic({"round": n, "steps": steps, "tokens": steps * a.tok_step, "at": now(),
                         "t": time.time()}, f"{root}/local_{n}.json")
            print(f"[diloco] round {n}: {steps} steps uploaded; waiting for the merge", flush=True)
        del ck
        while latest() == n and not stopped():
            time.sleep(15)
        if stopped():
            break
        m, t = latest(), time.time()
        while m == n + 1 and not os.path.exists(f"{root}/merged_{n}.pt") and time.time() - t < 300:
            time.sleep(10)                      # Drive may sync the .json before the .pt
        if m == n + 1 and os.path.exists(f"{root}/merged_{n}.pt"):
            base = apply_delta(base, load(f"{root}/merged_{n}.pt"))
            n = m
            print(f"[diloco] merged; now at round {n}", flush=True)
        else:
            print(f"[diloco] fell behind (round {m}); re-joining at the next round", flush=True)
            base = None
    print("[diloco] stop flag: shared Phase 2 finished", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("local")
    lo.add_argument("--drive", default=os.environ.get("KESTREL_DRIVE", "I:/My Drive/Kestrel"))
    lo.add_argument("--run", default="C:/kestrel_v4/runs/p2_local")
    lo.add_argument("--minutes", type=float, default=52)
    lo.add_argument("--seed", type=int, default=4242)
    lo.add_argument("--tok-step", type=int, default=196608)
    lo.add_argument("train_args", nargs=argparse.REMAINDER,
                    help="after --: kestrel.train args (batch/accum/data/mix), without --out")
    a = ap.parse_args()
    if a.train_args and a.train_args[0] == "--":
        a.train_args = a.train_args[1:]
    local_main(a)


if __name__ == "__main__":
    main()
