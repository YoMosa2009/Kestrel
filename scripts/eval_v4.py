"""V4 eval suite (docs/14 §7). One checkpoint in, one JSON record out (merged into --out under
--label), so V3 and every V4 phase sit side by side in one file.

    python -m scripts.eval_v4 --ckpt X --label v3 --out evals/v4_suite.json --tasks bench niah loops
    tasks: bench   HellaSwag, ARC-Easy, ARC-Challenge, Winogrande, OpenBookQA (acc / acc_norm)
           niah    passkey / key-value / multi-key / variable tracking at 1k-32k (teacher-forced
                   exact match of the answer, PG19 validation books as filler)
           probes  short synthetic probes: in-context key-value recall, copy, two-hop
           loops   val loss at R = 1..r_max on --data-dir val shards
           tools   When2Call multiple choice; BFCL v3 simple + parallel (AST-style match)

Everything here is inference and runs on Colab.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import time

import numpy as np
import torch
import torch.nn.functional as F

from kestrel.generate import load
from kestrel.tools import BASE_SYSTEM, open_assistant, parse_calls, tools_system

HF = "hf://datasets/"


def _ds(path, split="train"):
    from datasets import load_dataset
    return load_dataset("parquet", data_files=HF + path, split=split)


def _amp(device):
    return (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda"
            else torch.autocast("cpu", enabled=False))


@torch.no_grad()
def score_options(model, ctx_ids, opt_ids_list, r, device):
    """Sum log p(option | context) for each option, batched (right-padded)."""
    seqs = [ctx_ids + o for o in opt_ids_list]
    T = max(map(len, seqs))
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(device)
    with _amp(device):
        logits, _ = model(x, n_loops=r)
    lp = F.log_softmax(logits.float(), -1)
    out = []
    for i, o in enumerate(opt_ids_list):
        a = len(ctx_ids)
        tgt = torch.tensor(o, device=device)
        out.append(lp[i, a - 1:a - 1 + len(o)].gather(-1, tgt[:, None]).sum().item())
    return out


# ------------------------------------------------------------------ benchmarks

def _hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def bench(model, tok, r, device, limit):
    res = {}

    def run(name, items):
        acc = accn = n = 0
        for ctx, opts, gold in items[:limit] if limit else items:
            c = tok.encode(ctx).ids
            o = [tok.encode(x).ids for x in opts]
            s = score_options(model, c, o, r, device)
            sn = [v / max(1, len(t)) for v, t in zip(s, opts)]
            acc += int(np.argmax(s) == gold)
            accn += int(np.argmax(sn) == gold)
            n += 1
        res[name] = dict(acc=round(acc / n, 4), acc_norm=round(accn / n, 4), n=n)
        print(f"  {name:14s} acc {acc / n:.4f} | acc_norm {accn / n:.4f} | n {n}", flush=True)

    hs = _ds("Rowan/hellaswag/data/validation-00000-of-00001.parquet")
    run("hellaswag", [(_hs_pre(e["activity_label"] + ": " + e["ctx_a"] + " " + e["ctx_b"].capitalize()),
                       [" " + _hs_pre(x) for x in e["endings"]], int(e["label"])) for e in hs])
    for cfgname, nm in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        d = _ds(f"allenai/ai2_arc/{cfgname}/test-00000-of-00001.parquet")
        items = []
        for e in d:
            labels = list(e["choices"]["label"])
            if e["answerKey"] not in labels:
                continue
            items.append((f"Question: {e['question']}\nAnswer:", [" " + t for t in e["choices"]["text"]],
                          labels.index(e["answerKey"])))
        run(nm, items)
    ob = _ds("allenai/openbookqa/main/test-00000-of-00001.parquet")
    run("openbookqa", [(e["question_stem"], [" " + t for t in e["choices"]["text"]],
                        list(e["choices"]["label"]).index(e["answerKey"])) for e in ob])
    # Winogrande: partial scoring - the option fills the blank, score the shared suffix
    wg = _ds("allenai/winogrande/winogrande_xl/validation-00000-of-00001.parquet")
    acc = n = 0
    for e in (list(wg)[:limit] if limit else wg):
        i = e["sentence"].index("_")
        suffix = " " + e["sentence"][i + 1:].strip()
        sc = []
        for opt in (e["option1"], e["option2"]):
            ctx = tok.encode(e["sentence"][:i] + opt).ids
            sc.append(score_options(model, ctx, [tok.encode(suffix).ids], r, device)[0])
        acc += int(int(np.argmax(sc)) + 1 == int(e["answer"]))
        n += 1
    res["winogrande"] = dict(acc=round(acc / n, 4), n=n)
    print(f"  winogrande     acc {acc / n:.4f} | n {n}", flush=True)
    res["mean_acc_norm"] = round(float(np.mean([res[k].get("acc_norm", res[k]["acc"])
                                                for k in ("hellaswag", "arc_easy", "arc_challenge",
                                                          "openbookqa", "winogrande")])), 4)
    return res


# ------------------------------------------------------------------ long context

_W = "apple river stone cloud maple ember violet copper harbor lantern meadow falcon".split()


def _filler(tok, n_tokens):
    ids = []
    for e in _ds("emozilla/pg19/data/validation-00000-of-00001-0f92e2337f79aeac.parquet"):
        ids += tok.encode(e["text"]).ids
        if len(ids) >= n_tokens:
            break
    return ids


def niah_case(tok, filler, L, depth, kind, rng):
    """(context ids, answer ids). Phrasings differ from the training generator on purpose."""
    if kind == "passkey":
        v = str(rng.randint(100000, 999999))
        needles = [f" The special magic number is {v}. "]
        q = "\n\nWhat is the special magic number mentioned in the text? The special magic number is"
        ans = " " + v + "."
    elif kind in ("kv", "multikv"):
        n = 1 if kind == "kv" else 8
        keys = ["".join(rng.choice(string.ascii_lowercase) for _ in range(6)) for _ in range(n)]
        vals = [str(rng.randint(1000, 9999)) for _ in range(n)]
        needles = [f" The code for {k} is {v}. " for k, v in zip(keys, vals)]
        j = rng.randrange(n)
        q = f"\n\nWhat is the code for {keys[j]}? The code for {keys[j]} is"
        ans = " " + vals[j] + "."
    else:  # vars
        names = rng.sample(list("ABCDEFGHJK"), 4)
        v = rng.randint(1000, 9999)
        needles = [f" Let {names[0]} be {v}. "] + [f" Let {names[i]} equal {names[i-1]}. " for i in range(1, 4)]
        q = f"\n\nWhat is the value of {names[-1]}? The value of {names[-1]} is"
        ans = f" {v}."
    q_ids, a_ids = tok.encode(q).ids, tok.encode(ans).ids
    n_ids = [tok.encode(s).ids for s in needles]
    budget = L - len(q_ids) - sum(map(len, n_ids)) - len(a_ids)
    off = rng.randint(0, len(filler) - budget - 1)
    fill = filler[off:off + budget]
    if kind in ("passkey", "kv"):
        cuts = [int(depth * len(fill))]
    else:
        cuts = sorted(rng.randint(0, len(fill)) for _ in n_ids)
    ctx, prev = [], 0
    for c, ni in zip(cuts, n_ids):
        ctx += fill[prev:c] + ni
        prev = c
    ctx += fill[prev:] + q_ids
    return ctx, a_ids


@torch.no_grad()
def answer_correct(model, ctx, ans, r, device):
    x = torch.tensor([ctx + ans[:-1]], device=device)
    with _amp(device):
        logits, _ = model(x, n_loops=r)
    pred = logits[0, len(ctx) - 1:].argmax(-1).tolist()
    return pred == ans


def niah(model, tok, r, device, lengths, per=10, kinds=("passkey", "kv", "multikv", "vars")):
    filler = _filler(tok, max(lengths) * 3)
    rng = random.Random(7)
    res = {}
    for kind in kinds:
        res[kind] = {}
        for L in lengths:
            ok = 0
            for i in range(per):
                ctx, ans = niah_case(tok, filler, L, (i + 0.5) / per, kind, rng)
                try:
                    ok += int(answer_correct(model, ctx, ans, r, device))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    ok = -1
                    break
            res[kind][str(L)] = round(ok / per, 3) if ok >= 0 else None
        print(f"  {kind:8s} " + " ".join(f"{L // 1024}k:{res[kind][str(L)]}" for L in lengths), flush=True)
    return res


# ------------------------------------------------------------------ probes

def probes(model, tok, r, device, n=40):
    """Short synthetic probes (Phase 1 arm comparison). Token-level answer accuracy."""
    rng = random.Random(11)
    out = {}

    def tf_acc(ctx, ans):
        x = torch.tensor([ctx + ans[:-1]], device=device)
        with torch.no_grad(), _amp(device):
            lg, _ = model(x, n_loops=r)
        pred = lg[0, len(ctx) - 1:].argmax(-1).tolist()
        return sum(int(p == a) for p, a in zip(pred, ans)) / len(ans)

    # in-context key-value recall (MQAR-like): 24 pairs, ask 4
    s = []
    for _ in range(n):
        keys = ["".join(rng.choice(string.ascii_lowercase) for _ in range(5)) for _ in range(24)]
        vals = [rng.choice(_W) + str(rng.randint(10, 99)) for _ in keys]
        text = " ".join(f"{k}: {v}." for k, v in zip(keys, vals))
        for j in rng.sample(range(24), 4):
            s.append(tf_acc(tok.encode(text + f"\n{keys[j]}:").ids, tok.encode(f" {vals[j]}.").ids))
    out["kv_recall"] = round(float(np.mean(s)), 4)
    # copy a random word sequence
    s = []
    for _ in range(n):
        seq = " ".join(rng.choice(_W + ["blue", "green", "seven", "nine", "table", "glass"])
                       for _ in range(40))
        s.append(tf_acc(tok.encode(f"Repeat the text exactly.\nText: {seq}\nCopy:").ids,
                        tok.encode(" " + seq).ids))
    out["copy"] = round(float(np.mean(s)), 4)
    # two-hop over nonsense entities
    s = []
    nouns = ["zorp", "blim", "tavex", "quil", "morn", "frell", "glim", "dax"]
    colors = ["red", "blue", "green", "yellow", "purple", "orange"]
    for _ in range(n):
        a, b = rng.sample(nouns, 2)
        c = rng.choice(colors)
        ctx = tok.encode(f"Every {a} is a {b}. Every {b} is {c}. So every {a} is").ids
        s.append(tf_acc(ctx, tok.encode(f" {c}.").ids))
    out["two_hop"] = round(float(np.mean(s)), 4)
    out["mean"] = round(float(np.mean([out["kv_recall"], out["copy"], out["two_hop"]])), 4)
    print(f"  probes {out}", flush=True)
    return out


# ------------------------------------------------------------------ loops

@torch.no_grad()
def loops(model, cfg, data_dir, seq, device, iters=6):
    from kestrel.data import make_domain_val_loaders
    vl = make_domain_val_loaders(data_dir, seq, 4, device)
    batches = {t: [l.get_batch() for _ in range(iters)] for t, l in vl.items()}
    out = {}
    for r in range(1, cfg.r_max + 1):
        per = {}
        for t, bs in batches.items():
            with _amp(device):
                per[t] = float(np.mean([model(x, targets=y, n_loops=r)[1].item() for x, y in bs]))
        out[f"R{r}"] = round(float(np.mean(list(per.values()))), 4)
    print(f"  loop sweep {out}", flush=True)
    return out


# ------------------------------------------------------------------ tools

def _jsonl(url):
    import urllib.request
    with urllib.request.urlopen(url) as f:
        return [json.loads(l) for l in f.read().decode().splitlines() if l.strip()]


def _json_rows(url):
    import urllib.request
    with urllib.request.urlopen(url) as f:
        return [json.loads(l) for l in f.read().decode().splitlines() if l.strip()]


@torch.no_grad()
def greedy(model, ids, r, device, max_new=160, stop="</tool_call>", tok=None, eot=0):
    x = torch.tensor([ids], device=device)
    out = []
    for _ in range(max_new):
        with _amp(device):
            lg, _ = model(x, n_loops=r)
        nxt = int(lg[0, -1].argmax())
        if nxt == eot:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
        if tok is not None and len(out) % 8 == 0 and "\n\nUser:" in tok.decode(out):
            break
    return tok.decode(out) if tok is not None else out


def _match_value(v, allowed):
    def norm(a):
        if isinstance(a, str):
            return a.strip().lower()
        if isinstance(a, float) and a.is_integer():
            return int(a)
        return a
    return any(norm(v) == norm(a) or (isinstance(a, (int, float)) and isinstance(v, (int, float))
                                     and math.isclose(float(a), float(v), rel_tol=1e-6))
               for a in allowed)


def bfcl_correct(calls, truth):
    """truth: [{fname: {param: [allowed values]}}]; order-free for parallel."""
    if len(calls) != len(truth):
        return False
    left = list(truth)
    for name, args in calls:
        hit = None
        for t in left:
            (fn, params), = t.items()
            if fn != name:
                continue
            ok = all(k in params for k in args)
            for p, allowed in params.items():
                if p in args:
                    ok = ok and _match_value(args[p], allowed)
                elif "" not in allowed:
                    ok = False
            if ok:
                hit = t
                break
        if hit is None:
            return False
        left.remove(hit)
    return True


def tools_eval(model, tok, r, device, limit):
    eot = tok.token_to_id("<|endoftext|>")
    res = {}
    base = "https://huggingface.co/datasets/"
    # When2Call MCQ: which of 4 behaviours does the model find most likely?
    rows = _jsonl(base + "nvidia/When2Call/resolve/main/test/when2call_test_mcq.jsonl")
    random.Random(3).shuffle(rows)
    rows = rows[:limit or 600]
    ok = 0
    by = {}
    for e in rows:
        sysmsg = tools_system(e["tools"]) if e["tools"] else BASE_SYSTEM
        ctx = open_assistant(tok, [("System", sysmsg), ("User", e["question"])])
        keys = ["direct", "tool_call", "request_for_info", "cannot_answer"]
        opts = []
        for k in keys:
            a = e["answers"][k]
            if k == "tool_call":
                try:
                    j = json.loads(a)
                    a = f"<tool_call>{json.dumps(j, ensure_ascii=False)}</tool_call>"
                except Exception:
                    pass
            opts.append(tok.encode(a).ids + [eot])
        if len(ctx) + max(map(len, opts)) > 8000:
            continue
        s = score_options(model, ctx, opts, r, device)
        s = [v / len(o) for v, o in zip(s, opts)]
        pick = keys[int(np.argmax(s))]
        ok += int(pick == e["correct_answer"])
        by.setdefault(e["correct_answer"], [0, 0])
        by[e["correct_answer"]][0] += int(pick == e["correct_answer"])
        by[e["correct_answer"]][1] += 1
    res["when2call_mcq"] = dict(acc=round(ok / max(1, sum(v[1] for v in by.values())), 4),
                                by_class={k: round(a / b, 3) for k, (a, b) in by.items()})
    print(f"  when2call {res['when2call_mcq']}", flush=True)
    # BFCL v3 simple + parallel: generate, parse, match
    bf = base + "gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
    for cat in ("simple", "parallel"):
        qs = _json_rows(bf + f"BFCL_v3_{cat}.json")
        ans = {a["id"]: a["ground_truth"] for a in _json_rows(bf + f"possible_answer/BFCL_v3_{cat}.json")}
        qs = qs[:limit or (200 if cat == "simple" else 100)]
        ok = valid = 0
        for q in qs:
            user = q["question"][0][-1]["content"]
            ctx = open_assistant(tok, [("System", tools_system(q["function"])), ("User", user)])
            out = greedy(model, ctx, r, device, max_new=120 if cat == "simple" else 220,
                         tok=tok, eot=eot)
            calls = parse_calls(out)
            valid += int(bool(calls))
            ok += int(bfcl_correct(calls, ans[q["id"]]))
        res[f"bfcl_{cat}"] = dict(acc=round(ok / len(qs), 4), valid_call=round(valid / len(qs), 4),
                                  n=len(qs))
        print(f"  bfcl_{cat} {res[f'bfcl_{cat}']}", flush=True)
    return res


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/kestrel-bpe.json")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["bench", "niah", "loops"])
    ap.add_argument("--r", type=int, default=None, help="loop count (default: cfg.r_default)")
    ap.add_argument("--data-dir", default=None, help="val shards for 'loops'")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--lengths", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--niah-per", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="cap items per benchmark (0 = all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, tok, cfg, seen = load(args.ckpt, args.tokenizer, device)
    r = args.r or cfg.r_default
    print(f"== {args.label} | {seen / 1e9:.2f}B tokens | R={r} | ctx {cfg.max_context} ==", flush=True)
    rec = {"label": args.label, "ckpt": args.ckpt, "tokens_seen": seen, "r": r,
           "time": time.strftime("%Y-%m-%d %H:%M")}
    t0 = time.time()
    if "bench" in args.tasks:
        rec["bench"] = bench(model, tok, r, device, args.limit)
    if "probes" in args.tasks:
        rec["probes"] = probes(model, tok, r, device)
    if "loops" in args.tasks and args.data_dir:
        rec["loops"] = loops(model, cfg, args.data_dir, args.seq, device)
    if "niah" in args.tasks:
        rec["niah"] = niah(model, tok, r, device, [int(x) for x in args.lengths.split(",")],
                           args.niah_per)
    if "tools" in args.tasks:
        rec["tools"] = tools_eval(model, tok, r, device, args.limit)
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    allr = json.load(open(args.out)) if os.path.exists(args.out) else {}
    allr.setdefault(args.label, {}).update(rec)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(allr, open(args.out + ".tmp", "w"), indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(f"EVAL_DONE {args.label} -> {args.out} ({rec['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
