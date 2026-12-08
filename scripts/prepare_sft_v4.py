"""Build the V4 SFT set (docs/14 §4.4): V3's mix and fixes, plus

  * every tool-calling source converted to the ONE format in kestrel/tools.py
    (Hermes function-calling, Glaive v2, ToolACE), tool results in Tool turns, never scored;
  * When2Call abstention rows (tools offered, none fits: answer or ask for what is missing);
  * Python-tool traces: the assistant writes code, calls the `python` tool, reads the real
    output (computed here by running the generated code) and answers from it;
  * long-context Q&A: a question about a fact buried in 2k-14k tokens of book text, so the
    chat model keeps the long-context skill from Phase 3.

V3's refusal slice (6%), contrast questions (3%), greetings, recovery chains, identity and
code/inst sources are unchanged. Chat template and loss mask as V3.

    python -m scripts.prepare_sft_v4 --examples 30000 --seq 16384 --out /content/sft_v4
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import time

import numpy as np
from tokenizers import Tokenizer

import scripts.prepare_sft_v3 as v3
from kestrel.tools import call_text, result_text, tools_system
from scripts.prepare_sft import render

V4_SYSTEM = v3.V3_SYSTEM


# ------------------------------------------------------------------ tool adapters

def _lit(s):
    for f in (json.loads, ast.literal_eval):
        try:
            return f(s)
        except Exception:
            pass
    return None


def _norm_tool(t):
    if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
        return t["function"]
    return t


_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_RESP_BLOCK = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def a_hermes4(row):
    conv = row.get("conversations")
    if not isinstance(conv, list) or not conv:
        return []
    sys0 = next((m["value"] for m in conv if m.get("from") == "system"), "")
    # the prompt's prose says "within <tools> </tools> XML tags" first: take the longest block
    blocks = re.findall(r"<tools>\s*(.*?)\s*</tools>", sys0, re.S)
    tools = _lit(max(blocks, key=len)) if blocks else None
    if not isinstance(tools, list) and row.get("tools"):
        tools = row["tools"] if isinstance(row["tools"], list) else _lit(row["tools"])
    if not isinstance(tools, list):
        return []
    turns = [("System", tools_system([_norm_tool(t) for t in tools], V4_SYSTEM))]
    for msg in conv:
        role, val = msg.get("from"), (msg.get("value") or "").strip()
        if role == "human":
            turns.append(("User", val))
        elif role == "gpt":
            calls = []
            for blk in _CALL_BLOCK.findall(val):
                obj = _lit(blk)
                if not isinstance(obj, dict) or "name" not in obj:
                    return []
                calls.append((obj["name"], obj.get("arguments") or {}))
            text = _CALL_BLOCK.sub("", val).strip()
            turns.append(("Assistant", call_text(calls) if calls else text))
        elif role == "tool":
            res = _RESP_BLOCK.findall(val) or [val]
            turns.append(("Tool", "\n".join(result_text(r) for r in res)))
    return turns if any(r == "Assistant" for r, _ in turns) else []


def a_glaive4(row):
    sysm = row.get("system") or ""
    defs = []
    body = sysm.split("-", 1)[1] if "Use them if required" in sysm else ""
    depth, start = 0, None
    for i, ch in enumerate(body):                    # top-level {...} objects
        if ch == "{":
            depth += 1
            start = i if depth == 1 else start
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                obj = _lit(body[start:i + 1])
                if isinstance(obj, dict):
                    defs.append(obj)
    turns = [("System", tools_system(defs, V4_SYSTEM) if defs else V4_SYSTEM)]
    parts = re.split(r"\n*(USER|ASSISTANT|FUNCTION RESPONSE):", row.get("chat") or "")
    i = 1
    while i + 1 < len(parts):
        tag, val = parts[i], parts[i + 1].replace("<|endoftext|>", "").strip()
        i += 2
        if tag == "USER":
            turns.append(("User", val))
        elif tag == "FUNCTION RESPONSE":
            turns.append(("Tool", result_text(val)))
        elif "<functioncall>" in val:
            m = re.search(r'"name"\s*:\s*"([^"]+)"', val)
            a = re.search(r"\"arguments\"\s*:\s*'(.*)'\s*}", val, re.S)
            args = _lit(a.group(1)) if a else {}
            if not m or not isinstance(args, dict):
                return []
            turns.append(("Assistant", call_text([(m.group(1), args)])))
        else:
            turns.append(("Assistant", val))
    return turns if len(turns) > 2 else []


_PYCALL = re.compile(r"^\s*\[(.*)\]\s*$", re.S)


def a_toolace4(row):
    """ToolACE: tools in the system text, calls as Python-style [f(a=1), g(b='x')]."""
    sysm = row.get("system") or ""
    m = re.search(r"(\[\s*\{.*\}\s*\])", sysm, re.S)
    tools = _lit(m.group(1)) if m else None
    if not isinstance(tools, list):
        return []
    conv = row.get("conversations")
    if isinstance(conv, str):
        conv = _lit(conv)
    if not isinstance(conv, list):
        return []
    turns = [("System", tools_system(tools, V4_SYSTEM))]
    for msg in conv:
        role, val = msg.get("from"), (msg.get("value") or "").strip()
        if role == "user":
            turns.append(("User", val))
        elif role == "assistant":
            pm = _PYCALL.match(val)
            if pm:
                try:
                    tree = ast.parse("[" + pm.group(1) + "]", mode="eval")
                    calls = [(ast.unparse(c.func), {k.arg: ast.literal_eval(k.value) for k in c.keywords})
                             for c in tree.body.elts if isinstance(c, ast.Call)]
                except Exception:
                    return []
                turns.append(("Assistant", call_text(calls)))
            else:
                turns.append(("Assistant", val))
        elif role == "tool":
            turns.append(("Tool", result_text(val)))
    return turns if any(r == "Assistant" for r, _ in turns) else []


def a_when2call(row):
    tools = row.get("tools") or []
    turns = [("System", tools_system(tools, V4_SYSTEM) if tools else V4_SYSTEM)]
    for m in row.get("messages") or []:
        r = {"user": "User", "assistant": "Assistant"}.get(m.get("role"))
        if r:
            turns.append((r, (m.get("content") or "").strip()))
    return turns if len(turns) >= 3 else []


# (key, hf name, config or data file, split, adapter, share, kind)
TOOL_SOURCES = [
    ("tool:hermes", "NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json", a_hermes4, 0.05),
    ("tool:hermes-multi", "NousResearch/hermes-function-calling-v1", "func-calling.json", a_hermes4, 0.02),
    ("tool:glaive", "glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json", a_glaive4, 0.05),
    ("tool:toolace", "Team-ACE/ToolACE", "data.json", a_toolace4, 0.04),
    ("tool:when2call", "nvidia/When2Call", "train/when2call_train_sft.jsonl", a_when2call, 0.03),
]


def load_json_rows(repo, path):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, path, repo_type="dataset")
    txt = open(p, encoding="utf-8").read()
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    return json.loads(txt)


# ------------------------------------------------------------------ python-tool traces

def build_pytool(n, rng):
    """Code -> python tool -> real output -> answer. The code is generated here and the
    output comes from actually running it (CPU), so no number in a trace is invented."""
    tools = [{"name": "python", "description": "Run Python code and return what it prints.",
              "parameters": {"type": "object", "properties": {"code": {"type": "string",
                             "description": "Python source to run"}}, "required": ["code"]}}]
    words = ["kestrel", "falcon", "harbor", "lantern", "meadow", "copper", "glacier", "sparrow"]
    out = []
    while len(out) < n:
        k = rng.randrange(6)
        if k == 0:
            a, b, c = rng.randint(12, 999), rng.randint(12, 999), rng.randint(2, 99)
            q = f"What is {a} * {b} + {c}?"
            code = f"print({a} * {b} + {c})"
            ans = lambda r: f"{a} × {b} + {c} = {r}."
        elif k == 1:
            w = rng.choice(words) + rng.choice(words)
            q = f"Reverse the string '{w}'."
            code = f"print('{w}'[::-1])"
            ans = lambda r: f"Reversed, '{w}' is '{r}'."
        elif k == 2:
            xs = [rng.randint(1, 500) for _ in range(rng.randint(5, 9))]
            q = f"Sort these numbers from smallest to largest: {', '.join(map(str, xs))}."
            code = f"print(sorted({xs}))"
            ans = lambda r: f"Sorted: {r[1:-1]}."
        elif k == 3:
            n_ = rng.randint(5, 25)
            q = f"What is the sum of the squares of the integers from 1 to {n_}?"
            code = f"print(sum(i * i for i in range(1, {n_} + 1)))"
            ans = lambda r: f"The sum of the squares from 1 to {n_} is {r}."
        elif k == 4:
            y1, y2 = rng.randint(1950, 2020), rng.randint(2021, 2030)
            m, d = rng.randint(1, 12), rng.randint(1, 28)
            q = f"How many days are there between {y1}-{m:02d}-{d:02d} and {y2}-{m:02d}-{d:02d}?"
            code = (f"from datetime import date\n"
                    f"print((date({y2}, {m}, {d}) - date({y1}, {m}, {d})).days)")
            ans = lambda r: f"There are {r} days between those dates."
        else:
            w = rng.choice(words) * rng.randint(1, 3)
            ch = rng.choice(sorted(set(w)))
            q = f"How many times does the letter '{ch}' appear in '{w}'?"
            code = f"print('{w}'.count('{ch}'))"
            ans = lambda r: f"The letter '{ch}' appears {r} times in '{w}'."
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code, {})                      # our own generated one-liners
        res = buf.getvalue().strip()
        turns = [("System", tools_system(tools, V4_SYSTEM)), ("User", q),
                 ("Assistant", call_text([("python", {"code": code})])),
                 ("Tool", result_text(res)), ("Assistant", ans(res))]
        out.append(turns)
    return out


# ------------------------------------------------------------------ long-context Q&A

def build_longqa(n, rng, tok, max_tokens):
    """A fact buried in book text, asked about at the end (chat format)."""
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files="hf://datasets/emozilla/pg19/data/train-00022-of-00023-5a956eb2a5d6cab5.parquet",
                      split="train")
    books = [r["text"] for r in ds.select(range(min(200, len(ds))))]
    things = ["the lighthouse key", "the blue notebook", "the harbor gate code", "the meeting room",
              "the spare battery", "the old map", "the garden shed", "the silver coin"]
    places = ["under the third stair", "behind the clock", "in the red box", "on the top shelf",
              "inside the piano", "beneath the oak tree", "in drawer seven", "next to the kettle"]
    out = []
    while len(out) < n:
        book = rng.choice(books)
        L_chars = int(rng.uniform(8_000, min(max_tokens * 3.2, 48_000)))
        st = rng.randint(0, max(0, len(book) - L_chars - 1))
        text = book[st:st + L_chars]
        thing, place = rng.choice(things), rng.choice(places)
        code = rng.randint(100, 999)
        fact = f" Note: {thing} is {place}, and its number is {code}. "
        cut = rng.randint(0, len(text))
        doc = text[:cut] + fact + text[cut:]
        if rng.random() < 0.5:
            q, a = f"Where is {thing}?", f"According to the text, {thing} is {place}."
        else:
            q, a = f"What number is given for {thing}?", f"The text gives the number {code} for {thing}."
        out.append([("User", f"Read this text, then answer the question.\n\n{doc}\n\nQuestion: {q}"),
                    ("Assistant", a)])
    return out


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=30000)
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/kestrel-bpe.json")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--pytool-share", type=float, default=0.04)
    ap.add_argument("--longqa-share", type=float, default=0.02)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    rng = random.Random(args.seed)
    t0 = time.time()

    # 1. V3's set, with its own tool sources removed (they come back converted below)
    v3_dir = os.path.join(args.out, "_v3")
    v3.SOURCES = [s for s in v3.SOURCES if not s[0].startswith("tool:")]
    import sys
    argv = sys.argv
    sys.argv = ["prepare_sft_v3", "--examples", str(args.examples), "--seq", "4096",
                "--harmful-share", "0.06", "--contrast-share", "0.03", "--out", v3_dir,
                "--seed", str(args.seed)]
    try:
        v3.main()
    finally:
        sys.argv = argv
    base = {}
    for split in ("train", "val"):
        base[split] = (np.fromfile(os.path.join(v3_dir, f"{split}_tokens.bin"), dtype=np.uint16),
                       np.fromfile(os.path.join(v3_dir, f"{split}_mask.bin"), dtype=np.uint8))
    man3 = json.load(open(os.path.join(v3_dir, "manifest.json")))

    # 2. new slices
    rows = {}
    for key, repo, path, adapt, share in TOOL_SOURCES:
        want = int(args.examples * share)
        try:
            data = load_json_rows(repo, path)
        except Exception as e:
            print(f"[{key}] unavailable: {e}", flush=True)
            rows[key] = []
            continue
        rng.shuffle(data)
        got = []
        for r in data:
            t = adapt(r)
            if t:
                got.append(t)
            if len(got) >= want:
                break
        rows[key] = got
        print(f"[{key}] {len(got)}/{want} converted", flush=True)
    rows["pytool"] = build_pytool(int(args.examples * args.pytool_share), rng)
    rows["longqa"] = build_longqa(int(args.examples * args.longqa_share), rng, tok, args.seq)
    for k in ("pytool", "longqa"):
        print(f"[{k}] built {len(rows[k])}", flush=True)

    enc = []
    for k, rs in rows.items():
        for turns in rs:
            # Tool turns are context only: encode_scored scores Assistant turns alone
            e = v3.encode_scored(tok, turns, args.seq, eot)
            if e is not None:
                enc.append((k, e))
    rng.shuffle(enc)
    n_val = max(1, int(len(enc) * args.val_frac))
    new = {"val": enc[:n_val], "train": enc[n_val:]}

    manifest = {"recipe": "V4 (docs/14 §4.4)", "seq": args.seq, "v3_part": man3.get("per_source"),
                "new_part": {k: len(v) for k, v in rows.items()}, "examples": {}, "tokens": {}}
    for split in ("train", "val"):
        toks = [base[split][0]] + [e[0] for _, e in new[split]]
        masks = [base[split][1]] + [e[1] for _, e in new[split]]
        a, b = np.concatenate(toks), np.concatenate(masks)
        # shuffle at example granularity so the new slices are spread through the file
        ends = np.nonzero(a == eot)[0]
        starts = np.concatenate([[0], ends[:-1] + 1])
        order = np.random.default_rng(args.seed).permutation(len(starts))
        a = np.concatenate([a[starts[i]:ends[i] + 1] for i in order])
        b = np.concatenate([b[starts[i]:ends[i] + 1] for i in order])
        a.tofile(os.path.join(args.out, f"{split}_tokens.bin"))
        b.tofile(os.path.join(args.out, f"{split}_mask.bin"))
        manifest["examples"][split] = int(len(starts))
        manifest["tokens"][split] = int(a.size)
        print(f"[{split}] {len(starts)} examples, {a.size / 1e6:.2f}M tokens", flush=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        for k, rs in rows.items():
            for t in rs[:4]:
                f.write(json.dumps({"slice": k, "turns": [(r, c[:1500]) for r, c in t]},
                                   ensure_ascii=False) + "\n")
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print(f"SFT_V4_DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
