"""V4 data (docs/14 §4): new tokens for Phase 2 (knowledge, code, math) and Phase 3 (long
context), none of which V1-V3 saw.

Every source is a domain tag, written as train_<tag>_NNN.bin + val_<tag>.bin (uint16, one
<|endoftext|> after each document), so the trainer's --mix weights them. A finished tag gets
done_<tag>.json; run the script again and finished tags are skipped. --only runs a subset, so
several copies can run side by side on one runtime (each tag is independent).

Unseen-data rules (V1-V3 read these sources in file order and stopped early):
  * cosmopedia-v2: data_5b read files 0-2, V3 files 52-54 -> V4 starts at file 78
  * finemath-4plus: V3 files 32-33 -> V4 starts at file 48
  * python code: V1-V3 used python-edu; V4 uses Stack-Edu (a different, larger crawl)
  * fineweb-edu: V1-V3 used sample/10BT -> V4 reads whole 2024 crawl dumps
  * Ultra-FineWeb, Wikipedia, PG19 and arXiv are new to Kestrel

    python -m scripts.prepare_v4 --out /content/v4data --sync-dir $KD/datasets/v4 --only v4web v4cos
    python -m scripts.prepare_v4 --out /tmp/x --scale 0.001          # smoke test of every source
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import string
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scripts.prepare_quality import SWH, clean, fetch_blob, rows_of

CORPUS = "HuggingFaceTB/smollm-corpus"
CODE_LANGS = {"JavaScript": 26, "Java": 20, "Cpp": 20, "C": 13, "CSharp": 13, "TypeScript": 13,
              "Go": 10, "Rust": 8, "Shell": 5, "SQL": 2}        # millions of tokens


def _files(names, prefix, start=0.0, stop=1.0):
    fs = sorted(n for n in names if n.startswith(prefix) and n.endswith(".parquet"))
    return fs[int(len(fs) * start):int(len(fs) * stop)] if fs else []


# kind: text = a text column; blob = Software Heritage blob ids (Stack-Edu); multi = several
# sub-sources into one tag; synth = generated long-context recall documents
SOURCES = {
    # ---- Phase 2: knowledge / code / math (seq 4k) ----
    "v4web": dict(repo="HuggingFaceFW/fineweb-edu", kind="text", col="text", tokens=225e6,
                  pick=lambda n: _files(n, "data/CC-MAIN-2024-10/") + _files(n, "data/CC-MAIN-2024-18/"),
                  columns=["text", "int_score"], min_score=4),
    "v4ufw": dict(repo="openbmb/Ultra-FineWeb", kind="text", col="content", tokens=145e6,
                  pick=lambda n: _files(n, "data/ultrafineweb_en_v1_4/CC-MAIN-2023-50/"),
                  columns=["content"]),
    "v4cos": dict(repo=CORPUS, kind="text", col="text", tokens=235e6,
                  pick=lambda n: _files(n, "cosmopedia-v2/", 0.75), columns=["text"]),
    "v4math": dict(repo="HuggingFaceTB/finemath", kind="text", col="text", tokens=80e6,
                   pick=lambda n: _files(n, "finemath-4plus/", 0.75), columns=["text"]),
    "v4wiki": dict(repo="wikimedia/wikipedia", kind="text", col="text", tokens=60e6,
                   pick=lambda n: _files(n, "20231101.en/", 0.5), columns=["text"]),
    "v4py": dict(repo="HuggingFaceTB/stack-edu", kind="blob", tokens=130e6,
                 pick=lambda n: _files(n, "Python/", 0.6), columns=["blob_id", "length_bytes"]),
    "v4code": dict(repo="HuggingFaceTB/stack-edu", kind="multi", tokens=sum(CODE_LANGS.values()) * 1e6,
                   parts=[dict(kind="blob", tokens=m * 1e6, columns=["blob_id", "length_bytes"],
                               pick=(lambda L: lambda n: _files(n, f"{L}/"))(lang))
                          for lang, m in CODE_LANGS.items()]),
    # ---- Phase 3: long documents (seq 16k-32k) ----
    "lbook": dict(repo="emozilla/pg19", kind="text", col="text", tokens=200e6,
                  pick=lambda n: _files(n, "data/train-"), columns=["text"], min_chars=20_000),
    "larx": dict(repo="neuralwork/arxiver", kind="text", col="markdown", tokens=80e6,
                 pick=lambda n: _files(n, "data/"), columns=["markdown"], min_chars=8_000),
    "lsyn": dict(kind="synth", tokens=14e6),
}
PHASE2 = ["v4web", "v4ufw", "v4cos", "v4math", "v4wiki", "v4py", "v4code"]
PHASE3 = ["lbook", "larx", "lsyn"]


# ------------------------------------------------------------------ text streams

def stream_texts(repo, spec, names, batch, min_chars, pool, session):
    """Batches of documents (strings) from one text/blob sub-source."""
    files = spec["pick"](names)
    if not files:
        raise SystemExit(f"{repo}: no parquet files picked")
    print(f"  [{repo}] {len(files)} files from {files[0]}", flush=True)
    pending = []
    mc = spec.get("min_chars", min_chars)

    def flush():
        got = (list(pool.map(lambda b: fetch_blob(session, b), pending))
               if spec["kind"] == "blob" else list(pending))
        pending.clear()
        return [t for t in got if len(t) >= mc]

    for path in files:
        for row in rows_of(repo, path, spec["columns"]):
            if spec["kind"] == "blob":
                if 200 <= (row.get("length_bytes") or 0) <= 200_000:
                    pending.append(row["blob_id"])
            elif (row.get("int_score") or 99) >= spec.get("min_score", 0):
                pending.append(clean(row.get(spec["col"]) or ""))
            if len(pending) >= batch:
                out = flush()
                if out:
                    yield out
    out = flush()
    if out:
        yield out


# ------------------------------------------------------------ synthetic recall docs

_WORDS = ("apple river stone cloud maple ember violet copper harbor lantern meadow falcon "
          "silver orbit canyon velvet thunder cedar marble comet willow amber glacier sparrow "
          "quartz nectar prairie cobalt bramble saffron tundra opal juniper hazel crimson").split()


def _key(rng):
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(8))


def synth_docs(tok, eot, filler_ids, n_tokens, rng, lengths=(1024, 32768)):
    """Recall documents at 1k-32k tokens over natural filler text (docs/14 §4.3, ~2% slice):
    passkey, single and multi-key key-value retrieval, and variable tracking. The answer
    is the last line, so the LM loss on it teaches retrieval across the whole span."""
    made, out = 0, []
    while made < n_tokens:
        L = int(np.exp(rng.uniform(np.log(lengths[0]), np.log(lengths[1]))))
        kind = rng.choice(["passkey", "kv", "multikv", "vars"])
        if kind == "passkey":
            pk = str(rng.randint(10000, 99999))
            facts = [f"The pass key is {pk}. Remember it. {pk} is the pass key."]
            head = "There is an important pass key hidden inside a lot of irrelevant text. Find it and remember it.\n\n"
            tail = f"\n\nWhat is the pass key? The pass key is {pk}."
        elif kind in ("kv", "multikv"):
            n = 1 if kind == "kv" else rng.randint(4, 12)
            kv = [(_key(rng), rng.choice(_WORDS) + "-" + str(rng.randint(10, 999))) for _ in range(n)]
            facts = [f"The value for key {k} is {v}." for k, v in kv]
            k, v = rng.choice(kv)
            head = "Remember every key and its value in the text below.\n\n"
            tail = f"\n\nWhat is the value for key {k}? The value for key {k} is {v}."
        else:
            names = rng.sample(["X", "Y", "Z", "A", "B", "C", "D", "Q", "R", "S"], 4)
            val = rng.randint(1000, 9999)
            facts = [f"VAR {names[0]} = {val}."] + [f"VAR {names[i]} = VAR {names[i-1]}."
                                                    for i in range(1, len(names))]
            head = "Track the variables assigned in the text below.\n\n"
            tail = f"\n\nWhich value does VAR {names[-1]} hold? VAR {names[-1]} holds {val}."
        h_ids, t_ids = tok.encode(head).ids, tok.encode(tail).ids
        f_ids = [tok.encode(" " + f + " ").ids for f in facts]
        budget = max(64, L - len(h_ids) - len(t_ids) - sum(map(len, f_ids)))
        off = rng.randint(0, len(filler_ids) - budget - 1)
        fill = list(filler_ids[off:off + budget])
        cuts = sorted(rng.randint(0, len(fill)) for _ in f_ids)
        if kind == "vars":
            cuts = sorted(cuts)            # assignments stay in order
        doc, prev = list(h_ids), 0
        for c, fi in zip(cuts, f_ids):
            doc += fill[prev:c] + fi
            prev = c
        doc += fill[prev:] + t_ids + [eot]
        out.append(np.asarray(doc, dtype=np.uint16))
        made += len(doc)
    return out


# ------------------------------------------------------------------ building

def build(tag, spec, names_of, tok, eot, out_dir, args, pool, session):
    from scripts.prepare_data_v2 import DomainWriter, norm_hash
    for f in os.listdir(out_dir):                  # a tag that stopped halfway restarts clean
        if f.startswith((f"train_{tag}_", f"val_{tag}.")):
            os.remove(os.path.join(out_dir, f))
    budget = int(spec["tokens"] * args.scale)
    val_budget = int(args.val_tokens * args.scale)
    w = DomainWriter(out_dir, tag, args.shard_tokens)
    t0 = time.time()

    if spec["kind"] == "synth":
        # filler = held-out-free natural text: the tail of a Wikipedia file
        filler = []
        for texts in stream_texts("wikimedia/wikipedia", dict(kind="text", col="text", columns=["text"],
                                  pick=lambda n: _files(n, "20231101.en/", 0.0, 0.05)),
                                  names_of("wikimedia/wikipedia"), 256, 500, pool, session):
            for e in tok.encode_batch(texts):
                filler += e.ids
            if len(filler) > min(20_000_000, 40 * budget + 200_000):
                break
        filler = np.asarray(filler, dtype=np.uint16)
        rng = random.Random(1234)
        docs = synth_docs(tok, eot, filler, budget + val_budget, rng,
                          lengths=(1024, max(2048, int(32768 * min(1.0, args.scale * 1000)))))
        n_val = max(1, len(docs) // 50) if len(docs) > 1 else 0
        val = np.concatenate(docs[:n_val]) if n_val else docs[0][-val_budget:]
        for d in docs[n_val:]:
            w.write(d)
        w.close()
        val.tofile(os.path.join(out_dir, f"val_{tag}.bin"))
        print(f"  [{tag}] {w.total / 1e6:.1f}M train + {val.size:,} val tokens, {len(docs):,} docs, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)
        return dict(tokens=int(w.total + val.size), docs=len(docs))

    parts = spec["parts"] if spec["kind"] == "multi" else [spec]
    seen, val, got, docs, dups = set(), [], 0, 0, 0
    for part in parts:
        part_budget = int(part["tokens"] * args.scale)
        part_got = 0
        for texts in stream_texts(spec["repo"], part, names_of(spec["repo"]), args.batch,
                                  args.min_chars, pool, session):
            keep = []
            for t in texts:
                h = norm_hash(t[:20000])
                if h in seen:
                    dups += 1
                else:
                    seen.add(h)
                    keep.append(t)
            flat = []
            for e in tok.encode_batch(keep):
                if part_got >= part_budget:         # stop mid-batch: long books overshoot otherwise
                    break
                ids = e.ids
                ids.append(eot)
                (val if len(val) < val_budget else flat).extend(ids)
                got += len(ids); part_got += len(ids); docs += 1
            if flat:
                w.write(np.asarray(flat, dtype=np.uint16))
            if got // 20_000_000 != (got - len(flat)) // 20_000_000:
                print(f"  {tag} {got / 1e6:.0f}M | {got / (time.time() - t0):,.0f} tok/s", flush=True)
            if part_got >= part_budget:
                break
    w.close()
    np.asarray(val[:val_budget], dtype=np.uint16).tofile(os.path.join(out_dir, f"val_{tag}.bin"))
    print(f"  [{tag}] {got / 1e6:.0f}M tokens, {docs:,} docs, {dups:,} duplicates dropped, "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)
    return dict(tokens=got, docs=docs, dups=dups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer/kestrel-bpe.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default=None, help="copy each finished tag here; skip tags done there")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--val-tokens", type=int, default=400_000)
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--blob-threads", type=int, default=64)
    args = ap.parse_args()

    import requests
    from huggingface_hub import list_repo_files
    from tokenizers import Tokenizer

    os.makedirs(args.out, exist_ok=True)
    home = args.sync_dir or args.out
    os.makedirs(home, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.blob_threads))
    cache = {}

    def names_of(repo):
        if repo not in cache:
            for attempt in range(5):
                try:
                    cache[repo] = list_repo_files(repo, repo_type="dataset")
                    break
                except Exception as e:
                    print(f"  list {repo} failed ({e}); retry", flush=True)
                    time.sleep(10 * (attempt + 1))
        return cache[repo]

    tags = args.only or list(SOURCES)
    with ThreadPoolExecutor(args.blob_threads) as pool:
        for tag in tags:
            marker = os.path.join(home, f"done_{tag}.json")
            if os.path.exists(marker):
                print(f"[skip] {tag} done", flush=True)
                continue
            print(f"[{tag}] building", flush=True)
            info = build(tag, SOURCES[tag], names_of, tok, eot, args.out, args, pool, session)
            if args.sync_dir:
                for f in sorted(os.listdir(args.out)):
                    if f.startswith((f"train_{tag}_", f"val_{tag}.")):
                        shutil.copy(os.path.join(args.out, f), os.path.join(args.sync_dir, f))
            json.dump(info, open(marker, "w"))          # last: names only copied files
    print(f"V4_DATA_DONE {' '.join(tags)}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
