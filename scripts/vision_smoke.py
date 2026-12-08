"""V4 Phase 1 vision smoke test (docs/14 §3.4, §4.2). Informs V4.x only: nothing is carried forward.

Question: does the encoder-free stem learn image content on this backbone within ~20M tokens?
Branches from the Phase 1 package checkpoint and trains the 2-conv stem, 2-D position tables,
the 3 marker vectors (<img>, <row_end>, </img>), a distillation head and the whole backbone on
COCO captions (Karpathy train split), with ~30% text replay from the pretraining shards.

    image tokens: <img> + 12 rows x (12 patch tokens + <row_end>) + </img> = 158 per 384^2 image
    loss: caption CE + cosine(head(entry-stack patch states), SigLIP2-B/16 patch features pooled 2x2)

Reported on 1,000 held-out pairs (Karpathy test), before and after training, in nats per caption token:
    VIG-global = CE(caption | another image) - CE(caption | its image)
    VIG-layout = CE(caption | its patches shuffled) - CE(caption | its image)
    no-image   = CE(caption | no image span): the text-only baseline
Pass rule (docs/14 §5): distillation loss falls, VIG-global > 0, CE with image < no-image baseline.

Smoke-test simplifications (stated in the report): causal attention over image spans (no
bidirectional span mask), SigLIP2 features computed on the fly instead of a Drive cache, no CIDEr.

    python -m scripts.vision_smoke --ckpt runs/p1_pkg/ckpt.pt --out evals/vision_smoke.json
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, PATCH, RES = 12, 32, 384
N_IMG = 1 + GRID * (GRID + 1) + 1          # 158
CAP_LEN = 34                               # caption tokens + eot; 158 + 34 = 192 positions
COCO_TRAIN = "Multimodal-Fatima/COCO_captions_train"
COCO_TEST = "Multimodal-Fatima/COCO_captions_test"
TEACHER = "google/siglip2-base-patch16-384"


class Stem(nn.Module):
    """conv 16x16/16 (3->d), GELU, conv 2x2/2 (d->d): one token per 32x32 px, + 2-D positions.
    Output is RMS-normalised to the token-embedding scale so the backbone sees familiar inputs."""

    def __init__(self, d, emb_rms, max_side=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, d, 16, 16)
        self.conv2 = nn.Conv2d(d, d, 2, 2)
        self.row = nn.Parameter(torch.zeros(max_side, d))
        self.col = nn.Parameter(torch.zeros(max_side, d))
        self.marks = nn.Parameter(torch.randn(3, d) * emb_rms)   # <img>, <row_end>, </img>
        self.emb_rms = emb_rms

    def patches(self, px, shuffle=False):
        g = self.conv2(F.gelu(self.conv1(px)))                    # (B, d, 12, 12)
        B, d, H, W = g.shape
        g = g.flatten(2).transpose(1, 2)                          # (B, 144, d) raster order
        if shuffle:                                               # VIG-layout: scramble positions
            g = torch.stack([gi[torch.randperm(H * W, device=g.device)] for gi in g])
        g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6) * self.emb_rms
        pos = (self.row[:H, None, :] + self.col[None, :W, :]).reshape(H * W, d)
        return g + pos, H, W

    def forward(self, px, shuffle=False):
        g, H, W = self.patches(px, shuffle)
        B, _, d = g.shape
        rows = g.view(B, H, W, d)
        end = self.marks[1].view(1, 1, 1, d).expand(B, H, 1, d)
        body = torch.cat([rows, end.to(g.dtype)], 2).reshape(B, H * (W + 1), d)
        return torch.cat([self.marks[0].expand(B, 1, d).to(g.dtype), body,
                          self.marks[2].expand(B, 1, d).to(g.dtype)], 1)


def patch_positions():
    """Index of each of the 144 patch tokens inside the 158-token image span."""
    return torch.tensor([1 + r * (GRID + 1) + c for r in range(GRID) for c in range(GRID)])


def run_backbone(model, x, n_loops):
    ctx: dict = {}
    x = model._run(model.entry, x, None, "e", ctx)
    entry_out = x
    for r in range(n_loops):
        x = model._loop_pass(x, entry_out, r, None, ctx)
    x = model._run(model.exit, x, None, "x", ctx)
    return model.norm_f(x), entry_out


# ------------------------------------------------------------------ data

def load_coco(repo, n_files, cache):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    imgs, caps = [], []
    for f in files[:n_files]:
        p = hf_hub_download(repo, f, repo_type="dataset", cache_dir=cache)
        t = pq.read_table(p, columns=["image", "sentences_raw"]).to_pydict()
        for im, ss in zip(t["image"], t["sentences_raw"]):
            imgs.append(im["bytes"])
            caps.append([s.strip() for s in ss if s and s.strip()])
        print(f"  {repo}/{os.path.basename(f)}: {len(imgs):,} images", flush=True)
    return imgs, caps


def decode(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((RES, RES), Image.BILINEAR)
    a = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)
    return a                                                     # uint8 (3, 384, 384)


class Pairs(torch.utils.data.Dataset):
    def __init__(self, imgs, caps, tok, eot, pairs):
        self.imgs, self.caps, self.tok, self.eot, self.pairs = imgs, caps, tok, eot, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        im, c = self.pairs[i]
        ids = self.tok.encode(" " + self.caps[im][c]).ids[:CAP_LEN - 1] + [self.eot]
        n = len(ids)
        ids = ids + [self.eot] * (CAP_LEN - n)
        return decode(self.imgs[im]), torch.tensor(ids), n


def to_px(u8, device):
    return (u8.to(device, non_blocking=True).float() / 127.5 - 1.0)   # SigLIP: mean 0.5, std 0.5


class TextReplay:
    def __init__(self, data_dir, T, seed=0):
        fs = sorted(glob.glob(f"{data_dir}/train_*.bin"))
        fs = [f for f in fs if os.path.getsize(f) > 4 * T]
        if not fs:
            raise FileNotFoundError(f"no train_*.bin shards in {data_dir}")
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in fs]
        self.T, self.rng = T, random.Random(seed)

    def batch(self, B, device):
        out = []
        for _ in range(B):
            m = self.rng.choice(self.maps)
            o = self.rng.randint(0, len(m) - self.T - 2)
            out.append(torch.from_numpy(m[o:o + self.T + 1].astype(np.int64)))
        x = torch.stack(out).to(device)
        return x[:, :-1], x[:, 1:]


# ------------------------------------------------------------------ main

def caption_ce(model, stem, px, ids, lens, n_loops, mode="true"):
    """Mean CE per caption token (incl. eot). mode: true | mismatch | shuffle | noimg."""
    B = ids.size(0)
    cap_emb = model.embed(ids)
    if mode == "noimg":
        x = torch.cat([model.embed(torch.full((B, 1), stem.eot, device=ids.device)), cap_emb], 1)
        start = 0
    else:
        p = px.roll(1, 0) if mode == "mismatch" else px
        x = torch.cat([stem(p, shuffle=(mode == "shuffle")).to(cap_emb.dtype), cap_emb], 1)
        start = N_IMG - 1
    h, entry_out = run_backbone(model, x, n_loops)
    hs = h[:, start:start + CAP_LEN]                             # predicts ids[:, 0..CAP_LEN-1]
    logits = (hs @ model.embed.weight.t()).float()
    mask = (torch.arange(CAP_LEN, device=ids.device)[None] < lens[:, None]).float()
    per = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids.reshape(-1),
                          reduction="none").view(B, CAP_LEN)
    return (per * mask).sum() / mask.sum(), entry_out


@torch.no_grad()
def evaluate(model, stem, loader, n_loops, device):
    model.eval(); stem.eval()
    tot = {k: 0.0 for k in ("true", "mismatch", "shuffle", "noimg")}
    n = 0
    torch.manual_seed(0)
    for u8, ids, lens in loader:
        px, ids, lens = to_px(u8, device), ids.to(device), lens.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            for k in tot:
                tot[k] += caption_ce(model, stem, px, ids, lens, n_loops, k)[0].item() * ids.size(0)
        n += ids.size(0)
    model.train(); stem.train()
    r = {f"ce_{k}": v / n for k, v in tot.items()}
    r["vig_global"] = r["ce_mismatch"] - r["ce_true"]
    r["vig_layout"] = r["ce_shuffle"] - r["ce_true"]
    r["gain_vs_noimg"] = r["ce_noimg"] - r["ce_true"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="/content/v4/data")
    ap.add_argument("--tokenizer", default="tokenizer/kestrel-bpe.json")
    ap.add_argument("--cache", default="/content/hf_vision")
    ap.add_argument("--train-files", type=int, default=7)       # ~3k images each
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--max-minutes", type=float, default=22)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--text-batch", type=int, default=6)        # x 1024 tokens: ~29% of tokens
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--lr-base", type=float, default=5e-5)
    ap.add_argument("--distill", type=float, default=1.0)
    ap.add_argument("--eval-pairs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(0); random.seed(0)
    t_start = time.time()

    from tokenizers import Tokenizer
    from transformers import SiglipVisionModel
    from kestrel.generate import load
    model, _, cfg, _ = load(args.ckpt, args.tokenizer, dev)
    cfg.grad_checkpoint = False
    model.train()
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    n_loops_eval = cfg.r_default

    emb_rms = model.embed.weight.detach().float().pow(2).mean().sqrt().item()
    stem = Stem(cfg.d_model, emb_rms).to(dev)
    stem.eot = eot
    head = nn.Linear(cfg.d_model, 768).to(dev)
    teacher = SiglipVisionModel.from_pretrained(TEACHER, torch_dtype=torch.bfloat16).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    n_stem = sum(p.numel() for p in stem.parameters())
    print(f"stem params {n_stem:,} (plan: 2,215,040) | emb rms {emb_rms:.4f}", flush=True)

    imgs, caps = load_coco(COCO_TRAIN, args.train_files, args.cache)
    timgs, tcaps = load_coco(COCO_TEST, 1, args.cache)
    pairs = [(i, c) for i in range(len(imgs)) for c in range(len(caps[i]))]
    random.shuffle(pairs)
    rng = random.Random(1)
    tpairs = [(i, rng.randrange(len(tcaps[i]))) for i in range(len(timgs)) if tcaps[i]]
    tpairs = tpairs[:args.eval_pairs]
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=sh, drop_last=sh,
                                                    num_workers=args.workers, pin_memory=dev == "cuda",
                                                    persistent_workers=False)
    train_dl = mk(Pairs(imgs, caps, tok, eot, pairs), True)
    eval_dl = mk(Pairs(timgs, tcaps, tok, eot, tpairs), False)
    replay = TextReplay(args.data_dir, 1024)
    print(f"train pairs {len(pairs):,} from {len(imgs):,} images | eval pairs {len(tpairs):,}", flush=True)

    res = dict(ckpt=args.ckpt, teacher=TEACHER, stem_params=n_stem, train_images=len(imgs),
               train_pairs=len(pairs), eval_pairs=len(tpairs), n_loops_eval=n_loops_eval,
               simplifications=["causal attention over image spans (no bidirectional span mask)",
                                "SigLIP2 features computed on the fly, not cached",
                                "no CIDEr; VIG measured as caption CE differences"])
    res["before"] = evaluate(model, stem, eval_dl, n_loops_eval, dev)
    print("before", json.dumps(res["before"]), flush=True)

    new = list(stem.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW([dict(params=new, lr=args.lr_new, weight_decay=0.0),
                             dict(params=[p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr_base, weight_decay=0.0)], betas=(0.9, 0.95))
    pos = patch_positions().to(dev)
    tok_per_step = args.batch * (N_IMG + CAP_LEN) + args.text_batch * 1024
    steps = int(args.tokens // tok_per_step)
    warm = max(1, steps // 20)
    sched = lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    hist, step, seen, t0 = [], 0, 0, time.time()
    print(f"{steps} steps x {tok_per_step:,} tokens", flush=True)
    done = False
    while not done:
        for u8, ids, lens in train_dl:
            px, ids, lens = to_px(u8, dev), ids.to(dev), lens.to(dev)
            for g, base in zip(opt.param_groups, (args.lr_new, args.lr_base)):
                g["lr"] = base * sched(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                with torch.no_grad():
                    tf = teacher(pixel_values=px.to(torch.bfloat16)).last_hidden_state   # (B, 576, 768)
                    side = int(math.isqrt(tf.size(1)))
                    tf = tf.float().transpose(1, 2).reshape(-1, 768, side, side)
                    tf = F.avg_pool2d(tf, side // GRID).flatten(2).transpose(1, 2)        # (B, 144, 768)
                n_loops = model.sample_loops()
                ce, entry_out = caption_ce(model, stem, px, ids, lens, n_loops)
                st = head(entry_out[:, pos].float())
                dl = (1 - F.cosine_similarity(st, tf, dim=-1)).mean()
                xt, yt = replay.batch(args.text_batch, dev)
                _, lt = model(xt, yt, n_loops=n_loops)
                loss = ce + args.distill * dl + lt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(new + list(model.parameters()), 1.0)
            opt.step()
            step += 1; seen += tok_per_step
            if step % 25 == 0 or step == 1:
                el = (time.time() - t0) / 60
                hist.append(dict(step=step, tokens=seen, ce=ce.item(), distill=dl.item(), text=lt.item(),
                                 minutes=round(el, 2)))
                print(f"step {step}/{steps} | cap {ce.item():.3f} | distill {dl.item():.4f} | "
                      f"text {lt.item():.3f} | {seen / 1e6:.1f}M tok | {el:.1f} min", flush=True)
            if step >= steps or (time.time() - t0) / 60 > args.max_minutes:
                done = True
                break

    res["after"] = evaluate(model, stem, eval_dl, n_loops_eval, dev)
    print("after", json.dumps(res["after"]), flush=True)
    res["history"] = hist
    res["steps"], res["tokens"] = step, seen
    k = max(1, len(hist) // 5)
    d0 = float(np.mean([h["distill"] for h in hist[:k]]))
    d1 = float(np.mean([h["distill"] for h in hist[-k:]]))
    res["distill_first"], res["distill_last"] = d0, d1
    a = res["after"]
    res["checks"] = dict(distill_falls=d1 < 0.9 * d0, vig_global_positive=a["vig_global"] > 0,
                         beats_text_only=a["ce_true"] < a["ce_noimg"])
    res["pass"] = all(res["checks"].values())
    res["minutes"] = round((time.time() - t_start) / 60, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("VISION_SMOKE", "PASS" if res["pass"] else "FAIL", json.dumps(res["checks"]), flush=True)


if __name__ == "__main__":
    main()
