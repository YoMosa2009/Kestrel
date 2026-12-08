"""Kestrel v0.1 reference implementation.

Design contract (docs/03, docs/04): pure PyTorch, FP32, eager-mode, matmul-heavy.
No Triton, no FlashAttention, no custom CUDA — everything here runs on a Pascal
GTX 1080 and on CPU.

Blocks:
  * GLAMixer  — gated linear attention with per-head/per-token decay, short
                depthwise conv, chunked O(T) scan with carried state.
  * AttnMixer — GQA softmax attention with QK-RMSNorm + RoPE (the 1-in-4 blocks).
  * SwiGLU MLP; optional ProductKeyMemory site per block.
  * Looped core: the core block group re-runs R times (stochastic in training).

Streaming state: dict mapping "<block-key>" -> per-layer state. GLA state is
exact across segment boundaries (verified in smoke_test.py on a pure-GLA
config). Attention blocks recompute within the current segment only in v0.1
(no cross-segment KV cache yet — M2 work).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .config import KestrelConfig

StateDict = Dict[str, Dict[str, torch.Tensor]]


# ---------------------------------------------------------------- primitives

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rms_norm_headdim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS norm over the last (head) dimension — QK-norm."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def build_rope_cache(t: int, dim: int, theta: float, device, dtype, scale: float = 1.0):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    pos = torch.arange(t, device=device).float() / scale   # scale>1 = position interpolation
    freqs = torch.outer(pos, inv)                        # (T, dim/2)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D) with D even
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


# ---------------------------------------------------------------- GLA scan

def gla_chunked_scan(
    q: torch.Tensor,           # (B, H, T, D)
    k: torch.Tensor,           # (B, H, T, D)  (already decay-scaled by caller)
    v: torch.Tensor,           # (B, H, T, D)
    log_g: torch.Tensor,       # (B, H, T), every entry <= 0
    s0: Optional[torch.Tensor] = None,   # (B, H, D, D)
    chunk: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Recurrence  S_t = g_t * S_{t-1} + k_t^T v_t ;  o_t = q_t S_t.

    Chunked parallel form. All decay exponents are differences of a running
    cumulative log-sum along time and are <= 0 by construction, so every
    exp() here is bounded in (0, 1] — FP32-safe with no rescaling tricks.
    Cost: two (C x C) matmuls per chunk (cuBLAS-friendly) + a short python
    loop over chunks for the carried state (BPTT flows through it).
    """
    B, H, T, D = q.shape
    pad = (chunk - T % chunk) % chunk
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad))          # pad with 0 -> g=1, k=0: no-ops
    n = q.shape[2] // chunk

    qc = q.view(B, H, n, chunk, D)
    kc = k.view(B, H, n, chunk, D)
    vc = v.view(B, H, n, chunk, D)
    lg = log_g.view(B, H, n, chunk)
    lcum = lg.cumsum(dim=-1)                     # L_i, per chunk

    # intra-chunk: A_ij = (q_i . k_j) * exp(L_i - L_j)  for j <= i
    ldiff = lcum.unsqueeze(-1) - lcum.unsqueeze(-2)          # (B,H,n,C,C)
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    decay = torch.where(causal, ldiff, torch.full_like(ldiff, float("-inf"))).exp()
    o = (qc @ kc.transpose(-1, -2) * decay) @ vc             # (B,H,n,C,D)

    # cross-chunk: sequential state carry
    s = s0 if s0 is not None else q.new_zeros(B, H, D, D)
    cross = []
    for i in range(n):
        cross.append((qc[:, :, i] * lcum[:, :, i].exp().unsqueeze(-1)) @ s)
        k_tail = kc[:, :, i] * (lcum[:, :, i, -1:] - lcum[:, :, i]).exp().unsqueeze(-1)
        s = lcum[:, :, i, -1].exp()[..., None, None] * s + k_tail.transpose(-1, -2) @ vc[:, :, i]
    o = o + torch.stack(cross, dim=2)

    o = o.reshape(B, H, -1, D)[:, :, :T]
    return o, s


def fla_scan(q, k, v, log_g, s0=None):
    """The same recurrence as gla_chunked_scan, on flash-linear-attention's Triton kernel
    (scalar per-head decay = "simple GLA"). Training-only; docs/14 §5.1 decides adoption."""
    from fla.ops.simple_gla import chunk_simple_gla
    dt = torch.bfloat16 if torch.is_autocast_enabled() else q.dtype
    o, s = chunk_simple_gla(
        q.transpose(1, 2).to(dt), k.transpose(1, 2).to(dt), v.transpose(1, 2).to(dt),
        g=log_g.transpose(1, 2).float(), scale=1.0,
        initial_state=s0.float() if s0 is not None else None, output_final_state=True)
    return o.transpose(1, 2), s


class CanonConv(nn.Module):
    """Canon layer (Allen-Zhu, Physics of LMs 4.1): depthwise causal conv over time, k taps,
    no activation. Identity init (last tap = 1), so a retrofit starts as a no-op."""

    def __init__(self, d: int, k: int):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.zeros(d, k))     # (d, k): GGUF-ready layout
        if not self.weight.is_meta:
            with torch.no_grad():
                self.weight[:, -1] = 1.0

    def forward(self, x, cache=None):
        B, T, d = x.shape
        xt = x.transpose(1, 2)                                   # (B, d, T)
        c = cache.to(xt.dtype) if cache is not None else xt.new_zeros(B, d, self.k - 1)
        xp = torch.cat([c, xt], dim=2)
        new_cache = xp[:, :, -(self.k - 1):].detach()
        y = F.conv1d(xp, self.weight.to(xt.dtype).unsqueeze(1), groups=d)
        return y.transpose(1, 2), new_cache


class GLAMixer(nn.Module):
    """Gated linear attention block mixer (the 75% of layers). NoPE."""

    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        d, h, hd = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.cfg = cfg
        self.h, self.hd = h, hd
        self.conv = nn.Conv1d(d, d, cfg.conv_kernel, groups=d, bias=False)
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wg = nn.Linear(d, h, bias=True)      # per-head decay logits
        self.wog = nn.Linear(d, d, bias=False)    # output gate
        self.wo = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(hd)
        self.q_scale = nn.Parameter(torch.ones(h))
        # decay-spectrum init: heads spread from long-memory to short-memory
        lo, hi = cfg.gate_bias_range
        with torch.no_grad():
            if not self.wg.bias.is_meta:   # skip data-dependent init on meta device
                self.wg.bias.copy_(torch.linspace(lo, hi, h))
                self.wg.weight.mul_(0.1)
                # start the causal conv as identity (last tap = 1) so the
                # block passes signal through cleanly at init
                self.conv.weight.zero_()
                self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x, state=None):
        B, T, d = x.shape
        k_conv = self.cfg.conv_kernel
        # causal depthwise conv with streaming cache of the last k-1 inputs
        xt = x.transpose(1, 2)                                  # (B, d, T)
        cache = state["conv"] if state is not None else xt.new_zeros(B, d, k_conv - 1)
        xt_pad = torch.cat([cache, xt], dim=2)
        new_conv_cache = xt_pad[:, :, -(k_conv - 1):].detach()
        xc = F.silu(self.conv(xt_pad)).transpose(1, 2)          # (B, T, d)

        q, k, v = self.wqkv(xc).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        q = F.normalize(q, dim=-1) * self.q_scale.view(1, -1, 1, 1)
        k = F.normalize(k, dim=-1)

        log_g = -F.softplus(self.wg(xc)).transpose(1, 2)        # (B, H, T), <= 0
        # EMA input scaling k <- (1 - g) k keeps ||S|| bounded in FP32
        k = k * (-torch.expm1(log_g)).unsqueeze(-1)

        s0 = state["S"] if state is not None else None
        if self.cfg.gla_impl == "fla" and q.is_cuda:
            o, s_new = fla_scan(q, k, v, log_g, s0)
            o = o.to(v.dtype)
        else:
            o, s_new = gla_chunked_scan(q, k, v, log_g, s0, self.cfg.chunk_size)

        o = self.out_norm(o).transpose(1, 2).reshape(B, T, d)
        o = o * F.silu(self.wog(xc))
        return self.wo(o), {"S": s_new.detach(), "conv": new_conv_cache}


def logscale_factor(T: int, floor: int, device) -> torch.Tensor:
    """log(floor((t+1)/floor) + 1) per position: 0 below `floor`, so short context is
    untouched (Llama 4 attention temperature tuning; docs/14 §3.2)."""
    pos = torch.arange(T, device=device, dtype=torch.float32)
    return torch.log(torch.floor((pos + 1) / floor) + 1)


class AttnMixer(nn.Module):
    """GQA softmax attention (the 1-in-4 blocks). V3: QK-RMSNorm + RoPE (PI). V4 options:
    NoPE with a learned per-head log-length scale, a head-wise output gate, and a value
    residual from the first attention layer."""

    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        d, hd = cfg.d_model, cfg.head_dim
        self.cfg = cfg
        self.h, self.kvh, self.hd = cfg.n_heads, cfg.n_kv_heads, hd
        self.wq = nn.Linear(d, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, d, bias=False)
        if cfg.attn_logscale:
            self.log_scale = nn.Parameter(torch.full((cfg.n_heads,), cfg.attn_logscale_init))
        if cfg.attn_out_gate:
            self.out_gate = nn.Linear(d, cfg.n_heads, bias=True)   # re-initialised by the model
        if cfg.value_residual:
            self.vres = nn.Parameter(torch.zeros(2))

    def forward(self, x, state=None, v_first=None):
        B, T, _ = x.shape
        cfg = self.cfg
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.kvh, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kvh, self.hd).transpose(1, 2)
        v_raw = v
        if cfg.value_residual and v_first is not None:
            v = v * (1 + self.vres[0]).to(v.dtype) + self.vres[1].to(v.dtype) * v_first.to(v.dtype)
        if cfg.qk_norm:
            q, k = rms_norm_headdim(q), rms_norm_headdim(k)
        if cfg.attn_pos == "rope":
            cos, sin = build_rope_cache(T, self.hd, cfg.rope_theta, x.device, x.dtype,
                                        cfg.rope_scale)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cfg.attn_logscale:
            f = logscale_factor(T, cfg.attn_logscale_floor, x.device)
            q = q * (1 + self.log_scale.float().view(1, -1, 1, 1) * f.view(1, 1, -1, 1)).to(q.dtype)
        if self.kvh != self.h:
            rep = self.h // self.kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # (B, H, T, hd)
        if cfg.attn_out_gate:
            g = torch.sigmoid(self.out_gate(x).float()).to(o.dtype)      # (B, T, H)
            o = o * g.transpose(1, 2).unsqueeze(-1)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.wo(o), None, v_raw             # no cross-segment KV cache in PyTorch


class SwiGLU(nn.Module):
    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        self.w_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        u, g = self.w_up(x).chunk(2, dim=-1)
        return self.w_down(u * F.silu(g))


class ProductKeyMemory(nn.Module):
    """Sparse key-value memory (Lample et al.; Meta 'Memory Layers at Scale').

    slots = n_keys^2 addressed by two half-queries. Pure topk + embedding
    gathers. The values table is the designated plastic tissue for the
    continual-learning consolidation job (docs/05 §5) — sparse slot updates,
    dense weights frozen.
    """

    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        self.n_keys, self.topk = cfg.pkm_n_keys, cfg.pkm_topk
        half = cfg.pkm_d_key // 2
        self.wq = nn.Linear(cfg.d_model, cfg.pkm_d_key, bias=False)
        self.q_norm = nn.LayerNorm(cfg.pkm_d_key)
        self.keys = nn.Parameter(torch.randn(2, cfg.pkm_n_keys, half) * 0.02)
        self.values = nn.Embedding(cfg.pkm_n_keys ** 2, cfg.d_model)
        nn.init.normal_(self.values.weight, std=0.02)
        self.gate = nn.Parameter(torch.tensor(0.05))   # born near-inert

    def forward(self, x):
        B, T, d = x.shape
        q = self.q_norm(self.wq(x)).view(B * T, 2, -1)          # two half-queries
        kh = min(self.topk, self.n_keys)
        s1 = q[:, 0] @ self.keys[0].t()                          # (BT, n_keys)
        s2 = q[:, 1] @ self.keys[1].t()
        v1, i1 = s1.topk(kh, dim=-1)
        v2, i2 = s2.topk(kh, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(1)  # (BT, kh*kh)
        score, flat = cand.topk(self.topk, dim=-1)
        rows = i1.gather(1, flat // kh)
        cols = i2.gather(1, flat % kh)
        slots = rows * self.n_keys + cols                        # (BT, topk)
        w = F.softmax(score, dim=-1)
        out = (self.values(slots) * w.unsqueeze(-1)).sum(dim=1)
        return (out * torch.tanh(self.gate)).view(B, T, d)


# ---------------------------------------------------------------- chunked loss

def _chunk_ce(h_c: torch.Tensor, W: torch.Tensor, t_c: torch.Tensor,
              z_loss: float, m_c: torch.Tensor | None = None) -> torch.Tensor:
    """Summed cross-entropy (+ z-loss) for one token-chunk. Materializes only
    this chunk's logits, so peak logit memory is (chunk_rows x vocab).

    `m_c` is an optional 0/1 float mask over targets (SFT: 1 on Assistant tokens
    only). Reduction stays a SUM here; the caller divides by the mask total, so a
    chunk with no scored tokens contributes 0 rather than a NaN."""
    logits = h_c @ W.t()
    if m_c is None:
        l = F.cross_entropy(logits.float(), t_c, reduction="sum")
        if z_loss > 0:
            l = l + z_loss * logits.float().logsumexp(-1).pow(2).sum()
        return l
    per = F.cross_entropy(logits.float(), t_c, reduction="none")
    l = (per * m_c).sum()
    if z_loss > 0:
        # z-loss is a logit-scale regularizer, so it also applies only where we score
        l = l + z_loss * (logits.float().logsumexp(-1).pow(2) * m_c).sum()
    return l


def chunked_cross_entropy(h: torch.Tensor, W: torch.Tensor, targets: torch.Tensor,
                          z_loss: float, n_chunks: int,
                          loss_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean CE over (B,T) computed in `n_chunks` token-slices, each slice's
    logits recomputed in backward (checkpointed) so the full (B*T, vocab) logits
    tensor never exists at once — the key 8 GB enabler at 49k vocab.

    With `loss_mask` (SFT), the mean is over SCORED tokens only. Dividing by the
    mask total rather than N matters: ~43% of SFT tokens are prompt, so dividing
    by N would silently scale the loss down by whatever fraction of the batch
    happened to be Assistant text, making the effective LR depend on batch
    composition."""
    N = h.shape[0] * h.shape[1]
    hf = h.reshape(N, h.shape[-1])
    tf = targets.reshape(N)
    mf = loss_mask.reshape(N).to(hf.dtype) if loss_mask is not None else None
    denom = mf.sum() if mf is not None else None
    if denom is not None and float(denom) == 0.0:
        return hf.new_zeros(())          # nothing to score in this micro-batch
    total = hf.new_zeros(())
    m_chunks = mf.chunk(n_chunks, 0) if mf is not None else [None] * n_chunks
    for h_c, t_c, m_c in zip(hf.chunk(n_chunks, 0), tf.chunk(n_chunks, 0), m_chunks):
        if torch.is_grad_enabled():
            total = total + torch.utils.checkpoint.checkpoint(
                _chunk_ce, h_c, W, t_c, z_loss, m_c, use_reentrant=False)
        else:
            total = total + _chunk_ce(h_c, W, t_c, z_loss, m_c)
    return total / (denom if denom is not None else N)


# ---------------------------------------------------------------- blocks / model

class Block(nn.Module):
    def __init__(self, cfg: KestrelConfig, index: int):
        super().__init__()
        self.index = index
        self.is_attn = cfg.is_attention_block(index)
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = AttnMixer(cfg) if self.is_attn else GLAMixer(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.pkm = ProductKeyMemory(cfg) if index in cfg.pkm_sites else None
        if self.pkm is not None:
            self.norm3 = RMSNorm(cfg.d_model)
        # V4 Canon convs: on the attention-mixer input and on every MLP input
        self.canon_a = CanonConv(cfg.d_model, cfg.canon_kernel) if (cfg.canon and self.is_attn) else None
        self.canon_m = CanonConv(cfg.d_model, cfg.canon_kernel) if cfg.canon else None

    def forward(self, x, state=None, v_first=None):
        """Returns (x, new_state, v_raw). new_state: GLA {"S","conv"} plus Canon caches
        {"ca","cm"} when Canon is on (None for a V3 attention block). v_raw: this attention
        block's values before any value-residual mix (None for GLA blocks)."""
        st = state or {}
        new = {}
        h = self.norm1(x)
        if self.canon_a is not None:
            h, new["ca"] = self.canon_a(h, st.get("ca"))
        if self.is_attn:
            y, _, v_raw = self.mixer(h, None, v_first)
        else:
            y, ms = self.mixer(h, state)
            new.update(ms)
            v_raw = None
        x = x + y
        h = self.norm2(x)
        if self.canon_m is not None:
            h, new["cm"] = self.canon_m(h, st.get("cm"))
        x = x + self.mlp(h)
        if self.pkm is not None:
            x = x + self.pkm(self.norm3(x))
        return x, (new or None), v_raw


class KestrelModel(nn.Module):
    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.entry = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_entry))
        self.core = nn.ModuleList(
            Block(cfg, cfg.n_entry + i) for i in range(cfg.n_core))
        self.exit = nn.ModuleList(
            Block(cfg, cfg.n_entry + cfg.n_core + i) for i in range(cfg.n_exit))
        self.norm_f = RMSNorm(cfg.d_model)
        d = cfg.d_model
        if cfg.loop_gate:
            self.loop_gate_w = nn.Parameter(torch.zeros(cfg.r_max, d))
            self.loop_gate_b = nn.Parameter(torch.full((cfg.r_max,), cfg.loop_gate_bias))
        if cfg.loop_reinject:
            self.loop_reinject = nn.Parameter(torch.zeros(max(1, cfg.r_max - 1), d))
        if cfg.loop_embed:
            self.loop_emb = nn.Parameter(torch.zeros(cfg.r_max, d))
        if cfg.mtp:
            self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.mtp_norm = RMSNorm(cfg.d_model)
        self.apply(self._init)
        # depth-scaled init on residual-out projections
        scale = 1.0 / math.sqrt(2 * cfg.effective_depth)
        for m in self.modules():
            if isinstance(m, (GLAMixer, AttnMixer)):
                m.wo.weight.data.mul_(scale)
            if isinstance(m, SwiGLU):
                m.w_down.weight.data.mul_(scale)
            if isinstance(m, AttnMixer) and cfg.attn_out_gate and not m.out_gate.weight.is_meta:
                nn.init.zeros_(m.out_gate.weight)
                nn.init.constant_(m.out_gate.bias, cfg.attn_out_gate_bias)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            if m.weight.is_meta:
                return                       # meta device: param-counting only, no data init
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and m.bias.data.abs().max() == 0:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        # nn.Conv1d deliberately untouched: GLAMixer sets identity init

    def _run(self, blocks, x, state: Optional[StateDict], prefix: str, ctx: dict):
        # Gradient checkpointing is only safe when we are NOT carrying streaming
        # state (state is None): standard independent-sequence pretraining. When
        # state is carried, we keep activations so the state graph is intact.
        # ctx["v_first"]: the first attention layer's values (V4 value residual).
        ckpt = self.cfg.grad_checkpoint and self.training and state is None
        every = max(1, self.cfg.grad_checkpoint_every)
        for i, blk in enumerate(blocks):
            key = f"{prefix}{i}"
            blk_state = state.get(key) if state is not None else None
            vf = ctx.get("v_first")
            if ckpt and (blk.index % every == 0):
                x, new_state, v_raw = torch.utils.checkpoint.checkpoint(
                    blk, x, blk_state, vf, use_reentrant=False)
            else:
                x, new_state, v_raw = blk(x, blk_state, vf)
            if v_raw is not None and vf is None and self.cfg.value_residual:
                ctx["v_first"] = v_raw
            if state is not None and new_state is not None:
                state[key] = new_state
        return x

    def _loop_pass(self, x, e, r: int, carry, ctx):
        """One pass of the shared core. With every V4 loop option off this is exactly V3's
        x <- Core(x). docs/14 §3.1:
            u_r = x + s_r * e + p_r ;  h_r = Core(u_r)
            beta_r = sigmoid(w_r . rmsnorm(x) + b_r) ;  x <- x + beta_r (h_r - x)"""
        cfg = self.cfg
        u = x
        if cfg.loop_reinject and r > 0:
            u = u + self.loop_reinject[r - 1].to(u.dtype) * e
        if cfg.loop_embed:
            u = u + self.loop_emb[r].to(u.dtype)
        h = self._run(self.core, u, carry, f"c{r}.", ctx)
        if not cfg.loop_gate:
            return h
        xf = x.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(xn @ self.loop_gate_w[r].float() + self.loop_gate_b[r].float())
        return x + beta.unsqueeze(-1).to(x.dtype) * (h - x)

    @torch.no_grad()
    def hidden(self, idx: torch.Tensor, n_loops: int) -> torch.Tensor:
        """Final-norm hidden states (B, T, d): the Roost embedding's input."""
        ctx: dict = {}
        x = self._run(self.entry, self.embed(idx), None, "e", ctx)
        e = x
        for r in range(n_loops):
            x = self._loop_pass(x, e, r, None, ctx)
        return self.norm_f(self._run(self.exit, x, None, "x", ctx))

    def sample_loops(self) -> int:
        probs = torch.tensor(self.cfg.r_train_probs)
        return int(torch.multinomial(probs, 1).item()) + 1

    def forward(
        self,
        idx: torch.Tensor,                       # (B, T) int64
        targets: Optional[torch.Tensor] = None,  # (B, T) int64
        n_loops: Optional[int] = None,
        loss_mask: Optional[torch.Tensor] = None,  # (B, T) 0/1 — SFT: Assistant only
        state: Optional[StateDict] = None,
        return_state: bool = False,
    ):
        if n_loops is None:
            n_loops = self.sample_loops() if self.training else self.cfg.r_default
        carry: Optional[StateDict] = dict(state) if state is not None else (
            {} if return_state else None)

        if not 1 <= n_loops <= self.cfg.r_max:
            raise ValueError(f"n_loops={n_loops} outside 1..r_max={self.cfg.r_max}")
        ctx: dict = {}
        x = self.embed(idx)
        x = self._run(self.entry, x, carry, "e", ctx)
        e = x
        for r in range(n_loops):
            x = self._loop_pass(x, e, r, carry, ctx)
        x = self._run(self.exit, x, carry, "x", ctx)
        x = self.norm_f(x)

        # Large-vocab loss uses the chunked path so the full (B*T, vocab) logits
        # tensor never materializes -- in EVAL too, not just training: the full
        # path's 1.5 GB logits spike OOM'd the 8 GB card during eval probes.
        # When targets are given the logits aren't returned (all loss callers
        # ignore them); inference (no targets) still gets full logits below.
        chunked = targets is not None and self.cfg.loss_chunks > 1
        # MTP is a training aid only, so every eval (val loss, loop gain, evals, Roost's
        # gate) stays comparable with a model that never had the head. targets[t] is
        # already the next token, so position t's "token after that" is targets[t + 1].
        mtp = self.cfg.mtp and self.training and targets is not None and targets.size(1) > 1
        if chunked:
            loss = chunked_cross_entropy(
                x, self.embed.weight, targets, self.cfg.z_loss, self.cfg.loss_chunks,
                loss_mask)
            if mtp:
                loss = loss + self.cfg.mtp_weight * chunked_cross_entropy(
                    self.mtp_norm(self.mtp_proj(x[:, :-1])), self.embed.weight, targets[:, 1:],
                    0.0, self.cfg.loss_chunks,
                    loss_mask[:, 1:] if loss_mask is not None else None)
            if return_state:
                return None, loss, carry
            return None, loss

        logits = x @ self.embed.weight.t()

        loss = None
        if targets is not None:
            if loss_mask is None:
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                if self.cfg.z_loss > 0:
                    loss = loss + self.cfg.z_loss * logits.logsumexp(-1).pow(2).mean()
            else:
                m = loss_mask.reshape(-1).to(logits.dtype)
                d = m.sum().clamp(min=1.0)
                per = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                      targets.reshape(-1), reduction="none")
                loss = (per * m).sum() / d
                if self.cfg.z_loss > 0:
                    loss = loss + self.cfg.z_loss * (
                        logits.logsumexp(-1).reshape(-1).pow(2) * m).sum() / d
            if mtp:
                h2 = self.mtp_norm(self.mtp_proj(x[:, :-1]))
                logits2 = h2 @ self.embed.weight.t()
                per2 = F.cross_entropy(logits2.reshape(-1, logits2.size(-1)),
                                       targets[:, 1:].reshape(-1), reduction="none")
                if loss_mask is None:
                    aux = per2.mean()
                else:
                    m2 = loss_mask[:, 1:].reshape(-1).to(per2.dtype)
                    aux = (per2 * m2).sum() / m2.sum().clamp(min=1.0)
                loss = loss + self.cfg.mtp_weight * aux

        if return_state:
            return logits, loss, carry
        return logits, loss

    @torch.no_grad()
    def param_report(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        pkm = sum(p.numel() for m in self.modules()
                  if isinstance(m, ProductKeyMemory) for p in m.parameters())
        return (f"total {total/1e6:.2f}M | non-emb {(total-emb)/1e6:.2f}M | "
                f"pkm {pkm/1e6:.2f}M | eff-depth@R{self.cfg.r_default} "
                f"{self.cfg.effective_depth}")
