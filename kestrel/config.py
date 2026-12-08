"""Kestrel model configuration and presets.

Presets mirror docs/04-architecture-spec.md. Non-embedding / total parameter
counts for any preset can be printed with:  python -m kestrel.config
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class KestrelConfig:
    # vocabulary / embedding
    vocab_size: int = 49152
    d_model: int = 384
    tie_embeddings: bool = True

    # macro layout: entry -> (core x loops) -> exit
    n_entry: int = 3
    n_core: int = 6
    n_exit: int = 3

    # every `attn_every`-th unique block is full softmax attention (3:1 hybrid);
    # set larger than the block count to build a pure-GLA model.
    attn_every: int = 4

    # attention blocks
    n_heads: int = 6
    n_kv_heads: int = 2
    rope_theta: float = 10_000.0
    # Position Interpolation (Chen et al. 2023): divide positions by this factor so
    # a model trained at 1024 tokens sees 4096 positions inside the range it already
    # knows. 1.0 = original behaviour. Only the attention blocks use RoPE; the GLA
    # blocks are NoPE and length-agnostic, so this is the whole extension mechanism.
    rope_scale: float = 1.0

    # GLA blocks
    conv_kernel: int = 4          # short depthwise causal conv before projections
    # Chunked-scan block length. Measured on the GTX 1080 (Phase B, docs/08 §3):
    # the scan is loop/launch-bound at small chunks, so 64 -> 256 is ~2.5x on the
    # isolated scan and ~1.12x end-to-end, at +0.16 GB and ~1e-3 max abs /
    # ~1e-5 RELATIVE error (bf16 eps is 7.8e-3). Larger (512+) regresses as the (B,H,n,C,C) score
    # tensor starts to dominate bandwidth.
    chunk_size: int = 256
    gate_bias_range: Tuple[float, float] = (-6.0, -2.0)  # per-head decay-spectrum init

    # MLP
    d_ff: int = 1024

    # looped core
    r_max: int = 3
    r_default: int = 2
    r_train_probs: Tuple[float, ...] = (0.25, 0.50, 0.25)  # p(R=1), p(R=2), p(R=3)

    # product-key memory: global unique-block indices that carry a PKM site
    pkm_sites: Tuple[int, ...] = (8,)
    pkm_n_keys: int = 64          # slots = n_keys ** 2
    pkm_d_key: int = 128          # query dim (two halves of pkm_d_key // 2)
    pkm_topk: int = 8

    # heads / losses
    mtp: bool = False             # multi-token-prediction aux head (ablation A6)
    mtp_weight: float = 0.2
    z_loss: float = 1e-4
    # split the (B*T, vocab) logits+loss into this many token-chunks during
    # training so the full-vocab logits tensor never materializes at once
    # (the binding 8 GB constraint at 49k vocab). >1 activates the chunked path.
    loss_chunks: int = 1

    dropout: float = 0.0

    # ---- V4 retrofits (docs/14 §3). Every one defaults OFF, so a V3 checkpoint's cfg
    # builds exactly the V3 model; each is initialised to (almost) V3's function.
    # loop package (§3.1): x_r = x_{r-1} + beta_r (Core(u_r) - x_{r-1}),
    # u_r = x_{r-1} + s_r * e + p_r  (e = entry-stack output)
    loop_gate: bool = False          # GLM-5.4-style Damp Gate, one scalar gate per pass
    loop_gate_bias: float = 5.0      # sigmoid(5) = 0.993: starts as V3's x_r = Core(x_{r-1})
    loop_reinject: bool = False      # per-channel re-injection of e on passes 2..R, zero-init
    loop_embed: bool = False         # loop-index embedding p_r, zero-init
    # attention (§3.2, §3.3)
    attn_pos: str = "rope"           # "rope" | "nope"
    attn_logscale: bool = False      # q *= 1 + a_h log(floor((t+1)/floor) + 1), learned a_h
    attn_logscale_floor: int = 4096
    attn_logscale_init: float = 0.1
    qk_norm: bool = True
    attn_out_gate: bool = False      # head-wise sigmoid gate after SDPA, bias-init high
    attn_out_gate_bias: float = 4.0
    value_residual: bool = False     # v <- (1 + l0) v + l1 v_first, zero-init l
    canon: bool = False              # depthwise causal conv k=4 (identity init) on attn/MLP inputs
    canon_kernel: int = 4
    # GLA scan backend: "torch" (chunked PyTorch, the reference) or "fla" (Triton kernels
    # from flash-linear-attention; adopted only if Phase 0 measures a benefit, docs/14 §5.1)
    gla_impl: str = "torch"
    # trained context length; 0 = V1-V3 rule (1024 x rope_scale). Set by the long-context phase.
    context_length: int = 0

    @property
    def max_context(self) -> int:
        return self.context_length or int(1024 * self.rope_scale)

    # training-time memory saver: re-run each block in backward instead of
    # storing its activations (torch.utils.checkpoint). Only used when no
    # streaming state is carried (i.e. standard independent-sequence pretraining).
    grad_checkpoint: bool = False
    # PARTIAL checkpointing: only checkpoint blocks whose index is a multiple of
    # this. 1 = every block (max memory saving, max recompute); 2 = half the
    # blocks; higher = less recompute but more VRAM. Lets a card with spare VRAM
    # buy back part of checkpointing's ~25-30% recompute tax.
    grad_checkpoint_every: int = 1

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def n_blocks(self) -> int:
        return self.n_entry + self.n_core + self.n_exit

    def is_attention_block(self, i: int) -> bool:
        return (i + 1) % self.attn_every == 0

    @property
    def effective_depth(self) -> int:
        return self.n_entry + self.n_core * self.r_default + self.n_exit


# ---------------------------------------------------------------- presets

def kestrel_test() -> KestrelConfig:
    """Tiny CPU-testable config (smoke tests / every-commit correctness)."""
    return KestrelConfig(
        vocab_size=2048, d_model=128, n_entry=1, n_core=2, n_exit=1,
        n_heads=4, n_kv_heads=2, d_ff=256,
        pkm_sites=(2,), pkm_n_keys=32, pkm_d_key=64, pkm_topk=4,
        r_max=2, r_default=2, r_train_probs=(0.5, 0.5),
    )


def kestrel_s() -> KestrelConfig:
    """~23M non-embedding. The overnight-ablation currency."""
    return KestrelConfig()  # defaults above are K-S


def kestrel_m() -> KestrelConfig:
    """~63M non-embedding. Scale-confirmation rung."""
    return KestrelConfig(
        d_model=512, n_entry=4, n_core=10, n_exit=4,
        n_heads=8, n_kv_heads=2, d_ff=1408,
        pkm_sites=(10,), pkm_n_keys=96,
    )


def kestrel_nano() -> KestrelConfig:
    """~125M non-embedding / ~156M total. The fully-local hero (trains on the
    GTX 1080 in FP32, ~1-1.5B tokens in ~1 week; see docs/03, docs/07)."""
    return KestrelConfig(
        d_model=640, n_entry=5, n_core=10, n_exit=5,
        n_heads=10, n_kv_heads=2, d_ff=1792,
        pkm_sites=(7, 14), pkm_n_keys=128,       # 2 x 16k slots
        loss_chunks=8,                            # tame the 49k-vocab logits on 8 GB
    )


def kestrel_mini() -> KestrelConfig:
    """~500M total. The cloud-pretrained stretch (RunPod, <=$25, ~3-4B tokens,
    bf16). Local training does NOT fit 8 GB / the FP32 token ceiling; inference
    and Roost slot-finetuning DO run on the 1080."""
    return KestrelConfig(
        d_model=1024, n_entry=6, n_core=13, n_exit=6,
        n_heads=16, n_kv_heads=4, d_ff=2816,
        pkm_sites=(8, 17), pkm_n_keys=220,       # ~2 x 48k slots
        loss_chunks=8,
    )


V4_ARCH = dict(
    loop_gate=True, loop_reinject=True, loop_embed=True,
    attn_out_gate=True, value_residual=True, canon=True,
    r_max=4, r_train_probs=(0.20, 0.45, 0.25, 0.10),
)


def kestrel_test_v4() -> KestrelConfig:
    """kestrel_test with every V4 retrofit on (CPU tests)."""
    c = kestrel_test()
    c.n_entry, c.n_core, c.n_exit, c.attn_every = 2, 2, 2, 2   # attention at 1 (entry), 3, 5
    c.pkm_sites = (2,)
    for k, v in V4_ARCH.items():
        setattr(c, k, v)
    c.r_max, c.r_train_probs = 3, (0.3, 0.4, 0.3)
    c.attn_pos, c.attn_logscale, c.attn_logscale_floor = "nope", True, 8
    return c


PRESETS = {
    "test": kestrel_test,
    "test_v4": kestrel_test_v4,
    "s": kestrel_s,
    "m": kestrel_m,
    "nano": kestrel_nano,
    "mini": kestrel_mini,
}


if __name__ == "__main__":
    import torch
    from kestrel.model import KestrelModel

    for name, fn in PRESETS.items():
        cfg = fn()
        with torch.device("meta"):
            model = KestrelModel(cfg)
        total = sum(p.numel() for p in model.parameters())
        emb = model.embed.weight.numel()
        print(f"K-{name:<4s}  total={total/1e6:7.1f}M  non-emb={(total-emb)/1e6:7.1f}M  "
              f"eff-depth@R{cfg.r_default}={cfg.effective_depth}")
