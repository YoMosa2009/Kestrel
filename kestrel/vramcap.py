"""Run a module with PyTorch's GPU memory hard-capped below the card's free VRAM.

On Windows the NVIDIA driver can silently spill CUDA allocations into shared system RAM
("CUDA - Sysmem Fallback Policy"), which makes training many times slower instead of failing.
This wrapper caps PyTorch's caching allocator so a job that does not fit raises
torch.cuda.OutOfMemoryError (which the benchmarks catch and answer with a smaller batch)
instead of ever reaching system RAM. Set the driver policy to "Prefer No Sysmem Fallback" as well.

    python -m kestrel.vramcap kestrel.train --seq 4096 ...      # any module + its args
    KESTREL_VRAM_HEADROOM_MB=600 (default) reserve for the CUDA context, display and cuBLAS
"""

from __future__ import annotations

import os
import runpy
import sys


def cap(headroom_mb: float | None = None) -> float:
    import torch
    if not torch.cuda.is_available():
        return 1.0
    headroom = float(os.environ.get("KESTREL_VRAM_HEADROOM_MB", 600)) if headroom_mb is None else headroom_mb
    free, total = torch.cuda.mem_get_info()                 # after the CUDA context exists
    frac = max(0.05, min(0.98, (free - headroom * 2**20) / total))
    torch.cuda.set_per_process_memory_fraction(frac)
    print(f"[vramcap] {torch.cuda.get_device_name(0)}: {total / 2**30:.2f} GiB, "
          f"{free / 2**30:.2f} GiB free -> PyTorch capped at {frac * total / 2**30:.2f} GiB "
          f"({frac:.3f}); no system-RAM spill", flush=True)
    return frac


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cap()
    mod = sys.argv[1]
    sys.argv = [mod] + sys.argv[2:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
