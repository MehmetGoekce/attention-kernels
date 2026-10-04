"""PyTorch reference for attention.cu: same shapes (single head, D=64, N queries = N keys).

  standard: S = Q K^T / sqrt(D); P = softmax(S); O = P V   (S and P materialized)
  sdpa:     torch.nn.functional.scaled_dot_product_attention

Run: python3 bench_torch.py [N ...]
"""
import math
import sys

import torch
import torch.nn.functional as F

D = 64
dev = torch.device("cuda")


def standard(q, k, v):
    s = (q @ k.T) * (1.0 / math.sqrt(D))
    p = torch.softmax(s, dim=-1)
    return p @ v


def sdpa(q, k, v):
    # SDPA wants (batch, heads, length, dim)
    return F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]


def bench(fn, q, k, v, reps):
    """Best time in ms (first run is warm-up) and peak extra memory in MB, or None on OOM."""
    try:
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            out = fn(q, k, v)
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
            del out
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        return min(times[1:] if reps > 1 else times), peak
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def fmt(r):
    return "OUT OF MEMORY".rjust(24) if r is None else f"{r[0]:9.1f} ms {r[1]:8.0f} MB"


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [1024, 2048, 4096, 8192, 11008, 12032, 16384, 32768]
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
          f"{free / 2**20:.0f} MB free of {total / 2**20:.0f} MB, D={D}")
    print(f"flash_sdp={torch.backends.cuda.flash_sdp_enabled()} "
          f"mem_efficient_sdp={torch.backends.cuda.mem_efficient_sdp_enabled()} "
          f"math_sdp={torch.backends.cuda.math_sdp_enabled()}")
    print(f"{'N':>6} | {'standard fp32':>24} | {'sdpa fp32':>24} | {'standard fp16':>24} | {'sdpa fp16':>24} | max diff")

    for n in sizes:
        torch.manual_seed(1234)
        q = torch.rand(n, D, device=dev) - 0.5
        k = torch.rand(n, D, device=dev) - 0.5
        v = torch.rand(n, D, device=dev) - 0.5
        reps = 5 if n <= 8192 else 3
        with torch.no_grad():
            r_std = bench(standard, q, k, v, reps)
            r_sdpa = bench(sdpa, q, k, v, reps)
            qh, kh, vh = q.half(), k.half(), v.half()
            r_std16 = bench(standard, qh, kh, vh, reps)
            r_sdpa16 = bench(sdpa, qh, kh, vh, reps)
            diff = "-"
            if r_std is not None and r_sdpa is not None:
                # both results at once need more memory than either run alone
                try:
                    diff = f"{(standard(q, k, v) - sdpa(q, k, v)).abs().max().item():.1e}"
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    diff = "n/a (OOM)"
        print(f"{n:>6} | {fmt(r_std)} | {fmt(r_sdpa)} | {fmt(r_std16)} | {fmt(r_sdpa16)} | {diff}")
        del q, k, v, qh, kh, vh
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
