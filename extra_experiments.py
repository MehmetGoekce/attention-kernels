"""Two follow-up experiments for the Gemma 4 12B profile (MEM-353).

  A. The attention operation alone, with Gemma's shapes: what does the explicit mask cost,
     and what does restricting the keys to the window save?
       masked_window   one call, all keys, boolean mask (causal AND window)  -> what the model does today
       masked_causal   one call, all keys, boolean causal mask               -> full attention via mask
       flag_causal     one call, all keys, is_causal=True, no mask           -> full attention, FlashAttention path
       chunked_window  queries in chunks of the window size, keys cut to what the chunk can see
                       -> same result as masked_window, fewer pairs

  B. The whole model: prefill in one pass versus prefill in chunks through the KV cache, where the
     sliding layers keep only the window. Same next token, same logits within rounding?

  python3 extra_experiments.py --model google/gemma-4-12b-it --out results/<gpu>/session3
"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F

import profile_kernels as pk
import profile_model as pm


def timed(fn, runs):
    fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
        del out
    return statistics.median(ts), min(ts), (torch.cuda.max_memory_allocated() - base) / 2**20


def kernels_of(fn):
    """Top GPU kernels of one call, by time."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    kern = pk.collect(prof)
    total = sum(d["us"] for d in kern.values()) or 1.0
    top = sorted(kern.items(), key=lambda kv: -kv[1]["us"])[:3]
    return [{"family": pk.family(n), "pct": 100 * d["us"] / total, "ms": d["us"] / 1e3, "calls": d["calls"]} for n, d in top]


def window_mask(q0, q1, k0, k1, window, device):
    """True where query i may attend to key j: causal and inside the window."""
    qi = torch.arange(q0, q1, device=device)[:, None]
    kj = torch.arange(k0, k1, device=device)[None, :]
    return (kj <= qi) & (kj > qi - window)


@torch.no_grad()
def experiment_a(args):
    dev, dt = "cuda", torch.bfloat16
    H, D, W = args.heads, args.head_dim, args.window
    rows = []
    for n in args.lengths:
        torch.manual_seed(0)
        q = torch.randn(1, H, n, D, device=dev, dtype=dt)
        k = torch.randn(1, H, n, D, device=dev, dtype=dt)
        v = torch.randn(1, H, n, D, device=dev, dtype=dt)
        m_win = window_mask(0, n, 0, n, W, dev)
        m_causal = torch.ones(n, n, dtype=torch.bool, device=dev).tril()

        def chunked():
            outs = []
            for s in range(0, n, W):
                e = min(s + W, n)
                k0 = max(0, s - W + 1)
                outs.append(F.scaled_dot_product_attention(
                    q[:, :, s:e], k[:, :, k0:e], v[:, :, k0:e], attn_mask=window_mask(s, e, k0, e, W, dev)))
            return torch.cat(outs, dim=2)

        variants = {
            "masked_window": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m_win),
            "masked_causal": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m_causal),
            "flag_causal": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
            "chunked_window": chunked,
        }
        ref_win = variants["masked_window"]().float()
        ref_causal = variants["masked_causal"]().float()
        diffs = {
            "chunked_window vs masked_window": (variants["chunked_window"]().float() - ref_win).abs().max().item(),
            "flag_causal vs masked_causal": (variants["flag_causal"]().float() - ref_causal).abs().max().item(),
        }
        scale = ref_win.abs().max().item()
        del ref_win, ref_causal
        for name, fn in variants.items():
            try:
                med, best, mem = timed(fn, args.runs)
                row = {"n": n, "variant": name, "ms": med, "ms_min": best, "extra_mem_mb": mem, "kernels": kernels_of(fn)}
            except Exception as exc:  # noqa: BLE001
                row = {"n": n, "variant": name, "error": " ".join(str(exc).split())[:200]}
                pm.free_gpu()
            rows.append(row)
        rows.append({"n": n, "max_abs_diff": diffs, "output_scale": scale})
        del q, k, v, m_win, m_causal
        pm.free_gpu()
    return rows


@torch.no_grad()
def prefill_chunked(model, input_ids, mask, chunk):
    past, out = None, None
    for s in range(0, input_ids.shape[1], chunk):
        e = min(s + chunk, input_ids.shape[1])
        out = model(input_ids=input_ids[:, s:e], attention_mask=mask[:, :e], past_key_values=past,
                    use_cache=True, **pm.last_only(model))
        past = out.past_key_values
    pm.sync()
    return out.logits[:, -1], past


@torch.no_grad()
def prefill_single(model, input_ids, mask):
    out = model(input_ids=input_ids, attention_mask=mask, use_cache=True, **pm.last_only(model))
    pm.sync()
    return out.logits[:, -1], out.past_key_values


@torch.no_grad()
def experiment_b(args):
    from torch.profiler import ProfilerActivity, profile
    tok, model, _ = pm.load(args.model, "bf16", "sdpa")
    handles, counts = pm.add_module_ranges(model)
    rows = []
    for n in args.lengths:
        ids, mask = pm.make_inputs(tok, n, 1)
        try:
            ref_logits, ref_past = prefill_single(model, ids, mask)
            ref_logits = ref_logits.float()
            ref_next = ref_logits.argmax(-1).item()
            # continue 8 tokens from the single-pass cache, as the reference continuation
            ref_cont = [t.item() for t in _continue(model, ref_logits, ref_past, mask, 8)]
            del ref_past
            med, best, mem = timed(lambda: prefill_single(model, ids, mask)[0], args.runs)
            rows.append({"n": n, "variant": "single pass", "ms": med, "ms_min": best, "extra_mem_mb": mem,
                         "blocks_pct": _blocks(lambda: prefill_single(model, ids, mask), profile, ProfilerActivity)})
            for chunk in args.chunks:
                if chunk >= n:
                    continue
                logits, past = prefill_chunked(model, ids, mask, chunk)
                logits = logits.float()
                cont = [t.item() for t in _continue(model, logits, past, mask, 8)]
                del past
                med, best, mem = timed(lambda: prefill_chunked(model, ids, mask, chunk)[0], args.runs)
                rows.append({
                    "n": n, "variant": f"chunks of {chunk}", "ms": med, "ms_min": best, "extra_mem_mb": mem,
                    "same_next_token": logits.argmax(-1).item() == ref_next,
                    "same_8_token_continuation": cont == ref_cont,
                    "max_abs_logit_diff": (logits - ref_logits).abs().max().item(),
                    "logit_scale": ref_logits.abs().max().item(),
                    "blocks_pct": _blocks(lambda: prefill_chunked(model, ids, mask, chunk), profile, ProfilerActivity),
                })
        except Exception as exc:  # noqa: BLE001
            rows.append({"n": n, "error": " ".join(str(exc).split())[:300]})
            pm.free_gpu()
    for h in handles:
        h.remove()
    return rows


def _continue(model, logits, past, mask, steps):
    nxt = logits.argmax(-1, keepdim=True)
    toks = [nxt[0, 0]]
    one = torch.ones((1, 1), dtype=mask.dtype, device=mask.device)
    for _ in range(steps - 1):
        mask = torch.cat([mask, one], dim=1)
        out = model(input_ids=nxt, attention_mask=mask, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt[0, 0])
    return toks


def _blocks(fn, profile, ProfilerActivity):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
    s = pk.summarize(pk.collect(prof), 1.0)
    fm = [k for k in s["kernels"] if k["name"].startswith("fmha")]
    return {"kernel_ms": s["kernel_ms"], **{b: round(p, 1) for b, p in s["blocks_pct"].items()},
            "fmha_ms": fm[0]["ms"] if fm else None, "fmha_calls": fm[0]["calls"] if fm else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-12b-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--chunks", default="1024,2048")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--only", choices=["a", "b"], default=None)
    args = ap.parse_args()
    args.lengths = [int(x) for x in args.lengths.split(",")]
    args.chunks = [int(x) for x in args.chunks.split(",")]
    os.makedirs(args.out, exist_ok=True)
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": pm.transformers.__version__,
            "heads": args.heads, "head_dim": args.head_dim, "window": args.window, "runs": args.runs, "model": args.model}
    res = {"meta": meta}
    for key, fn in (("a", experiment_a), ("b", experiment_b)):
        if args.only and args.only != key:
            continue
        res[key] = fn(args)
        with open(os.path.join(args.out, "extra_experiments.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"=== experiment {key.upper()}")
        for r in res[key]:
            print(json.dumps(r)[:420])
    print("written:", os.path.join(args.out, "extra_experiments.json"))


if __name__ == "__main__":
    main()
