"""Model-level experiment (MEM-353): call the attention kernels differently, without touching them.

  sliding layers, prefill: split the queries into chunks of the window size and hand each chunk only
                           the keys it can see (the mask slice transformers built is reused as is)
  full layers, prefill:    if the mask is a plain causal mask, drop it and pass is_causal=True,
                           which lets PyTorch pick its FlashAttention kernel

Decode (one query) and anything with a cache in front of the queries is left to the original function.

  python3 window_patch.py --model google/gemma-4-12b-it --out results/<gpu>/session3 --lengths 4096,8192,16384
"""
import argparse
import json
import os

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward as original
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import extra_experiments as xp
import profile_model as pm

MODE = {"sliding": False, "full": False}
STATS = {"sliding_chunked": 0, "full_flash": 0, "fallback": 0}


def allowed(mask):
    """Boolean view of a transformers attention mask: True where attention is allowed."""
    return mask if mask.dtype == torch.bool else mask == 0


def patched(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    q_len, kv_len = query.shape[2], key.shape[2]
    window = getattr(module, "sliding_window", None)
    prefill = q_len > 1 and q_len == kv_len and attention_mask is not None and attention_mask.dim() == 4
    if prefill and window and MODE["sliding"] and q_len > window:
        outs = []
        for s in range(0, q_len, window):
            e = min(s + window, q_len)
            k0 = max(0, s - window + 1)
            out, _ = original(module, query[:, :, s:e], key[:, :, k0:e], value[:, :, k0:e],
                              attention_mask[:, :, s:e, k0:e], dropout=dropout, scaling=scaling, **kwargs)
            outs.append(out)
        STATS["sliding_chunked"] += 1
        return torch.cat(outs, dim=1), None
    if prefill and not window and MODE["full"]:
        ok = allowed(attention_mask)
        if ok.shape[0] == 1 and torch.equal(ok[0, 0], torch.ones_like(ok[0, 0]).tril()) and bool((ok == ok[:, :1]).all()):
            STATS["full_flash"] += 1
            return original(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)
    STATS["fallback"] += 1
    return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)


@torch.no_grad()
def main():
    from torch.profiler import ProfilerActivity, profile
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-12b-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok, model, _ = pm.load(args.model, args.dtype, "sdpa")
    ALL_ATTENTION_FUNCTIONS.register("sdpa", patched)   # MODE decides what it does; all off = original behaviour
    handles, _ = pm.add_module_ranges(model)
    rows = []
    variants = (("original", False, False), ("sliding layers windowed", True, False),
                ("full layers without mask", False, True), ("both", True, True))
    for n in [int(x) for x in args.lengths.split(",")]:
        ids, mask = pm.make_inputs(tok, n, 1)
        ref = None
        for name, sl, fu in variants:
            MODE["sliding"], MODE["full"] = sl, fu
            for k in STATS:
                STATS[k] = 0
            try:
                logits, past = xp.prefill_single(model, ids, mask)
                calls = dict(STATS)
                logits = logits.float()
                cont = [t.item() for t in xp._continue(model, logits, past, mask, 16)]
                del past
                med, best, mem = xp.timed(lambda: xp.prefill_single(model, ids, mask)[0], args.runs)
                row = {"n": n, "variant": name, "ms": med, "ms_min": best, "extra_mem_mb": mem, "calls": calls,
                       "blocks": xp._blocks(lambda: xp.prefill_single(model, ids, mask), profile, ProfilerActivity)}
                if ref is None:
                    ref = (logits, cont)
                else:
                    row.update({"max_abs_logit_diff": (logits - ref[0]).abs().max().item(),
                                "logit_scale": ref[0].abs().max().item(),
                                "same_next_token": cont[0] == ref[1][0], "same_16_token_continuation": cont == ref[1]})
            except Exception as exc:  # noqa: BLE001
                row = {"n": n, "variant": name, "error": " ".join(str(exc).split())[:300]}
                pm.free_gpu()
            rows.append(row)
            print(json.dumps(row)[:520], flush=True)
            with open(os.path.join(args.out, f"window_patch_{args.dtype}.json"), "w") as f:
                json.dump({"meta": {"model": args.model, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
                                    "torch": torch.__version__, "transformers": pm.transformers.__version__}, "rows": rows}, f, indent=1)
    for h in handles:
        h.remove()
    print("patch done")


if __name__ == "__main__":
    main()
