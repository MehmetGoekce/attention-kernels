"""Does a model without a sliding window pay for the causal mask too? (MEM-353, session 4)

transformers hands PyTorch's scaled_dot_product_attention an explicit mask also for plain causal
attention. This measures prefill with the mask (as shipped) and with is_causal=True instead
(window_patch.py, full-layer change only), per prompt length.

  python3 mask_tax.py --model HuggingFaceTB/SmolLM3-3B --out results/<gpu>/session4 --lengths 2048,4096,8192,16384
"""
import argparse
import json
import os

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import extra_experiments as xp
import profile_kernels as pk
import profile_model as pm
import window_patch as wp

ATTN_KERNELS = ("fmha_cutlass", "flash_fwd")
SEEN = {"mask": 0, "no_mask": 0}


def counting(module, query, key, value, attention_mask, **kwargs):
    """window_patch.patched, plus a count of whether transformers handed over a mask at all."""
    SEEN["mask" if attention_mask is not None else "no_mask"] += 1
    return wp.patched(module, query, key, value, attention_mask, **kwargs)


def kernel_time(fn):
    """Total GPU kernel time of one call and the part spent in the fused attention kernels, in ms."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
    kern = pk.collect(prof)
    attn = {n: d for n, d in kern.items() if any(a in n for a in ATTN_KERNELS)}
    return {"kernel_ms": sum(d["us"] for d in kern.values()) / 1e3,
            "attention_ms": sum(d["us"] for d in attn.values()) / 1e3,
            "attention_calls": sum(d["calls"] for d in attn.values()),
            "attention_kernels": sorted({a for n in attn for a in ATTN_KERNELS if a in n})}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="2048,4096,8192,16384")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    slug = args.model.rstrip("/").split("/")[-1]
    tok, model, _ = pm.load(args.model, args.dtype, "sdpa")
    ALL_ATTENTION_FUNCTIONS.register("sdpa", counting)
    wp.MODE["sliding"] = False
    rows = []
    for n in [int(x) for x in args.lengths.split(",")]:
        ids, mask = pm.make_inputs(tok, n, 1)
        ref = None
        for name, flag in (("mask (as shipped)", False), ("is_causal flag", True)):
            wp.MODE["full"] = flag
            for k in wp.STATS:
                wp.STATS[k] = 0
            SEEN["mask"] = SEEN["no_mask"] = 0
            try:
                logits, past = xp.prefill_single(model, ids, mask)
                calls = {**wp.STATS, **{"calls_with_" + k: v for k, v in SEEN.items()}}
                del past
                logits = logits.float()
                med, best, mem = xp.timed(lambda: xp.prefill_single(model, ids, mask)[0], args.runs)
                row = {"n": n, "variant": name, "ms": med, "ms_min": best, "extra_mem_mb": mem, "calls": calls,
                       **kernel_time(lambda: xp.prefill_single(model, ids, mask))}
                if ref is None:
                    ref = logits
                else:
                    row.update({"max_abs_logit_diff": (logits - ref).abs().max().item(),
                                "same_next_token": bool(logits.argmax(-1).item() == ref.argmax(-1).item())})
            except Exception as exc:  # noqa: BLE001
                row = {"n": n, "variant": name, "error": " ".join(str(exc).split())[:300]}
                pm.free_gpu()
            rows.append(row)
            print(json.dumps(row)[:520], flush=True)
            with open(os.path.join(args.out, f"mask_tax_{slug}_{args.dtype}.json"), "w") as f:
                json.dump({"meta": {"model": args.model, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
                                    "torch": torch.__version__, "transformers": pm.transformers.__version__,
                                    "runs": args.runs}, "rows": rows}, f, indent=1)
    print("mask tax done")


if __name__ == "__main__":
    main()
