"""fp32 reference for the bf16 agreement question (MEM-353, session 4).

Which bf16 variant is closer to the exact computation? Every variant is compared against the same
model in fp32 with the stock attention path ("fp32 sdpa"), on the last KEEP positions of natural text.

  fp32 sdpa                    reference
  fp32 sdpa again              determinism of the reference
  fp32 patched                 the article's patch in fp32: is it the same maths on the real weights?
  fp32 eager                   a second fp32 implementation: how far apart are two fp32 paths?
  bf16 sdpa                    transformers as shipped
  bf16 patched                 article_patch.py, exactly as printed in the article
  bf16 patched (window_patch)  the version with switches that ran in session 3; must equal the line above
  bf16 eager                   transformers' step-by-step attention

  python3 reference_fp32.py --model google/gemma-4-12b-it --out results/<gpu>/session4 --lengths 4096,8192
"""
import argparse
import glob
import itertools
import json
import os
import time

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward as original
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import article_patch  # registers its function on import; every variant below registers its own again
import profile_model as pm
import window_patch as wp

REF = "fp32 sdpa"
PLAN = (
    ("fp32", "sdpa", (("fp32 sdpa", original), ("fp32 sdpa again", original), ("fp32 patched", article_patch.patched))),
    ("fp32", "eager", (("fp32 eager", None),)),
    ("bf16", "sdpa", (("bf16 sdpa", original), ("bf16 patched", article_patch.patched),
                      ("bf16 patched (window_patch)", wp.patched))),
    ("bf16", "eager", (("bf16 eager", None),)),
)
SAME_AS = {"bf16 patched (window_patch)": "bf16 patched"}   # pairs that must be bit-identical


def read_texts(extra_dir, max_chars=600_000):
    """Text kinds available on a plain Ubuntu image, plus whatever lies in extra_dir as <kind>.txt."""
    def cat(files):
        out, size = [], 0
        for f in files:
            s = open(f, errors="ignore").read()
            out.append(s)
            size += len(s)
            if size >= max_chars:
                break
        return "\n".join(out)[:max_chars]

    texts = {
        "licenses": cat(f for f in sorted(glob.glob("/usr/share/common-licenses/*"))
                        if not f.endswith(("GPL", "LGPL", "GFDL"))),
        "python_source": cat(sorted(glob.glob("/usr/lib/python3*/[a-z]*.py"))),
    }
    for f in sorted(glob.glob(os.path.join(extra_dir, "*.txt"))):
        texts[os.path.splitext(os.path.basename(f))[0]] = open(f, errors="ignore").read()[:max_chars]
    return {k: v for k, v in texts.items() if v.strip()}


def against(ref, x):
    """x against the reference, both [positions, vocab] float32 on the CPU."""
    d = (x - ref).abs()
    ra, xa = ref.argmax(-1), x.argmax(-1)
    lr, lx = ref.log_softmax(-1), x.log_softmax(-1)
    top2 = ref.topk(2, dim=-1).values
    gap = top2[:, 0] - top2[:, 1]
    off = ra != xa
    return {
        "top1_agreement_pct": 100 * (~off).float().mean().item(),
        "mean_abs_logit_diff": d.mean().item(), "max_abs_logit_diff": d.max().item(),
        "mean_kl_ref_to_x": (lr.exp() * (lr - lx)).sum(-1).mean().item(),
        "mean_abs_top1_prob_diff": (lr.exp().max(-1).values - lx.exp().max(-1).values).abs().mean().item(),
        "median_ref_top2_gap_all": gap.median().item(),
        "median_ref_top2_gap_where_off": gap[off].median().item() if off.any() else None,
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-12b-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,8192")
    ap.add_argument("--keep", type=int, default=1024)
    ap.add_argument("--texts-dir", default="texts")
    ap.add_argument("--skip", default="", help="comma list of variant names to leave out")
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    os.makedirs(args.out, exist_ok=True)
    slug = args.model.rstrip("/").split("/")[-1]
    path = os.path.join(args.out, f"reference_fp32_{slug}.json")
    texts = read_texts(args.texts_dir)
    res = {"meta": {"model": args.model, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                    "transformers": pm.transformers.__version__, "keep": args.keep, "reference": REF,
                    "texts": {k: len(v) for k, v in texts.items()}},
           "runs": [], "vs_reference": [], "pairs": [], "verdict": [], "identical": []}

    def save():
        with open(path, "w") as f:
            json.dump(res, f, indent=1)

    ref, full, top = {}, {}, {}   # reference logits, logits kept for a bit-identity check, argmax per variant
    for dtype, impl, variants in PLAN:
        variants = [v for v in variants if v[0] not in skip]
        if not variants:
            continue
        if dtype != "fp32" and not ref:
            print("no fp32 reference, stopping", flush=True)
            break
        try:
            tok, model, load_s = pm.load(args.model, dtype, impl)
        except Exception as exc:  # noqa: BLE001
            res["runs"].append({"dtype": dtype, "impl": impl, "error": " ".join(str(exc).split())[:300]})
            print(dtype, impl, "load failed:", res["runs"][-1]["error"], flush=True)
            save()
            pm.free_gpu()
            continue
        print(f"loaded {dtype} {impl} in {load_s:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        ids_all = {k: tok(v, return_tensors="pt").input_ids for k, v in texts.items()}
        res["meta"]["tokens"] = {k: v.shape[1] for k, v in ids_all.items()}
        for name, fn in variants:
            if fn is not None:
                ALL_ATTENTION_FUNCTIONS.register("sdpa", fn)
                wp.MODE["sliding"] = wp.MODE["full"] = True
            for kind, n in itertools.product(texts, lengths):
                key = (kind, n)
                if ids_all[kind].shape[1] < n or (name != REF and key not in ref):
                    continue
                run = {"variant": name, "text": kind, "n": n}
                try:
                    ids = ids_all[kind][:, :n].to("cuda")
                    torch.cuda.reset_peak_memory_stats()
                    pm.sync()
                    t0 = time.perf_counter()
                    logits = model(input_ids=ids, logits_to_keep=args.keep).logits[0]
                    pm.sync()
                    run.update({"s": time.perf_counter() - t0, "peak_gib": torch.cuda.max_memory_allocated() / 2**30})
                    logits = logits.float().cpu()
                    assert torch.isfinite(logits).all(), "non-finite logits"
                except Exception as exc:  # noqa: BLE001
                    run["error"] = " ".join(str(exc).split())[:300]
                    res["runs"].append(run)
                    print(json.dumps(run), flush=True)
                    pm.free_gpu()
                    continue
                res["runs"].append(run)
                top[(name, *key)] = logits.argmax(-1)
                if name == REF:
                    ref[key] = logits
                else:
                    row = {"variant": name, "text": kind, "n": n, **against(ref[key], logits)}
                    res["vs_reference"].append(row)
                    print(json.dumps(row), flush=True)
                if name in SAME_AS.values():
                    full[(name, *key)] = logits
                if name in SAME_AS and (SAME_AS[name], *key) in full:
                    other = full.pop((SAME_AS[name], *key))
                    row = {"a": name, "b": SAME_AS[name], "text": kind, "n": n,
                           "max_abs_logit_diff": (logits - other).abs().max().item(),
                           "bit_identical": bool(torch.equal(logits, other))}
                    res["identical"].append(row)
                    print(json.dumps(row), flush=True)
                del logits
                save()
        del model
        pm.free_gpu()
    ALL_ATTENTION_FUNCTIONS.register("sdpa", original)

    names = sorted({k[0] for k in top})
    for (kind, n), (a, b) in itertools.product(sorted(ref), itertools.combinations(names, 2)):
        if (a, kind, n) in top and (b, kind, n) in top:
            res["pairs"].append({"text": kind, "n": n, "pair": f"{a} vs {b}",
                                 "top1_agreement_pct": 100 * (top[(a, kind, n)] == top[(b, kind, n)]).float().mean().item()})
    # where the two bf16 paths disagree, which one does the fp32 reference side with?
    for kind, n in sorted(ref):
        try:
            r, s, p = top[(REF, kind, n)], top[("bf16 sdpa", kind, n)], top[("bf16 patched", kind, n)]
        except KeyError:
            continue
        off = s != p
        row = {"text": kind, "n": n, "positions": int(off.numel()), "sdpa_and_patched_differ": int(off.sum()),
               "reference_sides_with_sdpa": int((off & (s == r)).sum()),
               "reference_sides_with_patched": int((off & (p == r)).sum()),
               "reference_sides_with_neither": int((off & (s != r) & (p != r)).sum())}
        res["verdict"].append(row)
        print(json.dumps(row), flush=True)
    save()
    print("written:", path)


if __name__ == "__main__":
    main()
