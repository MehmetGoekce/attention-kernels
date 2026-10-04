"""Triangulation: three implementations of the same attention maths in bf16 on natural text.
  sdpa      transformers as shipped (mask, memory-efficient kernel)
  patched   window_patch.py, both changes
  eager     transformers' step-by-step attention in plain PyTorch
Pairwise top-1 agreement and logit differences over the last KEEP positions."""
import glob
import itertools
import json
import os
import sys

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import profile_model as pm
import window_patch as wp

model_id, out = sys.argv[1], sys.argv[2]
lengths = [int(x) for x in sys.argv[3].split(",")]
KEEP = int(os.environ.get("KEEP", "1024"))
text = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob("/usr/share/common-licenses/*"))
                 if not f.endswith(("GPL", "LGPL", "GFDL")))
rows, store = [], {}
with torch.no_grad():
    for impl in ("sdpa", "eager"):
        tok, model, _ = pm.load(model_id, "bf16", impl)
        if impl == "sdpa":
            ALL_ATTENTION_FUNCTIONS.register("sdpa", wp.patched)
        all_ids = tok(text, return_tensors="pt").input_ids
        for n in lengths:
            ids = all_ids[:, :n].to("cuda")
            for name, on in ((("sdpa", False), ("patched", True)) if impl == "sdpa" else (("eager", False),)):
                wp.MODE["sliding"] = wp.MODE["full"] = on
                try:
                    store[(n, name)] = model(input_ids=ids, logits_to_keep=KEEP).logits[0].float().cpu()
                except Exception as exc:  # noqa: BLE001
                    print(n, name, "failed:", " ".join(str(exc).split())[:200], flush=True)
                    pm.free_gpu()
        del model
        pm.free_gpu()
for n in lengths:
    for a, b in itertools.combinations(("sdpa", "patched", "eager"), 2):
        if (n, a) not in store or (n, b) not in store:
            continue
        x, y = store[(n, a)], store[(n, b)]
        d = (x - y).abs()
        row = {"n": n, "pair": f"{a} vs {b}", "positions": KEEP,
               "top1_agreement_pct": 100 * (x.argmax(-1) == y.argmax(-1)).float().mean().item(),
               "mean_abs_logit_diff": d.mean().item(), "max_abs_logit_diff": d.max().item(),
               # the same comparison on probabilities, which is what sampling sees
               "mean_abs_top1_prob_diff": (x.softmax(-1).max(-1).values - y.softmax(-1).max(-1).values).abs().mean().item()}
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(f"{out}/agreement_triangle_bf16.json", "w"), indent=1)
print("triangle done")
