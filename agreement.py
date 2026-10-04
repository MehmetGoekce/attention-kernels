"""How far do the patched attention calls change the model's predictions? Natural text, many positions.
For each prompt length: logits of the last KEEP positions, original versus each variant of window_patch.py.
Also original versus original, to see whether the baseline repeats itself exactly."""
import glob
import json
import sys

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import profile_model as pm
import window_patch as wp

model_id, out = sys.argv[1], sys.argv[2]
lengths = [int(x) for x in sys.argv[3].split(",")]
dtype = sys.argv[4] if len(sys.argv) > 4 else "bf16"
KEEP = int(__import__("os").environ.get("KEEP", "1024"))
text = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob("/usr/share/common-licenses/*"))
                 if not f.endswith(("GPL", "LGPL", "GFDL")))
tok, model, _ = pm.load(model_id, dtype, "sdpa")
ALL_ATTENTION_FUNCTIONS.register("sdpa", wp.patched)
all_ids = tok(text, return_tensors="pt").input_ids
print("natural text:", all_ids.shape[1], "tokens", flush=True)
rows = []
with torch.no_grad():
    for n in lengths:
        if all_ids.shape[1] < n:
            print("text too short for", n)
            continue
        ids = all_ids[:, :n].to("cuda")

        def logits(sl, fu):
            wp.MODE["sliding"], wp.MODE["full"] = sl, fu
            return model(input_ids=ids, logits_to_keep=KEEP).logits[0].float()

        ref = logits(False, False)
        top = ref.argmax(-1)
        for name, sl, fu in (("original again", False, False), ("sliding layers windowed", True, False),
                             ("full layers without mask", False, True), ("both", True, True)):
            lg = logits(sl, fu)
            d = (lg - ref).abs()
            row = {"n": n, "positions": KEEP, "variant": name, "dtype": dtype,
                   "top1_agreement_pct": 100 * (lg.argmax(-1) == top).float().mean().item(),
                   "max_abs_logit_diff": d.max().item(), "mean_abs_logit_diff": d.mean().item(),
                   "logit_scale": ref.abs().max().item(),
                   # how close are the cases that flipped? gap between the two best original logits there
                   "median_top2_gap_where_flipped": None}
            flipped = lg.argmax(-1) != top
            if flipped.any():
                t2 = ref[flipped].topk(2, dim=-1).values
                row["median_top2_gap_where_flipped"] = (t2[:, 0] - t2[:, 1]).median().item()
            row["median_top2_gap_all"] = (lambda t: (t[:, 0] - t[:, 1]).median().item())(ref.topk(2, dim=-1).values)
            rows.append(row)
            print(json.dumps(row), flush=True)
            del lg, d
        del ref
        pm.free_gpu()
json.dump(rows, open(f"{out}/agreement_{dtype}.json", "w"), indent=1)
print("agreement done")
