"""Measure a real language model on the GPU: tokens/s, memory, and where the time goes.

  single run:  python3 profile_model.py --model HuggingFaceTB/SmolLM2-135M
  sweep:       python3 profile_model.py --model ... --sweep [--base-dtype bf16] [--skip-dtypes fp32]
  profiler:    python3 profile_model.py --model ... --profile

Generation is a hand-written greedy loop with a KV cache, so prefill (the prompt)
and decode (one token at a time) can be timed separately. Output goes to
results/<gpu-name>/model_<model>_*.{json,txt}.
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# transformers 5 renamed the argument; 4.x only knows torch_dtype
DTYPE_ARG = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"

SAMPLE = (
    "Attention compares every token with every other token. For a sequence of N tokens "
    "that is N times N pairs, so doubling the context length means four times the work. "
    "A faster kernel makes each pair cheaper, but it does not reduce the number of pairs. "
    "Memory is a separate question: a naive implementation stores the full score matrix, "
    "a fused one keeps only a small tile of it at any moment. "
)


def gpu_dir_name():
    # same naming as run_all.sh
    try:
        name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
    except Exception:
        name = torch.cuda.get_device_name(0)
    return name.replace(" ", "_")


def sync():
    torch.cuda.synchronize()


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def load(model_id, dtype, attn):
    """Returns (tokenizer, model, seconds). No device_map: accelerate is not required."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, attn_implementation=attn, **{DTYPE_ARG: DTYPES[dtype]}
    )
    model.to("cuda").eval()
    sync()
    return tok, model, time.perf_counter() - t0


ALL_LOGITS = False  # --all-logits: output layer over every prompt position, as before 2026-10-03


def last_only(model):
    """model.generate asks the output layer for the last position only (logits_to_keep=1).
    Do the same here, otherwise prefill pays for prompt_tokens x vocabulary logits nobody reads."""
    import inspect
    if ALL_LOGITS or "logits_to_keep" not in inspect.signature(model.forward).parameters:
        return {}
    return {"logits_to_keep": 1}


def make_inputs(tok, prompt_tokens, batch):
    """The sample text repeated and cut to exactly prompt_tokens, same row for the whole batch."""
    ids = tok(SAMPLE, add_special_tokens=False)["input_ids"]
    ids = (ids * (prompt_tokens // len(ids) + 1))[:prompt_tokens]
    input_ids = torch.tensor([ids] * batch, device="cuda")
    return input_ids, torch.ones_like(input_ids)


@torch.no_grad()
def generate(model, input_ids, mask, new_tokens):
    """Greedy decoding. Returns (prefill seconds, decode seconds)."""
    sync()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, attention_mask=mask, use_cache=True, **last_only(model))
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    sync()
    t1 = time.perf_counter()

    past = out.past_key_values
    one = torch.ones((input_ids.shape[0], 1), dtype=mask.dtype, device=mask.device)
    for _ in range(new_tokens - 1):
        mask = torch.cat([mask, one], dim=1)
        out = model(input_ids=nxt, attention_mask=mask, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    sync()
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1


def measure(model, tok, batch, prompt_tokens, new_tokens, runs, warmups=1):
    """Median / min / max over runs; the warm-up runs are thrown away."""
    input_ids, mask = make_inputs(tok, prompt_tokens, batch)
    for _ in range(warmups):
        generate(model, input_ids, mask, new_tokens)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    prefill, decode = [], []
    for _ in range(runs):
        p, d = generate(model, input_ids, mask, new_tokens)
        prefill.append(p)
        decode.append(d)
    peak = torch.cuda.max_memory_allocated()
    dec_tps = [batch * (new_tokens - 1) / d for d in decode]
    pre_tps = [batch * prompt_tokens / p for p in prefill]
    return {
        "decode_tok_s": statistics.median(dec_tps),
        "decode_tok_s_min": min(dec_tps),
        "decode_tok_s_max": max(dec_tps),
        "prefill_ms": statistics.median(prefill) * 1e3,
        "prefill_tok_s": statistics.median(pre_tps),
        "total_s": statistics.median([p + d for p, d in zip(prefill, decode)]),
        "peak_mem_mb": peak / 2**20,           # weights + activations + KV cache
        "run_mem_mb": (peak - base) / 2**20,   # what generation adds on top of the weights
        "runs": runs,
    }


def run_variant(args, dtype, attn, batch, compile_):
    """One configuration, loaded fresh. Returns a result dict; never raises on OOM."""
    res = {"dtype": dtype, "attn": attn, "batch": batch, "compile": compile_}
    model = tok = None
    try:
        tok, model, load_s = load(args.model, dtype, attn)
        res["load_s"] = load_s
        res["weights_mb"] = torch.cuda.memory_allocated() / 2**20
        warmups = 1
        if compile_:
            # The KV cache grows every step, so shapes change; ask for dynamic shapes
            # and give the compiler two warm-up runs.
            model.forward = torch.compile(model.forward, dynamic=True)
            warmups = 2
        res.update(measure(model, tok, batch, args.prompt_tokens, args.new_tokens, args.runs, warmups))
        res["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a sweep must survive a failing variant
        res["status"] = "OOM" if is_oom(exc) else "failed"
        msg = " ".join(ln.strip() for ln in str(exc).splitlines() if ln.strip())
        res["error"] = (msg or type(exc).__name__)[:240]
    finally:
        del model, tok
        free_gpu()
    return res


def fmt_row(label, r, base=None):
    if r["status"] != "ok":
        return f"{label:<22} | {r['status']:>10} | {r.get('error', '')[:160]}"
    rel = f"x{r['decode_tok_s'] / base['decode_tok_s']:.2f}" if base and base["status"] == "ok" else "  -  "
    return (f"{label:<22} | {r['decode_tok_s']:8.1f} tok/s ({r['decode_tok_s_min']:.1f}-{r['decode_tok_s_max']:.1f}) "
            f"| {rel:>6} | prefill {r['prefill_ms']:8.1f} ms | peak {r['peak_mem_mb']:7.0f} MB "
            f"| run {r['run_mem_mb']:6.0f} MB | load {r['load_s']:5.1f} s")


def header(args):
    free, total = torch.cuda.mem_get_info()
    return (f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, transformers {transformers.__version__}, "
            f"{free / 2**20:.0f} MB free of {total / 2**20:.0f} MB\n"
            f"model {args.model}, prompt {args.prompt_tokens} tokens, {args.new_tokens} new tokens, "
            f"{args.runs} runs (median, min-max), greedy, KV cache"
            + (", logits for all prompt positions" if ALL_LOGITS else ""))


def sweep(args):
    """Change one knob at a time against the baseline."""
    b = dict(dtype=args.base_dtype, attn="sdpa", batch=1, compile_=False)
    skip = set(args.skip_dtypes.split(",")) if args.skip_dtypes else set()
    variants = [("baseline " + args.base_dtype + " sdpa b1", b)]
    variants.append(("attn eager", {**b, "attn": "eager"}))
    for d in DTYPES:
        if d != args.base_dtype and d not in skip:
            variants.append((f"dtype {d}", {**b, "dtype": d}))
    for n in (4, 16):
        variants.append((f"batch {n}", {**b, "batch": n}))
    if not args.no_compile:
        variants.append(("torch.compile", {**b, "compile_": True}))

    lines, results, base = [header(args)], [], None
    print(lines[0])
    for label, v in variants:
        r = run_variant(args, **v)
        r["label"] = label
        results.append(r)
        if base is None:
            base = r
        line = fmt_row(label, r, base)
        lines.append(line)
        print(line, flush=True)
    return lines, results


# ---------------------------------------------------------------- profiler

def block_tag(mod):
    """Profiler range name for a module, or None. Matched by class name: …Attention, …MLP,
    …GatedDeltaNet (Qwen3.5/3.8 linear-attention layers). Attention modules that know their
    layer type (Gemma 4: sliding window or full) get it appended."""
    cls = type(mod).__name__
    if cls.endswith("GatedDeltaNet"):
        return "block:deltanet"
    if cls.endswith("MLP"):
        return "block:mlp"
    if cls.endswith("Attention"):
        if hasattr(mod, "is_sliding"):
            return "block:attention:sliding" if mod.is_sliding else "block:attention:full"
        return "block:attention"
    return None


def add_module_ranges(model):
    """Wrap attention, DeltaNet and MLP blocks in profiler ranges, so their GPU time can be
    read off as one number each. Returns (hook handles, modules per tag)."""
    from collections import Counter
    handles, stack = [], []

    def pre(tag):
        def hook(_m, _a, _k=None):
            ctx = torch.profiler.record_function(tag)
            ctx.__enter__()
            stack.append(ctx)
        return hook

    def post(_m, _a, _o):
        stack.pop().__exit__(None, None, None)

    counts = Counter()
    for _name, mod in model.named_modules():
        tag = block_tag(mod)
        if tag:
            handles.append(mod.register_forward_pre_hook(pre(tag)))
            handles.append(mod.register_forward_hook(post))
            counts[tag] += 1
    return handles, counts


def profile(args):
    from collections import defaultdict
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile as torch_profile

    tok, model, _ = load(args.model, args.dtype, args.attn)
    input_ids, mask = make_inputs(tok, args.prompt_tokens, args.batch)
    generate(model, input_ids, mask, args.new_tokens)  # warm-up
    plain_ms = sum(generate(model, input_ids, mask, args.new_tokens)) * 1e3  # wall time without profiler
    handles, counts = add_module_ranges(model)

    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        generate(model, input_ids, mask, args.new_tokens)
        prof_ms = (time.perf_counter() - t0) * 1e3
    for h in handles:
        h.remove()

    # Raw events, not key_averages(): the averaged table merges the CPU-side and the
    # GPU-side copy of a module range, and the GPU-side one spans idle gaps.
    kernels = defaultdict(lambda: [0.0, 0])   # GPU kernels and memcpys by name
    ops = defaultdict(lambda: [0.0, 0.0, 0])  # operators: self GPU time, inclusive GPU time, calls
    blocks = defaultdict(float)               # module ranges: inclusive GPU time of what they launched
    for e in prof.events():
        on_gpu = e.device_type == DeviceType.CUDA
        if e.is_user_annotation:
            if not on_gpu:
                blocks[e.name] += e.device_time
        elif on_gpu:
            kernels[e.name][0] += e.device_time
            kernels[e.name][1] += 1
        else:
            ops[e.name][0] += e.self_device_time_total
            ops[e.name][1] += e.device_time
            ops[e.name][2] += 1

    kernel_us = sum(v[0] for v in kernels.values())
    attn_us = sum(v for k, v in blocks.items() if k.startswith("block:attention"))
    mlp_us, delta_us = blocks["block:mlp"], blocks["block:deltanet"]
    n_attn = sum(v for k, v in counts.items() if k.startswith("block:attention"))
    memcpy_us = sum(v[0] for k, v in kernels.items() if "memcpy" in k.lower())

    def pct(x):
        return 100.0 * x / kernel_us if kernel_us else 0.0

    named = ("aten::scaled_dot_product_attention", "aten::softmax", "aten::bmm", "aten::matmul",
             "aten::linear", "aten::cat", "aten::copy_")
    lines = [
        header(args),
        f"dtype {args.dtype}, attn {args.attn}, batch {args.batch}",
        "",
        f"wall time without profiler         {plain_ms:9.1f} ms",
        f"wall time under the profiler       {prof_ms:9.1f} ms",
        f"GPU kernel time, summed            {kernel_us / 1e3:9.1f} ms = {100 * kernel_us / 1e3 / plain_ms:5.1f} % of the unprofiled wall time",
        "  Approximate: kernel times come from the profiled run. The rest is time in which",
        "  the GPU waits for Python and the framework.",
        "",
        "Share of GPU kernel time by block (profiler ranges set by module hooks: "
        f"{n_attn} attention + {counts['block:deltanet']} DeltaNet + {counts['block:mlp']} MLP modules):",
        f"  attention blocks (q/k/v/o projections + the attention op)  {pct(attn_us):5.1f} %",
    ]
    for tag in sorted(k for k in counts if k.startswith("block:attention:")):
        lines.append(f"    of which {tag.split(':')[-1]:<8} ({counts[tag]:>2} modules)                        {pct(blocks[tag]):5.1f} %")
    if counts["block:deltanet"]:
        lines.append(f"  DeltaNet blocks                                            {pct(delta_us):5.1f} %")
    lines += [
        f"  MLP blocks                                                 {pct(mlp_us):5.1f} %",
        f"  everything else (embeddings, norms, LM head, KV cache)     {pct(kernel_us - attn_us - mlp_us - delta_us):5.1f} %",
        f"  CPU<->GPU memcpy (part of the lines above)                 {pct(memcpy_us):5.1f} %",
        "",
        "Selected operators, inclusive GPU time as share of kernel time:",
    ]
    for n in named:
        if n in ops:
            lines.append(f"  {n:<40} {pct(ops[n][1]):5.1f} %   ({ops[n][2]} calls)")
    lines += [
        "  Under 'eager' the attention matmul cannot be told apart by name from other matmuls;",
        "  only softmax can. The attention-block line above is the reliable number.",
        "",
        "Top operators by self GPU time:",
    ]
    for n, v in sorted(ops.items(), key=lambda kv: -kv[1][0])[:12]:
        if v[0] > 0:
            lines.append(f"  {n[:60]:<60} {v[0] / 1e3:9.1f} ms {pct(v[0]):5.1f} %  {v[2]:>6} calls")
    lines += ["", "Top GPU kernels:"]
    for n, v in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:12]:
        lines.append(f"  {n[:60]:<60} {v[0] / 1e3:9.1f} ms {pct(v[0]):5.1f} %  {v[1]:>6} calls")

    summary = {
        "wall_ms": plain_ms, "wall_profiled_ms": prof_ms, "gpu_kernel_ms": kernel_us / 1e3,
        "gpu_busy_pct": 100 * kernel_us / 1e3 / plain_ms,
        "attention_block_pct": pct(attn_us), "mlp_block_pct": pct(mlp_us), "memcpy_pct": pct(memcpy_us),
        "deltanet_block_pct": pct(delta_us),
        "block_pct": {k: pct(v) for k, v in blocks.items()}, "block_modules": dict(counts),
        "operators_inclusive_pct": {n: pct(ops[n][1]) for n in named if n in ops},
        "dtype": args.dtype, "attn": args.attn, "batch": args.batch,
    }
    del model
    free_gpu()
    return lines, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", choices=DTYPES, default="fp32")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--base-dtype", choices=DTYPES, default="fp32", help="baseline dtype of the sweep")
    ap.add_argument("--skip-dtypes", default="", help="comma list, e.g. fp32 for models too large for it")
    ap.add_argument("--no-compile", action="store_true", help="leave torch.compile out of the sweep")
    ap.add_argument("--all-logits", action="store_true",
                    help="compute logits for every prompt position in prefill (behaviour of the first measurements)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global ALL_LOGITS
    ALL_LOGITS = args.all_logits

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", gpu_dir_name())
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, "model_" + args.model.split("/")[-1])

    if args.sweep:
        lines, data = sweep(args)
        kind = "sweep"
    elif args.profile:
        lines, data = profile(args)
        kind = f"profile_{args.dtype}_{args.attn}"
        print("\n".join(lines))
    else:
        print(header(args))
        r = run_variant(args, args.dtype, args.attn, args.batch, args.compile)
        label = f"{args.dtype} {args.attn} b{args.batch}" + (" compile" if args.compile else "")
        lines, data = [header(args), fmt_row(label, r)], r
        # dtype, attn, batch and compile in the name: variants used to overwrite each other
        kind = f"run_{args.dtype}_{args.attn}" + (f"_b{args.batch}" if args.batch != 1 else "") \
            + ("_compile" if args.compile else "")
        print(lines[1])

    with open(f"{stem}_{kind}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    meta = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens, "all_logits": ALL_LOGITS}
    with open(f"{stem}_{kind}.json", "w") as f:
        json.dump({"meta": meta, "data": data}, f, indent=2)
    print(f"written: {stem}_{kind}.txt / .json")


if __name__ == "__main__":
    main()
