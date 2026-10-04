"""Kernel-level profile of a language model: which GPU kernels take the time, and what
the hardware counters say about the biggest ones.

  stage 1:  python3 profile_kernels.py --model google/gemma-4-12b-it --dtype bf16 --stage torch
  stage 2:  python3 profile_kernels.py --model google/gemma-4-12b-it --dtype bf16 --stage ncu
  re-parse: python3 profile_kernels.py --model ... --stage parse

Stage 1 runs torch.profiler and lists the GPU kernels by share of kernel time, separately
for prefill and decode and for each prompt length in --cases. Every kernel is attributed to
the module that launched it (attention, DeltaNet, MLP, other) and to the PyTorch operator.

Stage 2 reads the stage-1 result, picks the top kernel families per case and phase, and runs
Nsight Compute on this same script (--stage workload) with a kernel-name filter and a launch
limit. A failing ncu run is recorded and the remaining runs still happen.

Output goes to results/<gpu-name>/kernels_<model>_* and ncu_<model>_*.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

import torch

import profile_model as pm

PHASES = ("prefill", "decode")
# Sections for stage 2. Fewer sections mean fewer replay passes per profiled launch.
NCU_SECTIONS = ("SpeedOfLight", "SpeedOfLight_RooflineChart", "MemoryWorkloadAnalysis",
                "ComputeWorkloadAnalysis", "SchedulerStats", "WarpStateStats", "Occupancy", "LaunchStats")


# ---------------------------------------------------------------- kernel names

def strip_groups(s, open_ch, close_ch):
    """Remove every bracketed group, nested ones included."""
    out, depth = [], 0
    for ch in s:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return "".join(out)


def family(name):
    """Function name without return type, template arguments and parameter list:
    'void at::native::elementwise_kernel<128, 4, ...>(int, ...)' -> 'at::native::elementwise_kernel'.
    Kernels that differ only in template arguments share a family."""
    s = name.replace("(anonymous namespace)", "{anon}")
    s = strip_groups(strip_groups(s, "<", ">"), "(", ")").strip()
    s = s.split(" ")[-1] if s else name
    return s.replace("{anon}", "(anonymous namespace)") or name


def ncu_token(fam):
    """The part of a family name used in the ncu filter: the last two name components,
    without anonymous namespaces."""
    parts = [p for p in fam.split("::") if p and p != "(anonymous namespace)"]
    return "::".join(parts[-2:]) if parts else fam


def kid(name):
    return hashlib.sha1(name.encode()).hexdigest()[:6]


def norm(name):
    """Key for matching a kernel between torch.profiler and Nsight Compute. The two demangle
    differently (namespaces dropped, true/false as 1/0, parameter list as T1::Params), so the key
    is the last component of the function name plus the start of its template arguments."""
    fam = family(name)
    comp = [p for p in fam.split("::") if p and p != "(anonymous namespace)"][-1]
    args = ""
    i = name.find(comp + "<")
    if i >= 0:
        depth, j = 0, i + len(comp)
        for j in range(i + len(comp), len(name)):
            depth += name[j] == "<"
            depth -= name[j] == ">"
            if depth == 0:
                break
        args = name[i + len(comp) + 1:j]
    args = re.sub(r"\((?:int|bool|unsigned long|unsigned int|long)\)", "", args)
    args = re.sub(r"\s+", "", args).replace("true", "1").replace("false", "0")
    args = re.sub(r"(?:at::native::|at::|cutlass::arch::|cutlass::|arch::|\(anonymousnamespace\)::|<unnamed>::)", "", args)
    return comp + "<" + args[:70]


# ---------------------------------------------------------------- generation, split in two

@torch.no_grad()
def prefill(model, input_ids, mask):
    out = model(input_ids=input_ids, attention_mask=mask, use_cache=True, **pm.last_only(model))
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    pm.sync()
    return nxt, out.past_key_values, mask


@torch.no_grad()
def decode(model, nxt, past, mask, steps):
    one = torch.ones((nxt.shape[0], 1), dtype=mask.dtype, device=mask.device)
    for _ in range(steps):
        mask = torch.cat([mask, one], dim=1)
        out = model(input_ids=nxt, attention_mask=mask, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    pm.sync()
    return nxt, past, mask


@torch.no_grad()
def gen_builtin(model, input_ids, mask, new_tokens):
    """Fallback for models whose cache the hand-written loop cannot drive."""
    model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=new_tokens,
                   min_new_tokens=new_tokens, do_sample=False)
    pm.sync()


def timed(fn):
    pm.sync()
    t0 = time.perf_counter()
    r = fn()
    pm.sync()
    return r, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------- stage 1: torch.profiler

def collect(prof):
    """Per kernel name: time, calls, launching block and operator. Each GPU kernel hangs on
    exactly one CPU-side event (the launch); its ancestors give the module range and the op."""
    from torch.autograd import DeviceType
    kern = {}
    for e in prof.events():
        if e.device_type == DeviceType.CUDA or not e.kernels:
            continue
        block, op, shapes, p = "other", None, None, e
        while p is not None:
            if p.is_user_annotation:
                if p.name.startswith("block:") and block == "other":
                    block = p.name[6:]
            elif p.name.startswith("aten::") and op is None:
                op, shapes = p.name, (str(p.input_shapes) if p.input_shapes else None)
            p = p.cpu_parent
        for k in e.kernels:
            d = kern.setdefault(k.name, {"us": 0.0, "calls": 0, "blocks": Counter(), "ops": Counter(),
                                         "shapes": Counter(), "max_us": 0.0})
            d["us"] += k.duration
            d["calls"] += 1
            d["max_us"] = max(d["max_us"], k.duration)
            d["blocks"][block] += k.duration
            d["ops"][op or "(no aten op)"] += k.duration
            if shapes:
                d["shapes"][shapes] += k.duration
    return kern


def summarize(kern, wall_ms):
    total = sum(d["us"] for d in kern.values()) or 1.0
    rows = []
    for name, d in sorted(kern.items(), key=lambda kv: -kv[1]["us"]):
        rows.append({
            "id": kid(name), "name": name, "family": family(name),
            "ms": d["us"] / 1e3, "pct": 100 * d["us"] / total, "calls": d["calls"],
            "mean_us": d["us"] / d["calls"], "max_us": d["max_us"],
            "blocks_pct": {b: 100 * v / d["us"] for b, v in d["blocks"].most_common()} if d["us"] else {},
            "ops_pct": {o: 100 * v / d["us"] for o, v in d["ops"].most_common(3)} if d["us"] else {},
            "top_shapes": [s for s, _ in d["shapes"].most_common(2)],
        })
    fams = defaultdict(lambda: {"ms": 0.0, "calls": 0, "variants": 0, "blocks": Counter()})
    blocks = Counter()
    for r in rows:
        f = fams[r["family"]]
        f["ms"] += r["ms"]
        f["calls"] += r["calls"]
        f["variants"] += 1
        for b, p in r["blocks_pct"].items():
            f["blocks"][b] += p * r["ms"] / 100
            blocks[b] += p * r["ms"] / 100
    fam_rows = [{"family": k, "ncu_token": ncu_token(k), "ms": v["ms"], "pct": 100 * v["ms"] / (total / 1e3),
                 "calls": v["calls"], "variants": v["variants"],
                 "blocks_pct": {b: 100 * x / v["ms"] for b, x in v["blocks"].most_common()} if v["ms"] else {}}
                for k, v in sorted(fams.items(), key=lambda kv: -kv[1]["ms"])]
    return {
        "wall_ms": wall_ms, "kernel_ms": total / 1e3,
        "gpu_busy_pct": 100 * total / 1e3 / wall_ms if wall_ms else None,
        "blocks_pct": {b: 100 * v / (total / 1e3) for b, v in blocks.most_common()},
        "families": fam_rows, "kernels": rows,
    }


def fmt_blocks(bp, n=3):
    return ", ".join(f"{b} {p:.0f}%" for b, p in list(bp.items())[:n])


def phase_lines(title, s, top):
    busy = f"{s['gpu_busy_pct']:.1f} %" if s["gpu_busy_pct"] is not None else "n/a"
    lines = [
        f"--- {title}",
        f"wall time without profiler {s['wall_ms']:10.1f} ms | GPU kernel time under the profiler {s['kernel_ms']:10.1f} ms "
        f"({busy} of the wall time; approximate, two different runs)",
        "share of kernel time by launching module: " + ", ".join(f"{b} {p:.1f} %" for b, p in s["blocks_pct"].items()),
        "",
        "kernel families (same function, any template arguments):",
        f"  {'share':>7} {'ms':>10} {'calls':>7} {'var':>4}  {'family':<58} launched from",
    ]
    for f in s["families"][:top]:
        lines.append(f"  {f['pct']:6.1f}% {f['ms']:10.2f} {f['calls']:7d} {f['variants']:4d}  {f['family'][:58]:<58} {fmt_blocks(f['blocks_pct'])}")
    lines += ["", "single kernels (full name in the .json, looked up by id):",
              f"  {'share':>7} {'ms':>10} {'calls':>7} {'mean us':>9} {'max us':>9}  {'id':<6} {'name':<70} op / module"]
    for r in s["kernels"][:top]:
        op = next(iter(r["ops_pct"]), "")
        short = r["name"].replace("void ", "", 1)[:70]
        lines.append(f"  {r['pct']:6.1f}% {r['ms']:10.2f} {r['calls']:7d} {r['mean_us']:9.1f} {r['max_us']:9.1f}  {r['id']:<6} {short:<70} {op} / {fmt_blocks(r['blocks_pct'], 2)}")
        if r["top_shapes"]:
            lines.append(f"  {'':>7} {'':>10} {'':>7} {'':>9} {'':>9}  {'':<6} input shapes of the op: {r['top_shapes'][0][:110]}")
    return lines + [""]


def stage_torch(args, stem):
    from torch.profiler import ProfilerActivity, profile as torch_profile
    tok, model, load_s = pm.load(args.model, args.dtype, args.attn)
    handles, counts = pm.add_module_ranges(model)
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    head = [pm.header(args).split("\n")[0],
            f"model {args.model} ({type(model).__name__}), dtype {args.dtype}, attn {args.attn}, batch {args.batch}, "
            f"greedy, {'hand-written KV-cache loop' if args.loop == 'manual' else 'model.generate'}",
            "module ranges: " + ", ".join(f"{v} x {k[6:]}" for k, v in sorted(counts.items())), ""]
    for n in args.case_list:
        res = {"prompt_tokens": n, "new_tokens": args.new_tokens, "loop": args.loop, "status": "ok", "phases": {}}
        lines = head + [f"=== prompt {n} tokens, {args.new_tokens} new tokens"]
        try:
            ids, mask = pm.make_inputs(tok, n, args.batch)
            steps = args.new_tokens - 1
            if args.loop == "manual":
                decode(model, *prefill(model, ids, mask), steps)          # warm-up
                walls = {"prefill": [], "decode": []}
                for _ in range(args.runs):
                    st, ms = timed(lambda: prefill(model, ids, mask))
                    walls["prefill"].append(ms)
                    _, ms = timed(lambda: decode(model, *st, steps))
                    walls["decode"].append(ms)
                    del st
                with torch_profile(activities=acts, record_shapes=True) as prof:
                    st = prefill(model, ids, mask)
                res["phases"]["prefill"] = summarize(collect(prof), statistics.median(walls["prefill"]))
                with torch_profile(activities=acts, record_shapes=True) as prof:
                    decode(model, *st, steps)
                del st
                res["phases"]["decode"] = summarize(collect(prof), statistics.median(walls["decode"]))
                titles = {"prefill": f"prefill ({n} tokens in one forward pass)",
                          "decode": f"decode ({steps} steps, one token each)"}
            else:
                gen_builtin(model, ids, mask, args.new_tokens)            # warm-up
                w1 = statistics.median(timed(lambda: gen_builtin(model, ids, mask, 1))[1] for _ in range(args.runs))
                wn = statistics.median(timed(lambda: gen_builtin(model, ids, mask, args.new_tokens))[1] for _ in range(args.runs))
                with torch_profile(activities=acts, record_shapes=True) as prof:
                    gen_builtin(model, ids, mask, 1)
                res["phases"]["prefill"] = summarize(collect(prof), w1)
                with torch_profile(activities=acts, record_shapes=True) as prof:
                    gen_builtin(model, ids, mask, args.new_tokens)
                res["phases"]["generate"] = summarize(collect(prof), wn)
                titles = {"prefill": f"model.generate with 1 new token (prefill, {n} tokens)",
                          "generate": f"model.generate with {args.new_tokens} new tokens (prefill + decode, not separated)"}
            for ph, s in res["phases"].items():
                lines += phase_lines(titles[ph], s, args.top)
            res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        except Exception as exc:  # noqa: BLE001 - the next case must still run
            res["status"] = "OOM" if pm.is_oom(exc) else "failed"
            res["error"] = " ".join(str(exc).split())[:400] or type(exc).__name__
            lines.append(f"{res['status']}: {res['error']}")
            pm.free_gpu()
        meta = {"model": args.model, "model_class": type(model).__name__, "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "transformers": pm.transformers.__version__, "dtype": args.dtype,
                "attn": args.attn, "batch": args.batch, "module_ranges": dict(counts)}
        with open(f"{stem}_p{n}.json", "w") as f:
            json.dump({"meta": meta, "data": res}, f, indent=1)
        with open(f"{stem}_p{n}.txt", "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"written: {stem}_p{n}.txt / .json", flush=True)
    for h in handles:
        h.remove()


# ---------------------------------------------------------------- stage 2: the process ncu wraps

def stage_workload(args):
    """Load, warm up briefly, then run exactly one phase inside a cudaProfilerStart/Stop range."""
    tok, model, _ = pm.load(args.model, args.dtype, args.attn)
    ids, mask = pm.make_inputs(tok, args.prompt_tokens, args.batch)
    if not args.no_warmup:
        w_ids, w_mask = pm.make_inputs(tok, 16, args.batch)
        decode(model, *prefill(model, w_ids, w_mask), 1)
    cudart = torch.cuda.cudart()
    if args.phase == "prefill":
        cudart.cudaProfilerStart()
        prefill(model, ids, mask)
        cudart.cudaProfilerStop()
    else:
        st = prefill(model, ids, mask)
        cudart.cudaProfilerStart()
        decode(model, *st, args.ncu_decode_steps)
        cudart.cudaProfilerStop()
    print(f"workload done: {args.phase}, prompt {args.prompt_tokens}", flush=True)


# ---------------------------------------------------------------- stage 2: parsing ncu output

DUR_MS = {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0, "s": 1e3, "second": 1e3}
WANTED = {
    "Duration": "duration", "Memory Throughput": "mem_pct", "DRAM Throughput": "dram_pct",
    "L1/TEX Cache Throughput": "l1_pct", "L2 Cache Throughput": "l2_pct", "Compute (SM) Throughput": "sm_pct",
    "Theoretical Occupancy": "occ_theo_pct", "Achieved Occupancy": "occ_pct", "Grid Size": "grid",
    "Block Size": "block", "Registers Per Thread": "regs", "Issue Slots Busy": "issue_busy_pct",
    "Warp Cycles Per Issued Instruction": "warp_cycles_per_inst", "No Eligible": "no_eligible_pct",
    "L1/TEX Hit Rate": "l1_hit_pct", "L2 Hit Rate": "l2_hit_pct",
}
HEADER = re.compile(r"^  (\S.*), Context \d+, Stream \d+, Device \d+, CC [\d.]+\s*$")
GRID = re.compile(r"\s*\(\d+(?:, ?\d+)*\)x\(\d+(?:, ?\d+)*\)$")


def parse_ncu_text(text):
    """Nsight Compute 'details' page -> one dict per profiled launch."""
    launches, cur, section, rule = [], None, None, None

    def close_rule():
        nonlocal rule
        if cur is None or rule is None:
            rule = None
            return
        t = " ".join(rule.split())
        m = re.search(r"achieved (\d+(?:\.\d+)?)% of\s+this device's fp32 peak", t)
        if m:
            cur["fp32_peak_pct"] = float(m.group(1))
        m = re.search(r"being stalled (.+?)\. .*?represents about (\d+(?:\.\d+)?)% of the total average of (\d+(?:\.\d+)?) cycles", t)
        if m and float(m.group(2)) > cur.get("stall_pct", 0):
            cur["stall"], cur["stall_pct"], cur["stall_total_cycles"] = m.group(1), float(m.group(2)), float(m.group(3))
        rule = None

    for line in text.splitlines():
        m = HEADER.match(line)
        if m:
            close_rule()
            cur = {"name": GRID.sub("", m.group(1)), "launch": m.group(1)}
            launches.append(cur)
            section = None
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("Section: "):
            close_rule()
            section = s[9:]
            continue
        if re.match(r"^(INF|OPT|WRN)\s", s):
            close_rule()
            rule = s[3:]
            continue
        if not s or set(s) <= set("- "):
            if not s:
                close_rule()
            continue
        if rule is not None:
            rule += " " + s
            continue
        cols = re.split(r"\s{2,}", s)
        key = WANTED.get(cols[0])
        if key and len(cols) >= 2:
            try:
                val = float(cols[-1].replace(",", ""))
            except ValueError:
                continue
            if key == "mem_pct" and not (len(cols) == 3 and cols[1] == "%"):
                continue  # the same label exists in Gbyte/s in another section
            if key == "duration":
                unit = cols[1] if len(cols) == 3 else "ms"
                cur["duration_ms"] = val * DUR_MS.get(unit, 1.0)
            else:
                cur[key] = val
    close_rule()
    return launches


UNITS = (("sm_pct", "Compute (SM)"), ("dram_pct", "DRAM"), ("l1_pct", "L1/TEX"), ("l2_pct", "L2"))


def aggregate_ncu(launches, stage1_phase):
    """Group profiled launches by kernel; percentages are averaged with the launch duration as weight."""
    known = {norm(k["name"]): k for k in (stage1_phase or {}).get("kernels", [])}
    fam_pct = {f["family"]: f["pct"] for f in (stage1_phase or {}).get("families", [])}
    groups = defaultdict(list)
    for la in launches:
        groups[la["name"]].append(la)
    rows = []
    for name, ls in groups.items():
        w = [la.get("duration_ms", 0.0) for la in ls]
        tot = sum(w)

        def wavg(key):
            pairs = [(la[key], x) for la, x in zip(ls, w) if key in la]
            den = sum(x for _, x in pairs)
            return sum(v * x for v, x in pairs) / den if den else None

        stalls = Counter()
        for la, x in zip(ls, w):
            stalls[la.get("stall", "(no stall rule fired)")] += x
        top_stall, top_w = stalls.most_common(1)[0]
        stall_pcts = [la["stall_pct"] for la in ls if la.get("stall") == top_stall]
        s1 = known.get(norm(name))
        fam_key = norm(name).split("<")[0]
        fam_by_comp = {norm(f["family"]).split("<")[0]: f["pct"] for f in (stage1_phase or {}).get("families", [])}
        row = {
            "name": name, "family": family(name), "launches": len(ls), "ncu_ms": tot,
            "ncu_ms_min": min(w), "ncu_ms_max": max(w),
            "torch_pct": s1["pct"] if s1 else None, "torch_id": s1["id"] if s1 else None,
            "family_torch_pct": fam_pct.get(family(name), fam_by_comp.get(fam_key)),
            "torch_ms": s1["ms"] if s1 else None, "torch_calls": s1["calls"] if s1 else None,
            "torch_blocks_pct": s1["blocks_pct"] if s1 else None,
            "fp32_peak_pct": wavg("fp32_peak_pct"), "occ_pct": wavg("occ_pct"), "occ_theo_pct": wavg("occ_theo_pct"),
            "issue_busy_pct": wavg("issue_busy_pct"), "no_eligible_pct": wavg("no_eligible_pct"),
            "warp_cycles_per_inst": wavg("warp_cycles_per_inst"), "mem_pct": wavg("mem_pct"),
            "top_stall": top_stall, "top_stall_time_share_pct": 100 * top_w / tot if tot else None,
            "top_stall_pct_of_warp_cycles": statistics.mean(stall_pcts) if stall_pcts else None,
            "grids": [f"{g:.0f}" for g, _ in Counter(la.get("grid") for la in ls if "grid" in la).most_common(3)],
        }
        for key, _label in UNITS:
            row[key] = wavg(key)
        best = max(((row[k], lab) for k, lab in UNITS if row[k] is not None), default=(None, None))
        row["highest_unit"] = best[1]
        rows.append(row)
    rows.sort(key=lambda r: -(r["family_torch_pct"] or 0) - (r["torch_pct"] or 0) / 1e3 - r["ncu_ms"] / 1e9)
    return rows


def f1(v, w=6):
    return f"{v:{w}.1f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def ncu_lines(title, rows, note):
    lines = [f"--- {title}", note,
             f"  {'torch%':>6} {'fam%':>6} {'n':>5} {'ncu ms':>9} | {'SM%':>6} {'DRAM%':>6} {'L1%':>6} {'L2%':>6} {'highest':<12} "
             f"| {'fp32pk%':>7} {'occ%':>6} {'theo%':>6} {'slots%':>6} | kernel / top stall reason"]
    for r in rows:
        lines.append(f"  {f1(r['torch_pct'])} {f1(r['family_torch_pct'])} {r['launches']:5d} {r['ncu_ms']:9.2f} | {f1(r['sm_pct'])} {f1(r['dram_pct'])} "
                     f"{f1(r['l1_pct'])} {f1(r['l2_pct'])} {(r['highest_unit'] or '-'):<12} | {f1(r['fp32_peak_pct'], 7)} {f1(r['occ_pct'])} "
                     f"{f1(r['occ_theo_pct'])} {f1(r['issue_busy_pct'])} | {r['name'][:90]}")
        stall = r["top_stall"]
        if r["top_stall_pct_of_warp_cycles"] is not None:
            stall += f" ({r['top_stall_pct_of_warp_cycles']:.0f} % of warp cycles between instructions; launches with this reason = {r['top_stall_time_share_pct']:.0f} % of profiled time)"
        lines.append(f"  {'':>6} {'':>6} {'':>5} {'':>9} | grid sizes {', '.join(r['grids']) or '-'}; stall: {stall}")
    return lines + [""]


LEGEND = [
    "Columns: torch% = share of GPU kernel time of this exact kernel in stage 1 (torch.profiler); fam% = share of its family;",
    "n = launches profiled by ncu; ncu ms = their summed duration under ncu (GPU clocks locked to base, so not comparable to stage 1);",
    "SM/DRAM/L1/L2 = throughput in % of the peak of that unit, weighted by launch duration; highest = the unit with the highest value;",
    "fp32pk% = share of the fp32 peak reported by the roofline rule (counts fp32 instructions; for bf16 tensor-core kernels read with care);",
    "occ = achieved, theo = theoretical occupancy; slots% = issue slots busy. These are counter values, not explanations.", "",
]


# ---------------------------------------------------------------- stage 2: running ncu

def find_ncu(args):
    return args.ncu or shutil.which("ncu") or "/usr/local/cuda/bin/ncu"


def sudo_prefix(args):
    if args.sudo == "no" or os.geteuid() == 0:
        return []
    if args.sudo == "auto" and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        return []
    # root must use the same model cache and see the same GPU selection
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    env = ["env", f"HF_HOME={hf_home}", "HF_HUB_OFFLINE=1", f"PATH={os.environ.get('PATH', '')}"]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        env.append(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
    return ["sudo"] + env


def pick_families(phase, args):
    # Small bookkeeping kernels (masks, copies) come by the hundred and each profiled launch costs
    # seconds once a large model sits on the GPU, so they can be kept out of the filter.
    skip = re.compile(args.exclude_families) if args.exclude_families else None
    fams = [f for f in phase["families"] if f["pct"] >= args.min_pct and not (skip and skip.search(f["family"]))]
    return fams[:args.ncu_top]


def run_logged(cmd, log, timeout):
    """Run, write stdout+stderr to log. Returns (status, seconds)."""
    t0 = time.perf_counter()
    try:
        with open(log, "w") as f:
            f.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        status = "ok" if rc == 0 else f"exit {rc}"
    except subprocess.TimeoutExpired:
        status = f"timeout after {timeout} s"
    except Exception as exc:  # noqa: BLE001 - one failing run must not stop the others
        status = f"error: {type(exc).__name__}: {exc}"
    return status, time.perf_counter() - t0


def ncu_one(args, stem, n, phase_name, s1, mode):
    """One ncu run for one case and phase. Returns a result dict; never raises."""
    phase = s1["phases"][phase_name]
    steps_s1 = max(s1["new_tokens"] - 1, 1)
    scale = 1.0 if phase_name == "prefill" else args.ncu_decode_steps / steps_s1
    if args.kernel_regex:
        # hand-picked kernels: the regex is matched against the demangled name as ncu prints it
        fams, regex = [], args.kernel_regex
        expected = count = args.max_launches
    else:
        fams = pick_families(phase, args)
        tokens = sorted({f["ncu_token"] for f in fams})
        regex = ".*(" + "|".join(re.escape(t) for t in tokens) + ").*"
        # expected matching launches in the profiled range, from the stage-1 call counts
        expected = round(sum(f["calls"] for f in phase["families"] if f["ncu_token"] in tokens) * scale)
        count = max(1, min(expected, args.max_launches))
    base = f"{stem}_p{n}_{phase_name}"
    res = {"prompt_tokens": n, "phase": phase_name, "regex": regex, "families": [f["family"] for f in fams],
           "expected_launches": expected, "launch_limit": count, "range_mode": mode}

    ncu = find_ncu(args)
    # `timeout` sits behind sudo, so that root ends ncu and the python process when a run hangs;
    # a model left on the GPU would make every following run fail
    cmd = sudo_prefix(args) + ["timeout", "-k", "20", str(args.ncu_timeout),
                               ncu, "--target-processes", "all", "--kernel-name-base", "demangled",
                               "-k", "regex:" + regex, "-c", str(count), "-o", base, "-f"]
    for sec in NCU_SECTIONS + tuple(args.extra_sections):
        cmd += ["--section", sec]
    work = [sys.executable, os.path.abspath(__file__), "--stage", "workload", "--model", args.model,
            "--dtype", args.dtype, "--attn", args.attn, "--batch", str(args.batch), "--phase", phase_name,
            "--prompt-tokens", str(n), "--ncu-decode-steps", str(args.ncu_decode_steps)]
    if args.all_logits:
        work.append("--all-logits")
    if mode == "start-stop":
        cmd += ["--profile-from-start", "off"]
    else:
        # No profiler range: count launches from process start. Without a warm-up the launches before
        # the phase are exactly the prefill launches, whose number stage 1 has counted.
        cmd += ["--disable-profiler-start-stop"]
        work += ["--no-warmup"]
        if phase_name == "decode":
            pre = s1["phases"]["prefill"]["families"]
            skip = sum(f["calls"] for f in pre if re.fullmatch(regex, f["family"]))
            cmd += ["--launch-skip", str(skip)]
            res["launch_skip"] = skip
    res["status"], res["seconds"] = run_logged(cmd + work, base + ".log", args.ncu_timeout + 90)
    if res["status"] in ("exit 124", "exit 137"):
        res["status"] = f"timeout after {args.ncu_timeout} s"

    rep = base + ".ncu-rep"
    if os.path.exists(rep):
        if sudo_prefix(args):  # the report was written by root
            subprocess.run(["sudo", "chown", f"{os.getuid()}:{os.getgid()}", rep, base + ".log"], capture_output=True)
        for page, ext, extra in (("details", ".txt", []), ("raw", ".csv", ["--csv"])):
            try:
                out = subprocess.run([ncu, "--import", rep, "--page", page] + extra,
                                     capture_output=True, text=True, timeout=600)
                with open(base + ext, "w") as f:
                    f.write(out.stdout or out.stderr)
            except Exception as exc:  # noqa: BLE001
                res["export_error"] = f"{page}: {exc}"
    else:
        res["status"] += " (no report file)"
    return res


def parse_one(base, s1_phase):
    try:
        with open(base + ".txt") as f:
            launches = parse_ncu_text(f.read())
    except OSError:
        return [], []
    return launches, aggregate_ncu(launches, s1_phase)


def stage_ncu(args, stem, ncu_stem, parse_only=False):
    summary, lines = [], [f"Nsight Compute, model {args.model}, dtype {args.dtype}, attn {args.attn}", ""] + LEGEND
    started = time.perf_counter()
    for n in args.case_list:
        try:
            with open(f"{stem}_p{n}.json") as f:
                s1 = json.load(f)["data"]
        except (OSError, ValueError) as exc:
            lines.append(f"=== prompt {n}: no stage-1 result ({exc}); run --stage torch first\n")
            continue
        if s1.get("status") != "ok" or "decode" not in s1.get("phases", {}):
            lines.append(f"=== prompt {n}: stage 1 has no prefill/decode split (status {s1.get('status')}, loop {s1.get('loop')}), skipped\n")
            continue
        for phase_name in args.phase_list:
            base = f"{ncu_stem}_p{n}_{phase_name}"
            res = {"prompt_tokens": n, "phase": phase_name, "status": "parse only"}
            if not parse_only:
                res = ncu_one(args, ncu_stem, n, phase_name, s1, args.range_mode)
                launches, rows = parse_one(base, s1["phases"][phase_name])
                if not launches and args.range_mode == "start-stop" and "timeout" not in res["status"]:
                    # nothing profiled inside the range: try again by counting launches
                    first = res
                    res = ncu_one(args, ncu_stem, n, phase_name, s1, "launch-skip")
                    res["first_attempt"] = {k: first[k] for k in ("status", "seconds", "range_mode")}
            launches, rows = parse_one(base, s1["phases"][phase_name])
            res["launches_profiled"], res["kernels"] = len(launches), rows
            summary.append(res)
            note = (f"run: {res['status']}, {res.get('seconds', 0):.0f} s, {len(launches)} launches profiled"
                    + (f" of {res['expected_launches']} expected (limit {res['launch_limit']}), mode {res['range_mode']}" if "regex" in res else ""))
            what = "one forward pass" if phase_name == "prefill" else f"{args.ncu_decode_steps} decode steps"
            lines += ncu_lines(f"prompt {n} tokens, {phase_name} ({what})", rows, note)
            print("\n".join(lines[-(len(rows) * 2 + 4):]), flush=True)
            suffix = "_reparsed" if parse_only else ""
            with open(f"{ncu_stem}_summary{suffix}.json", "w") as f:  # after every run: a later crash loses nothing
                json.dump({"model": args.model, "dtype": args.dtype, "attn": args.attn, "runs": summary}, f, indent=1)
            with open(f"{ncu_stem}_summary{suffix}.txt", "w") as f:
                f.write("\n".join(lines) + "\n")
    print(f"written: {ncu_stem}_summary*.txt / .json ({time.perf_counter() - started:.0f} s)")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["torch", "ncu", "parse", "workload"], required=True)
    ap.add_argument("--dtype", choices=pm.DTYPES, default="bf16")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cases", default="512,8192", help="prompt lengths, comma list")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3, help="unprofiled timing runs per case (median)")
    ap.add_argument("--top", type=int, default=15, help="rows per table in the stage-1 text output")
    ap.add_argument("--loop", choices=["manual", "generate"], default="manual",
                    help="generate = model.generate instead of the hand-written KV-cache loop (no stage 2)")
    ap.add_argument("--all-logits", action="store_true", help="output layer over every prompt position in prefill")
    ap.add_argument("--out", default=None)
    # stage 2
    ap.add_argument("--phases", default="prefill,decode")
    ap.add_argument("--ncu", default=None, help="path to ncu")
    ap.add_argument("--sudo", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--ncu-top", type=int, default=6, help="kernel families per case and phase")
    ap.add_argument("--min-pct", type=float, default=2.0, help="ignore families below this share of kernel time")
    ap.add_argument("--kernel-regex", default="", help="ncu kernel filter given by hand instead of the top families")
    ap.add_argument("--tag", default="", help="suffix for the ncu output files, so that several targeted runs can coexist")
    ap.add_argument("--exclude-families", default="", help="regex; kernel families left out of the ncu filter")
    ap.add_argument("--max-launches", type=int, default=400, help="upper limit of profiled launches per ncu run")
    ap.add_argument("--ncu-decode-steps", type=int, default=2, help="decode steps inside the profiled range")
    ap.add_argument("--ncu-timeout", type=int, default=900, help="seconds per ncu run")
    ap.add_argument("--range-mode", choices=["start-stop", "launch-skip"], default="start-stop")
    ap.add_argument("--extra-sections", default="", help="comma list, e.g. SpeedOfLight_HierarchicalTensorRooflineChart")
    # workload (called by ncu)
    ap.add_argument("--phase", choices=PHASES, default="prefill")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    args.case_list = [int(c) for c in args.cases.split(",") if c]
    args.phase_list = [p for p in args.phases.split(",") if p in PHASES]
    args.extra_sections = [s for s in args.extra_sections.split(",") if s]
    args.runs = max(args.runs, 1)
    pm.ALL_LOGITS = args.all_logits

    if args.stage == "workload":
        return stage_workload(args)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", pm.gpu_dir_name())
    os.makedirs(out, exist_ok=True)
    tag = f"{args.model.rstrip('/').split('/')[-1]}_{args.dtype}_{args.attn}" + (f"_b{args.batch}" if args.batch != 1 else "")
    stem = os.path.join(out, "kernels_" + tag)
    ncu_stem = os.path.join(out, "ncu_" + tag + ("_" + args.tag if args.tag else ""))
    if args.stage == "torch":
        stage_torch(args, stem)
    else:
        stage_ncu(args, stem, ncu_stem, parse_only=args.stage == "parse")


if __name__ == "__main__":
    main()
