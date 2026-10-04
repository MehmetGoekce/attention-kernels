from collections import defaultdict

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "google/gemma-4-12b-it"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()


def tag(module):
    """Name a module by what it is; Gemma's attention modules know their layer type."""
    name = type(module).__name__
    if name.endswith("MLP"):
        return "mlp"
    if name.endswith("Attention"):
        return "attention:sliding" if getattr(module, "is_sliding", False) else "attention:full"
    return None


# Wrap every attention and MLP module in a named profiler range.
open_ranges = []
for module in model.modules():
    if tag(module):
        module.register_forward_pre_hook(
            lambda m, args: open_ranges.append(record_function("block:" + tag(m)).__enter__()))
        module.register_forward_hook(
            lambda m, args, out: open_ranges.pop().__exit__(None, None, None))

ids = tok("Attention compares every token with every other token. " * 1000,
          return_tensors="pt").input_ids[:, :8192].to("cuda")

with torch.no_grad():
    model(input_ids=ids, logits_to_keep=1)          # warm-up
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model(input_ids=ids, logits_to_keep=1)      # the prefill pass
        torch.cuda.synchronize()

# Every GPU kernel hangs on the CPU-side event that launched it.
# Walking up that event's parents finds the module range it ran in.
by_kernel, by_block = defaultdict(float), defaultdict(float)
for event in prof.events():
    if event.device_type == DeviceType.CUDA or not event.kernels:
        continue
    block, parent = "other", event
    while parent is not None:
        if parent.is_user_annotation and parent.name.startswith("block:"):
            block = parent.name[6:]
            break
        parent = parent.cpu_parent
    for kernel in event.kernels:                    # duration is in microseconds
        by_kernel[kernel.name] += kernel.duration
        by_block[block] += kernel.duration

total = sum(by_kernel.values())
for name, us in sorted(by_block.items(), key=lambda kv: -kv[1]):
    print(f"{100 * us / total:5.1f} %  {name}")
for name, us in sorted(by_kernel.items(), key=lambda kv: -kv[1])[:8]:
    print(f"{100 * us / total:5.1f} %  {us / 1e3:8.1f} ms  {name[:90]}")
