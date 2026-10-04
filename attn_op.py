"""One attention call with Gemma's shapes inside a cudaProfilerStart/Stop range, for Nsight Compute.
  python3 attn_op.py masked_window|masked_causal|flag_causal [N]"""
import sys

import torch
import torch.nn.functional as F

variant, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8192
H, D, W = 16, 256, 1024
torch.manual_seed(0)
q, k, v = (torch.randn(1, H, n, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
i = torch.arange(n, device="cuda")
causal = i[None, :] <= i[:, None]
window = causal & (i[None, :] > i[:, None] - W)
call = {
    "masked_window": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=window),
    "masked_causal": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=causal),
    "flag_causal": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
}[variant]
with torch.no_grad():
    call()
    torch.cuda.synchronize()
    rt = torch.cuda.cudart()
    rt.cudaProfilerStart()
    call()
    torch.cuda.synchronize()
    rt.cudaProfilerStop()
print("done", variant, n)
