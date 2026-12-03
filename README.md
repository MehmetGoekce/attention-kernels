# attention-kernels

Measurement scripts and raw results for profiling the GPU kernels of an open language model,
Gemma 4 12B, with `torch.profiler` and NVIDIA Nsight Compute.

The write-up is the article "A 1,024-Token Window and a Quadratic Prefill: Profiling Gemma 4 12B
Kernel by Kernel". This repository holds what the article's numbers come from.

## What was found

- Gemma 4 12B limits 40 of its 48 layers to a 1,024-token window. In the stock path
  (PyTorch 2.14.1, transformers 5.18.0) the attention kernel of those layers still takes
  3.6 to 4.0 times as long per doubling of the prompt in prefill.
- transformers builds the window as a mask. With a mask, PyTorch's
  `scaled_dot_product_attention` runs its memory-efficient kernel (`fmha_cutlassF`), and the
  timings say that kernel does the work for every query-key pair.
- Calling the same kernel differently (queries in chunks of the window size with only the keys
  they can see, and `is_causal=True` instead of a plain causal mask in the full layers) shortens
  prefill by 10, 22 and 38% at 4,096, 8,192 and 16,384 tokens. No kernel is changed or swapped.
- In fp32 that change is the same computation on the real weights. In bf16, every variant,
  the shipped one included, disagrees with the fp32 reference on 1 to 15% of next-token
  predictions; original and patched are equally close to it.

## Layout

| File | Purpose |
|---|---|
| `profile_model.py` | Timing of prefill and decode, module-level profile, dtype and attention sweeps |
| `profile_kernels.py` | Two stages: kernel ranking with `torch.profiler`, then Nsight Compute on selected kernels |
| `article_example.py` | The profiler example exactly as printed in the article |
| `extra_experiments.py` | The attention call alone (mask, flag, chunks) and chunked prefill through the KV cache |
| `attn_op.py` | One attention call inside a `cudaProfilerStart/Stop` range, for Nsight Compute |
| `window_patch.py` | The call-level change, with switches and counters, plus its timing run |
| `article_patch.py` | The same change as printed in the article |
| `agreement.py`, `agreement2.py` | Top-1 agreement between bf16 implementations |
| `reference_fp32.py` | Agreement of every variant with an fp32 reference, three kinds of text |
| `mask_tax.py` | Scope check: does a model without a sliding window receive a mask at all? |
| `run_rental*.sh`, `finish_rental.sh` | The session scripts as they ran on the rented GPUs |
| `attention.cu`, `ablate.cu`, `fused_v2.cu`, `bench_torch.py`, `run_all.sh` | An earlier exercise: hand-written attention kernels and their benchmark. Not part of the article's claims |
| `results/NVIDIA_L40S/` | Sessions 1 to 3: all timings and all hardware counters. The `model_Qwen2.5-7B-Instruct_*` files (top level and `long/`) come from an earlier setup with PyTorch 2.6.0; the article uses them only for its opening comparison |
| `results/NVIDIA_H200/session4/` | Session 4: the fp32 reference. No timings from this GPU are used |

The Nsight Compute report files (`*.ncu-rep`, about 350 MB) are not in the repository. Their text
and CSV exports are.

## Environment

- NVIDIA L40S (48 GB) for all timings and counters, NVIDIA H200 (141 GB) for the fp32 reference
- PyTorch 2.14.1 (CUDA 12.6 wheel), transformers 5.18.0, Python 3.10, Nsight Compute 2024.3.2
- Model: `google/gemma-4-12b-it` in bf16, text only, batch size 1 unless stated

## Reproducing

On a machine with a suitable GPU, `run_rental.sh` sets up the environment, downloads the model and
runs the first session. The later scripts expect that environment:

```bash
./run_rental.sh                      # environment, smoke test, kernel ranking, Nsight Compute
./run_rental2.sh                     # six prompt lengths, per-kernel counters
./run_rental3.sh                     # article example, decode at batch 1, 4 and 16
./run_rental4.sh                     # fp32 reference, needs at least 80 GB of GPU memory
```

Nsight Compute needs root for the counters used here (`sudo ncu`). With the 12B model loaded, one
profiled kernel launch takes 10 to 13 seconds, so the scripts filter by kernel name and bound the
number of launches.

## Limits

- One model, one runtime (PyTorch and transformers from the package index, no serving framework,
  no `torch.compile`, no quantization).
- Small counter samples: a handful of launches per kernel, from the first layers.
- The call-level change is an experiment. It covers batch size 1 without padding and falls back
  to the original function everywhere else.
- Counters, not causes, for library kernels. cuBLAS is closed source; the CUTLASS GEMM and both
  attention kernels are open source (PyTorch ships the latter under
  `aten/src/ATen/native/transformers/cuda/`), but their counters are not traced to source lines
  here. The results are counters and Nsight Compute's own findings.

## License

Apache-2.0, see `LICENSE`.
