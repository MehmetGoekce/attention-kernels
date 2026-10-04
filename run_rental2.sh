#!/usr/bin/env bash
# Second rented session (MEM-353): close the gaps of the first one.
#   1. prefill and decode time at more prompt lengths (torch.profiler only)
#   2. Nsight Compute on the attention kernel up to and including layer 5, the first full-attention layer
#   3. Nsight Compute on the element-wise kernels of one layer
#   4. Nsight Compute with the tensor-core roofline on the GEMM kernels of one layer
# Start detached (brev exec hangs on background jobs):
#   sudo systemd-run --uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu --working-directory=$PWD \
#     --unit=mem353b --property=StandardOutput=append:$PWD/run_rental2.log \
#     --property=StandardError=append:$PWD/run_rental2.log $PWD/run_rental2.sh
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH:/usr/local/cuda/bin"
M=${M:-google/gemma-4-12b-it}; VENV=.venv-new; PY="$VENV/bin/python"; T0=$(date +%s)
CURVE=${CURVE:-512,1024,2048,4096,8192,16384}
SUDO_ARG=${SUDO_ARG:-}            # local dry run: SUDO_ARG="--sudo no"
step() { echo; echo "##### [$(( $(date +%s) - T0 )) s] $*"; }
run()  { "$@" 2>&1 | grep -v -E "falling back to its reference|USDT:|Loading weights|^$" ; echo "  -> exit ${PIPESTATUS[0]}"; }

if [ -z "${SKIP_SETUP:-}" ]; then
  step "setup"
  sudo apt-get install -y -q python3.10-dev 2>&1 | tail -1          # Triton builds a C module on first use
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$PY" ] || uv venv --python 3.10 "$VENV"
  uv pip install --python "$PY" "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -1
  uv pip install --python "$PY" "transformers==5.18.0" 2>&1 | tail -1
  step "download"
  run "$PY" -c "
from huggingface_hub import snapshot_download
import sys, time
t = time.time(); snapshot_download(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])
print('downloaded in', round(time.time() - t), 's')" "$M"
fi
"$PY" -c "import torch; assert torch.cuda.is_available()" || { echo "no usable PyTorch/GPU, stopping"; exit 1; }
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_'); out="results/$gpu/session2"; mkdir -p "$out"
{ date -u +"%Y-%m-%dT%H:%M:%SZ"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; ncu --version 2>&1 | tail -1
  "$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"; } > "$out/system.txt" 2>&1

K="$PY -W ignore profile_kernels.py --model $M --dtype bf16 --attn sdpa --new-tokens 64 --out $out"
step "1. length curve, stage 1, sdpa: $CURVE"
run $K --stage torch --cases "$CURVE"

N="$K --stage ncu --ncu-timeout 840 $SUDO_ARG"
step "2a. attention kernel, prefill 8192, layers 0-5 (6 launches)"
run $N --cases 8192 --phases prefill --kernel-regex '.*fmha_cutlassF.*' --max-launches 6 --tag attn
step "2b. attention kernel, decode at 8192, layers 0-5 (6 launches)"
run $N --cases 8192 --phases decode --kernel-regex '.*fmha_cutlassF.*' --max-launches 6 --tag attn
step "2c. attention kernel, prefill 512, layers 0-5 (6 launches)"
run $N --cases 512 --phases prefill --kernel-regex '.*fmha_cutlassF.*' --max-launches 6 --tag attn
step "4. GEMM kernels with the tensor-core roofline, prefill 8192, one layer (7 launches)"
run $N --cases 8192 --phases prefill --kernel-regex '.*cutlass::Kernel2.*' --max-launches 7 --tag gemm_roofline --extra-sections SpeedOfLight_HierarchicalTensorRooflineChart
step "3. element-wise kernels, prefill 8192, about one layer (60 launches)"
run $N --cases 8192 --phases prefill --kernel-regex '.*(MulFunctor|pow_tensor_scalar|bfloat16_copy|direct_copy|GeluCUDAKernel|CUDAFunctor_add).*' --max-launches 60 --tag elementwise
step "all done"
sudo chown -R "$(id -u):$(id -g)" results 2>/dev/null
find results -type f -exec md5sum {} + | sort -k2 > remote_md5_session2.txt
tar czf session2.tgz "$out" run_rental2.log remote_md5_session2.txt 2>/dev/null
ls -la session2.tgz
