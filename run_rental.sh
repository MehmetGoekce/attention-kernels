#!/usr/bin/env bash
# One command for the rented GPU (MEM-353): environment, smoke test, kernel profile of the
# model(s) with torch.profiler (stage 1) and Nsight Compute (stage 2), plain timing runs.
# Every step is logged and a failing step does not stop the following ones.
#
#   nohup ./run_rental.sh > run_rental.log 2>&1 &      then: tail -f run_rental.log
#
#   MODELS="google/gemma-4-12b-it Qwen/Qwen3.8-27B" ./run_rental.sh
#   CASES=512,8192 NEW_TOKENS=64 SKIP_SETUP=1 SKIP_SMOKE=1 SKIP_NCU=1 SKIP_EAGER=1 ./run_rental.sh
#   EXTRA_PIP="flash-linear-attention causal-conv1d" ./run_rental.sh   (optimized DeltaNet kernels)
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH:/usr/local/cuda/bin"

MODELS=${MODELS:-"google/gemma-4-12b-it"}
CASES=${CASES:-512,8192}
NEW_TOKENS=${NEW_TOKENS:-64}
DTYPE=${DTYPE:-bf16}
VENV=${VENV:-.venv-new}
TORCH=${TORCH:-2.14.1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}   # cu126 runs on driver 560+; the default wheel needs CUDA 13
TRANSFORMERS=${TRANSFORMERS:-5.18.0}
SMOKE_MODEL=${SMOKE_MODEL:-HuggingFaceTB/SmolLM2-135M}
PY="$VENV/bin/python"
T0=$(date +%s)

step() { echo; echo "##### [$(( $(date +%s) - T0 )) s] $*"; }
run()  { "$@" 2>&1 | grep -v -E "falling back to its reference|USDT:|Loading weights|^$" ; echo "  -> exit ${PIPESTATUS[0]}"; }

if [ -z "${SKIP_SETUP:-}" ]; then
  step "setup: uv, venv, torch $TORCH (cu126), transformers $TRANSFORMERS"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$PY" ] || uv venv --python 3.10 "$VENV"
  uv pip install --python "$PY" "torch==$TORCH" --index-url "$TORCH_INDEX" 2>&1 | tail -2
  # shellcheck disable=SC2086
  uv pip install --python "$PY" "transformers==$TRANSFORMERS" ${EXTRA_PIP:-} 2>&1 | tail -2
fi
"$PY" -c "import torch; assert torch.cuda.is_available()" || { echo "no usable PyTorch/GPU in $VENV, stopping"; exit 1; }

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
out="results/$gpu"
mkdir -p "$out"
{
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
  ncu --version 2>&1 | tail -1
  "$PY" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
  uv pip freeze --python "$PY" 2>/dev/null
} > "$out/system_mem353.txt" 2>&1
cat "$out/system_mem353.txt" | head -6

if [ -z "${SKIP_SMOKE:-}" ]; then
  # Small model first: shows within about two minutes whether ncu attaches to python, whether the
  # kernel filter matches and how long one profiled launch takes, before the large model is loaded.
  step "smoke test with $SMOKE_MODEL (both stages)"
  run "$PY" -W ignore profile_kernels.py --model "$SMOKE_MODEL" --dtype fp32 --stage torch --cases 512 --new-tokens 16 --top 6 --out "$out/smoke"
  [ -n "${SKIP_NCU:-}" ] || run "$PY" -W ignore profile_kernels.py --model "$SMOKE_MODEL" --dtype fp32 --stage ncu --cases 512 --new-tokens 16 --max-launches 60 --ncu-timeout 300 --out "$out/smoke"
fi

for m in $MODELS; do
  step "$m: download"
  run "$PY" -c "
from huggingface_hub import snapshot_download
import sys, time
t = time.time()
p = snapshot_download(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])
print('downloaded to', p, 'in', round(time.time() - t), 's')" "$m"

  step "$m: stage 1 (torch.profiler), sdpa, cases $CASES"
  run "$PY" -W ignore profile_kernels.py --model "$m" --dtype "$DTYPE" --attn sdpa --stage torch --cases "$CASES" --new-tokens "$NEW_TOKENS"

  if [ -z "${SKIP_NCU:-}" ]; then
    step "$m: stage 2 (Nsight Compute), sdpa, cases $CASES"
    # shellcheck disable=SC2086
    run "$PY" -W ignore profile_kernels.py --model "$m" --dtype "$DTYPE" --attn sdpa --stage ncu --cases "$CASES" --new-tokens "$NEW_TOKENS" ${NCU_ARGS:-}
  fi

  for n in ${CASES//,/ }; do
    step "$m: plain timing, sdpa, $n prompt tokens"
    run "$PY" -W ignore profile_model.py --model "$m" --dtype "$DTYPE" --attn sdpa --prompt-tokens "$n" --new-tokens "$NEW_TOKENS" --runs 3 --out "$out/p$n"
  done

  if [ -z "${SKIP_EAGER:-}" ]; then
    step "$m: stage 1 (torch.profiler), eager, cases $CASES"
    run "$PY" -W ignore profile_kernels.py --model "$m" --dtype "$DTYPE" --attn eager --stage torch --cases "$CASES" --new-tokens "$NEW_TOKENS"
  fi
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done

step "done; results in $out"
ls -la "$out" | tail -n +2
tar czf "results_mem353_$gpu.tgz" --exclude='*.ncu-rep' "$out" run_rental.log 2>/dev/null
tar czf "results_mem353_${gpu}_ncu-rep.tgz" $(find "$out" -name '*.ncu-rep') 2>/dev/null
ls -la results_mem353_*.tgz
