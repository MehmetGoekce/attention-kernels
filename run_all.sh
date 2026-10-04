#!/usr/bin/env bash
# Build everything, run all benchmarks and (where the GPU supports it) the
# Nsight Compute profiles. Output goes to results/<gpu-name>/.
#
#   ./run_all.sh            benchmarks + profiles
#   SKIP_NCU=1 ./run_all.sh benchmarks only
#   SKIP_MODEL=1 ./run_all.sh no language-model runs
#   SIZES="4096 8192" ./run_all.sh
#   MODELS="HuggingFaceTB/SmolLM2-135M Qwen/Qwen2.5-7B-Instruct" ./run_all.sh
set -u
cd "$(dirname "$0")"

NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
NCU=${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}
SIZES=${SIZES:-"1024 2048 4096 8192 11008 12032 16384 32768"}
PROFILE_N=${PROFILE_N:-8192}

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
out="results/$gpu"
mkdir -p "$out"

{
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
  "$NVCC" --version | tail -2
} > "$out/system.txt" 2>&1

for src in attention ablate fused_v2; do
  "$NVCC" -O3 "$src.cu" -o "$src" || { echo "build failed: $src"; exit 1; }
done

# shellcheck disable=SC2086
./attention $SIZES | tee "$out/attention.txt"
# shellcheck disable=SC2086
INPLACE=1 ./attention $SIZES | tee "$out/attention_inplace.txt"
QSCALE=60 ./attention 2048 4096 | tee "$out/attention_large_logits.txt"
./ablate 4096 8192 16384 | tee "$out/ablate.txt"
./fused_v2 4096 8192 16384 | tee "$out/fused_v2.txt"

if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  # shellcheck disable=SC2086
  python3 bench_torch.py $SIZES 2>&1 | grep -v Warning | tee "$out/torch.txt"
else
  echo "PyTorch with CUDA not available, skipped" | tee "$out/torch.txt"
fi

# A real model: one-knob-at-a-time sweep plus a profiler run per attention variant.
# Small models get an fp32 baseline; anything else starts from bf16 (fp32 is still
# tried and reported as OOM if it does not fit, unless SKIP_DTYPES=fp32).
MODELS=${MODELS:-"HuggingFaceTB/SmolLM2-135M"}
PROMPT_TOKENS=${PROMPT_TOKENS:-512}
NEW_TOKENS=${NEW_TOKENS:-128}
if [ -n "${SKIP_MODEL:-}" ]; then
  :
elif python3 -c "import torch, transformers; assert torch.cuda.is_available()" 2>/dev/null; then
  for m in $MODELS; do
    case "$m" in
      *SmolLM2-135M*|*SmolLM2-360M*) base=fp32 ;;
      *) base=${BIG_BASE_DTYPE:-bf16} ;;
    esac
    common="--model $m --prompt-tokens $PROMPT_TOKENS --new-tokens $NEW_TOKENS"
    # shellcheck disable=SC2086
    python3 profile_model.py $common --sweep --base-dtype "$base" ${SKIP_DTYPES:+--skip-dtypes "$SKIP_DTYPES"} 2>&1 | grep -v -i "warn"
    for attn in sdpa eager; do
      # shellcheck disable=SC2086
      python3 profile_model.py $common --profile --dtype "$base" --attn "$attn" 2>&1 | grep -v -i "warn" | head -24
    done
  done
else
  echo "transformers or PyTorch with CUDA not available, model runs skipped"
fi

if [ -z "${SKIP_NCU:-}" ]; then
  # One profiled launch per kernel. fused_v2 launches 5 times per variant
  # (1 warm-up + 4) in the order R=1 timing, R=1, R=1 lazy, R=2, R=2 lazy, R=3,
  # so launch 25 is the first R=3 run.
  "$NCU" --set full -k regex:fused_kernel -c 1 ./attention "$PROFILE_N" > "$out/ncu_fused_r1.txt" 2>&1
  "$NCU" --set full -k regex:fused_kernel --launch-skip 25 -c 1 ./fused_v2 "$PROFILE_N" > "$out/ncu_fused_r3.txt" 2>&1
  "$NCU" --set full -k regex:scores_kernel -c 1 ./attention "$PROFILE_N" > "$out/ncu_scores.txt" 2>&1
  "$NCU" --set full -k regex:pv_kernel -c 1 ./attention "$PROFILE_N" > "$out/ncu_pv.txt" 2>&1
  grep -l "not supported\|ERR_NVGPUCTRPERM" "$out"/ncu_*.txt 2>/dev/null \
    && echo "ncu could not profile on this GPU (see files above)"
fi

echo "done: $out"
