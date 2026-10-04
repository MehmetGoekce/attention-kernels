#!/usr/bin/env bash
# Second half of the session after stage 2 turned out too slow with all kernel families:
# ncu on the heavy kernels only, few launches, then the plain timing runs and the eager profile.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH:/usr/local/cuda/bin"
PY=.venv-new/bin/python; M=google/gemma-4-12b-it; out=results/NVIDIA_L40S; T0=$(date +%s)
step() { echo; echo "##### [$(( $(date +%s) - T0 )) s] $*"; }
run()  { "$@" 2>&1 | grep -v -E "falling back to its reference|USDT:|Loading weights|^$" ; echo "  -> exit ${PIPESTATUS[0]}"; }
NCU="--model $M --dtype bf16 --attn sdpa --stage ncu --new-tokens 64 --exclude-families elementwise --ncu-timeout 840"
step "ncu 8192 prefill"; run $PY -W ignore profile_kernels.py $NCU --cases 8192 --phases prefill --max-launches 56
mkdir -p $out/ncu_8192_prefill && cp $out/ncu_gemma*summary* $out/ncu_8192_prefill/
step "ncu 512 prefill";  run $PY -W ignore profile_kernels.py $NCU --cases 512 --phases prefill --max-launches 56
mkdir -p $out/ncu_512_prefill && cp $out/ncu_gemma*summary* $out/ncu_512_prefill/
step "ncu 8192 decode";  run $PY -W ignore profile_kernels.py $NCU --cases 8192 --phases decode --max-launches 28
mkdir -p $out/ncu_8192_decode && cp $out/ncu_gemma*summary* $out/ncu_8192_decode/
step "ncu 512 decode";   run $PY -W ignore profile_kernels.py $NCU --cases 512 --phases decode --max-launches 28
mkdir -p $out/ncu_512_decode && cp $out/ncu_gemma*summary* $out/ncu_512_decode/
for n in 512 8192; do
  step "plain timing sdpa $n"; run $PY -W ignore profile_model.py --model $M --dtype bf16 --attn sdpa --prompt-tokens $n --new-tokens 64 --runs 3 --out $out/p$n
  step "plain timing eager $n"; run $PY -W ignore profile_model.py --model $M --dtype bf16 --attn eager --prompt-tokens $n --new-tokens 64 --runs 3 --out $out/p$n
done
step "stage 1 eager"; run $PY -W ignore profile_kernels.py --model $M --dtype bf16 --attn eager --stage torch --cases 512,8192 --new-tokens 64
step "all done"
