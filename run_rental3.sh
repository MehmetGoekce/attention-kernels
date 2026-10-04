#!/usr/bin/env bash
# Third rented session (MEM-353), two jobs:
#   1. run the code example exactly as printed in the article, with the real weights at 8,192 tokens
#   2. counter-experiment for decode: batch 1, 4 and 16 (timing, kernel ranking, Nsight Compute at batch 16)
# Start detached, as in session 2:
#   sudo systemd-run --uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu --working-directory=$PWD \
#     --unit=mem353c --property=StandardOutput=append:$PWD/run_rental3.log \
#     --property=StandardError=append:$PWD/run_rental3.log $PWD/run_rental3.sh
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH:/usr/local/cuda/bin"
M=${M:-google/gemma-4-12b-it}; VENV=.venv-new; PY="$VENV/bin/python"; T0=$(date +%s)
SUDO_ARG=${SUDO_ARG:-}
step() { echo; echo "##### [$(( $(date +%s) - T0 )) s] $*"; }
run()  { "$@" 2>&1 | grep -v -E "falling back to its reference|USDT:|Loading weights|^$" ; echo "  -> exit ${PIPESTATUS[0]}"; }

if [ -z "${SKIP_SETUP:-}" ]; then
  step "setup"
  sudo apt-get install -y -q python3.10-dev 2>&1 | tail -1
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
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_'); out="results/$gpu/session3"; mkdir -p "$out"
{ date -u +"%Y-%m-%dT%H:%M:%SZ"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  "$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"; } > "$out/system.txt" 2>&1

if [ -z "${SKIP_EXAMPLE:-}" ]; then
  step "1. the article's code example, unchanged"
  md5sum article_example.py | tee "$out/article_example.md5"
  "$PY" -W ignore article_example.py > "$out/article_example_output.txt" 2> "$out/article_example_stderr.txt"; echo "  -> exit $?"
  cat "$out/article_example_output.txt"
fi

for b in 1 4 16; do
  step "2a. plain timing, batch $b, 512 prompt tokens"
  run "$PY" -W ignore profile_model.py --model "$M" --dtype bf16 --attn sdpa --batch "$b" --prompt-tokens 512 --new-tokens 64 --runs 3 --out "$out"
done
K="$PY -W ignore profile_kernels.py --model $M --dtype bf16 --attn sdpa --new-tokens 64 --cases 512 --out $out"
for b in 4 16; do
  step "2b. kernel ranking (stage 1), batch $b"
  run $K --stage torch --batch "$b"
done
step "2c. Nsight Compute, decode at batch 16, heavy kernels (28 launches)"
run $K --stage ncu --batch 16 --phases decode --exclude-families elementwise --max-launches 28 --ncu-timeout 840 $SUDO_ARG
step "all done"
sudo chown -R "$(id -u):$(id -g)" results 2>/dev/null
find results -type f -exec md5sum {} + | sort -k2 > remote_md5_session3.txt
tar czf session3.tgz "$out" run_rental3.log remote_md5_session3.txt 2>/dev/null
ls -la session3.tgz
