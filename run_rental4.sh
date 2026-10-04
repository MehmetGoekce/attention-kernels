#!/usr/bin/env bash
# Fourth rented session (MEM-353), on a GPU with at least 80 GB:
#   1. fp32 reference: which bf16 variant is closer to the exact computation? Three kinds of text.
#      Also runs the patch exactly as printed in the article (article_patch.py) with the real weights.
#   2. scope check: a model without a sliding window (SmolLM3-3B) through the same library.
#      Which attention kernel does it get, and does it receive a mask at all?
# Start detached, as in sessions 2 and 3:
#   sudo systemd-run --uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu --working-directory=$PWD \
#     --unit=mem353d --property=StandardOutput=append:$PWD/run_rental4.log \
#     --property=StandardError=append:$PWD/run_rental4.log $PWD/run_rental4.sh
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH:/usr/local/cuda/bin"
M=${M:-google/gemma-4-12b-it}; SMALL=${SMALL:-HuggingFaceTB/SmolLM3-3B}
VENV=.venv-new; PY="$VENV/bin/python"; T0=$(date +%s)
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
  for m in "$M" "$SMALL"; do
    run "$PY" -c "
from huggingface_hub import snapshot_download
import sys, time
t = time.time(); snapshot_download(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])
print(sys.argv[1], 'downloaded in', round(time.time() - t), 's')" "$m"
  done
  # a third kind of text: public-domain prose. Optional; the run goes on without it.
  mkdir -p texts
  [ -s texts/prose.txt ] || curl -sL --max-time 60 -o texts/prose.txt https://www.gutenberg.org/cache/epub/1342/pg1342.txt
  [ "$(wc -c < texts/prose.txt 2>/dev/null || echo 0)" -gt 100000 ] || { echo "prose text missing, continuing without"; rm -f texts/prose.txt; }
fi
"$PY" -c "import torch; assert torch.cuda.is_available()" || { echo "no usable PyTorch/GPU, stopping"; exit 1; }
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_'); out=${OUT:-results/$gpu/session4}; mkdir -p "$out"
mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
{ date -u +"%Y-%m-%dT%H:%M:%SZ"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; free -g | head -2
  "$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  md5sum article_patch.py window_patch.py reference_fp32.py mask_tax.py texts/*.txt 2>/dev/null; } > "$out/system.txt" 2>&1
cat "$out/system.txt"
# fp32 weights take about 45 GiB. 16,384 tokens only where there is clearly room for the activations on top.
L=${LENGTHS:-4096,8192}; [ -z "${LENGTHS:-}" ] && [ "$mib" -gt 100000 ] && L=4096,8192,16384

step "1. fp32 reference, lengths $L"
run "$PY" -W ignore reference_fp32.py --model "$M" --out "$out" --lengths "$L" ${KEEP:+--keep "$KEEP"}

step "2. scope check: $SMALL, mask or flag, which attention kernel"
run "$PY" -W ignore mask_tax.py --model "$SMALL" --out "$out" --lengths "${SMALL_LENGTHS:-4096,8192,16384}"

step "all done"
sudo chown -R "$(id -u):$(id -g)" results 2>/dev/null
find "$out" -type f -exec md5sum {} + | sort -k2 > remote_md5_session4.txt
tar czf session4.tgz "$out" run_rental4.log remote_md5_session4.txt 2>/dev/null
ls -la session4.tgz
