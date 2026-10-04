#!/usr/bin/env bash
cd /home/ubuntu/attention-kernels
.venv-new/bin/python -W ignore extra_experiments.py --model google/gemma-4-12b-it --out results/NVIDIA_L40S/session3 --lengths 4096,8192,16384 --chunks 1024,2048 2>&1 | grep -v -E "USDT:|Loading weights"
echo "extra done"
