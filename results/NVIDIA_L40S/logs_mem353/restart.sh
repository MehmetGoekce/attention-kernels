#!/usr/bin/env bash
cd ~/attention-kernels
pkill -f "run_rental.sh"
pkill -f "stage ncu"
sudo pkill -f "nsight-compute/"
sudo pkill -f "cuda/bin/ncu"
sudo pkill -f "stage workload"
sleep 6
sudo pkill -9 -f "nsight-compute/"; sudo pkill -9 -f "stage workload"
sleep 2
echo "remaining: $(pgrep -f 'nsight-compute/|stage workload|stage ncu|run_rental' | wc -l)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
mkdir -p results/NVIDIA_L40S/aborted_first_ncu
sudo mv results/NVIDIA_L40S/ncu_gemma* results/NVIDIA_L40S/aborted_first_ncu/ 2>/dev/null
sudo chown -R ubuntu:ubuntu results
cp run_rental.log run_rental_attempt2.log
nohup ./finish_rental.sh > finish_rental.log 2>&1 < /dev/null &
sleep 1; echo restarted; date -u +%T
