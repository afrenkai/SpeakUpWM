#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=180g
#SBATCH -J "stream_benchmark"
#SBATCH -p short
#SBATCH -t 01:30:00
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200"
#SBATCH --output=%x_%j.log
set -e
source slurm/environment.sh
uv run --extra "$SPEAKUP_EXTRA" python -m data.stream_benchmark configs/pretrain/mos_large.yaml --workers 4 8 12
