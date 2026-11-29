#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=64g
#SBATCH -J "durations"
#SBATCH -p short
#SBATCH -t 08:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
uv run --extra cpu python -m data.durations configs/pretrain/mos_large.yaml "$SPEAKUP_ROOT/durations" --split train --workers 28
