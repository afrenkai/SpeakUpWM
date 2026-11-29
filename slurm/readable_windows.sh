#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=64g
#SBATCH -J "readable_windows"
#SBATCH -p short
#SBATCH -t 06:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
uv run --extra cpu python -m data.readable_windows configs/pretrain/mos_pilot.yaml "$SPEAKUP_ROOT/opencs2_cues/$INPUT" "$SPEAKUP_ROOT/opencs2_cues/$OUTPUT" --labels $LABELS --workers 28
