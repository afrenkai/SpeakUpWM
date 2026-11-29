#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -J "sphere360_windows"
#SBATCH -p short
#SBATCH -t 04:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
for split in train validation test; do
    uv run --extra cpu python -m data.sphere360_windows /archive/afrenk/media_360p/sphere360 "$SPEAKUP_ROOT/sphere360_windows/windows_$split.parquet" --split "$split"
done
