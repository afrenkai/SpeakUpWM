#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64g
#SBATCH -J "mine_cues"
#SBATCH -p short
#SBATCH -t 04:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
uv run --extra cpu python -m data.opencs2_cues /archive/afrenk/media_360p/opencs2 "$SPEAKUP_ROOT/opencs2_cues/$OUTPUT" --split "$SPLIT" $ARGUMENTS
