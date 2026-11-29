#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96g
#SBATCH -J "direction_probe"
#SBATCH -p short
#SBATCH -t 4:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
L="$SPEAKUP_LATENTS/mvp_actions"
mkdir -p "$SPEAKUP_ROOT/evidence"
uv run --extra cpu python -m evals.direction_probe ${TRAIN:-$L/cues_train/opencs2_cue} ${TESTS:-$L/cues/opencs2_cue $L/cues/opencs2_silent} --output "$SPEAKUP_ROOT/evidence/${OUTPUT:-direction_probe}.json" $ARGUMENTS
