#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -J "cue_examples"
#SBATCH -p short
#SBATCH -t 02:00:00
#SBATCH --output=%x_%j.log
set -e
export SPEAKUP_EXTRA=cpu
source slurm/environment.sh
uv run --extra cpu python -m evals.cue_examples configs/pretrain/mos_pilot.yaml "$SPEAKUP_ROOT/cue_examples/candidates.csv" "$SPEAKUP_ROOT/cue_examples" --videos 20
