#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128g
#SBATCH -J "overfit_pairs"
#SBATCH -p short
#SBATCH -t 4:00:00
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200|RTX6000B"
#SBATCH --output=%x_%j.log
set -e
source slurm/environment.sh
uv run --extra "$SPEAKUP_EXTRA" python -m training.overfit_pairs build "$SPEAKUP_LATENTS/mvp_history/train/shard_00000000.safetensors" "$SPEAKUP_LATENTS/overfit_pairs/train"
uv run --extra "$SPEAKUP_EXTRA" python -m training.pretrain configs/pretrain/overfit_pairs.yaml model.attention_backend=$([ "$SPEAKUP_CAPABILITY" = 9 ] && echo flex_flash || echo flex)
uv run --extra "$SPEAKUP_EXTRA" python -m training.overfit_pairs check "$SPEAKUP_RUNS/overfit_pairs" "$SPEAKUP_RUNS/overfit_pairs/checkpoint-600" "$SPEAKUP_LATENTS/overfit_pairs/train" "$SPEAKUP_RUNS/overfit_pairs/pairs.json"
