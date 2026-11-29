#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem=600g
#SBATCH -J "mos_large"
#SBATCH -p short
#SBATCH -t 1-00:00:00
#SBATCH --gres=gpu:8
#SBATCH -C "H200"
#SBATCH --output=%x_%j.log
set -e
source slurm/environment.sh
uv run --extra "$SPEAKUP_EXTRA" torchrun --standalone --nproc_per_node "$SLURM_GPUS_ON_NODE" -m training.pretrain "$CONFIG" model.attention_backend=$([ "$SPEAKUP_CAPABILITY" = 9 ] && echo flex_flash || echo flex)
