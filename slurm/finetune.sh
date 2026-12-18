#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64g
#SBATCH -J speakup-sft
#SBATCH -p short
#SBATCH --gres=gpu:1
#SBATCH -C A100-80G|H100|H200|RTX6000B
#SBATCH -t 08:00:00
set -euo pipefail
runtime=slurm/environment.sh
[[ -f "$runtime" ]] || runtime="$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
source "$runtime" offline cuda ffmpeg git
module_name=${SPEAKUP_TRAIN_MODULE:-SpeakUp.stage2.finetune}
nodes=${SLURM_NNODES:-1}
gpus=${SLURM_GPUS_ON_NODE:-1}
if (( nodes > 1 )); then
    leader=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
    endpoint="$leader:$((10000 + SLURM_JOB_ID % 40000))"
    srun --ntasks="$nodes" --ntasks-per-node=1 uv run --no-sync torchrun \
        --nnodes="$nodes" --nproc-per-node="$gpus" --rdzv-backend=c10d \
        --rdzv-endpoint="$endpoint" --rdzv-id="$SLURM_JOB_ID" -m "$module_name" "$@"
elif (( gpus > 1 )); then
    uv run --no-sync torchrun --standalone --nproc-per-node="$gpus" -m "$module_name" "$@"
else
    uv run --no-sync -m "$module_name" "$@"
fi
