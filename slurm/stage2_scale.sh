#!/bin/bash -l
set -euo pipefail
export SPEAKUP_ROOT=/scratch/afrenk/speakup
export SPEAKUP_STAGE2="$1"
task="$2"
cd "$SPEAKUP_STAGE2/code"
source slurm/environment.sh offline ffmpeg cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
configuration=SpeakUp/configs/stage_2/stage2_scale.yaml
case "$task" in
    fit)
        uv run --no-sync -m SpeakUp.stage2.finetune "$configuration"
        ;;
    eval)
        uv run --no-sync -m SpeakUp.stage2.evaluation.forecast "$configuration" "evaluation.euler_steps=$3"
        ;;
    *)
        printf 'Unknown Stage 2 task: %s\n' "$task" >&2
        exit 2
        ;;
esac
