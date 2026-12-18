#!/bin/bash -l
set -euo pipefail
export SPEAKUP_ROOT=/scratch/afrenk/speakup
export SPEAKUP_STAGE2="$1"
task="$2"
work="$SPEAKUP_STAGE2"
if [[ "$task" == transition-* ]]; then
    export SPEAKUP_AC="$work"
    export SPEAKUP_STAGE2="$3"
fi
base="$SPEAKUP_ROOT/sft/cdit-70000-20261130"
benchmark="$base/real-av-67"
cd "$work/code"
source slurm/environment.sh offline ffmpeg cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$work/inductor-$task"
configuration=SpeakUp/stage2/configs/stage2_scale.yaml
case "$task" in
    fit)
        uv run --no-sync -m SpeakUp.stage2.finetune "$configuration"
        ;;
    eval)
        uv run --no-sync -m SpeakUp.stage2.evaluation.transition stage2 "$configuration" "$benchmark/scale/fits" \
            "$benchmark/rank-67" "evaluation.euler_steps=$3" --output "$SPEAKUP_STAGE2/fit/held-out-results-euler$3.json"
        ;;
    transition-fit)
        uv run --no-sync -m SpeakUp.stage2.transition SpeakUp/stage2/configs/transition.yaml
        ;;
    transition-camera-fit)
        export SPEAKUP_AC_WARM_START="$4"
        uv run --no-sync -m SpeakUp.stage2.transition SpeakUp/stage2/configs/transition_camera.yaml
        ;;
    transition-camera-eval|transition-refine-eval)
        prior="$4"
        modes=(learned)
        if [[ "$task" == transition-camera-eval ]]; then
            modes+=(geometry)
        fi
        for mode in "${modes[@]}"; do
            options=()
            if [[ "$mode" == geometry ]]; then
                options+=(--geometry-only)
            fi
            uv run --no-sync -m SpeakUp.stage2.evaluation.transition heldout "$SPEAKUP_AC/fit" \
                "$benchmark/scale/fits" "$benchmark/rank-67" "${options[@]}"
        done
        uv run --no-sync -m SpeakUp.stage2.evaluation.policy inspection "$SPEAKUP_AC/fit" \
            "$prior/fit/one-policy"
        ;;
    transition-refine)
        export SPEAKUP_AC_WARM_START="$4"
        uv run --no-sync -m SpeakUp.stage2.transition SpeakUp/stage2/configs/transition_refine.yaml --refine
        ;;
    transition-eval)
        uv run --no-sync -m SpeakUp.stage2.evaluation.transition heldout "$SPEAKUP_AC/fit" \
            "$benchmark/scale/fits" "$benchmark/rank-67"
        ;;
    transition-policy)
        uv run --no-sync -m SpeakUp.stage2.policy inspection "$SPEAKUP_AC/fit" \
            SpeakUp/stage2/configs/transition_policy.yaml
        ;;
    transition-replay-policy)
        uv run --no-sync -m SpeakUp.stage2.policy inspection "$4/fit" \
            SpeakUp/stage2/configs/replay_policy.yaml "$SPEAKUP_AC/policy"
        ;;
    *)
        printf 'Unknown Stage 2 task: %s\n' "$task" >&2
        exit 2
        ;;
esac
