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
configuration=stage2/configs/stage2_scale.yaml
case "$task" in
    media)
        uv run --no-sync -m stage2.data.cache media "$configuration" "$SPEAKUP_STAGE2/cache" \
            "$SPEAKUP_ROOT/latents/mvp_actions" "$3" --part "${SLURM_ARRAY_TASK_ID:-0}" --parts "${4:-1}"
        ;;
    panorama)
        uv run --no-sync -m stage2.data.cache train "$benchmark/starss23" "$benchmark/scale/cache" \
            "$SPEAKUP_STAGE2/cache" "$configuration" --part "$SLURM_ARRAY_TASK_ID" --parts 3
        ;;
    synthetic)
        uv run --no-sync -m stage2.data.cache synthetic "$configuration" stage2/configs/stage2_acoustics.yaml \
            "$base/benchmark-assets/sounds/1s_all" "$SPEAKUP_STAGE2/cache" --part "$SLURM_ARRAY_TASK_ID" --parts 2
        ;;
    fit|fit-stream)
        options=(--stage2)
        if [[ "$task" == fit-stream ]]; then
            options=("fit.output=$SPEAKUP_STAGE2/fit-stream" --stage2 --stream-observations)
        fi
        uv run --no-sync -m stage2.finetune "$configuration" "${options[@]}"
        ;;
    eval)
        uv run --no-sync -m stage2.evals.transition stage2 "$configuration" "$benchmark/scale/fits" "$benchmark/rank-67" \
            "evaluation.euler_steps=$3" --output "$SPEAKUP_STAGE2/fit/held-out-results-euler$3.json"
        ;;
    transition-fit)
        uv run --no-sync -m stage2.transition stage2/configs/transition.yaml
        ;;
    transition-camera-fit)
        export SPEAKUP_AC_WARM_START="$4"
        uv run --no-sync -m stage2.transition stage2/configs/transition_camera.yaml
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
            uv run --no-sync -m stage2.evals.transition heldout "$SPEAKUP_AC/fit" "$SPEAKUP_STAGE2/cache" \
                "$benchmark/scale/fits" "$benchmark/rank-67" \
                --counterstrike-latents "$prior/counterstrike1k/latents" "${options[@]}"
        done
        uv run --no-sync -m stage2.evals.policy inspection "$SPEAKUP_AC/fit" "$SPEAKUP_STAGE2/cache" \
            "$prior/fit/one-policy"
        ;;
    transition-refine)
        export SPEAKUP_AC_WARM_START="$4"
        uv run --no-sync -m stage2.transition stage2/configs/transition_refine.yaml --refine
        ;;
    transition-eval)
        uv run --no-sync -m stage2.evals.transition heldout "$SPEAKUP_AC/fit" "$SPEAKUP_STAGE2/cache" \
            "$benchmark/scale/fits" "$benchmark/rank-67"
        ;;
    transition-policy)
        uv run --no-sync -m stage2.policy inspection "$SPEAKUP_AC/fit" "$SPEAKUP_STAGE2/cache" \
            stage2/configs/transition_policy.yaml
        ;;
    transition-replay-policy)
        uv run --no-sync -m stage2.policy inspection "$4/fit" "$SPEAKUP_STAGE2/cache" \
            stage2/configs/replay_policy.yaml "$SPEAKUP_AC/policy"
        ;;
    transition-gameplay-encode)
        uv run --no-sync -m stage2.data.cache media stage2/configs/gameplay_data.yaml "$SPEAKUP_AC/cache" \
            "$SPEAKUP_ROOT/latents/mvp_actions" "$4" --part "${SLURM_ARRAY_TASK_ID:-0}" \
            --parts "${5:-1}" --full-gameplay-controls
        ;;
    transition-gameplay-cs1k)
        uv run --no-sync -m stage2.data.counterstrike1k "$5/fit" "$4/release.parquet" "$4/index-360p.parquet" \
            "$SPEAKUP_AC/cache/counterstrike1k-test" stage2/configs/counterstrike1k.yaml --full-gameplay-controls
        ;;
    transition-gameplay-fit|transition-gameplay-prior)
        if [[ "$task" == transition-gameplay-fit ]]; then
            export SPEAKUP_AC_WARM_START="$4"
            uv run --no-sync -m stage2.transition stage2/configs/transition_gameplay.yaml
        fi
        uv run --no-sync -m stage2.policy gameplay-prior "$SPEAKUP_AC/fit" stage2/configs/gameplay_prior.yaml
        ;;
    transition-gameplay-eval)
        uv run --no-sync -m stage2.evals.policy gameplay "$SPEAKUP_AC/fit" "$SPEAKUP_AC/fit/gameplay-planning-results.json" \
            "$SPEAKUP_AC/cache/opencs2-validation" "$SPEAKUP_AC/cache/opencs2-test"
        ;;
    transition-gameplay-transfer)
        uv run --no-sync -m stage2.evals.policy gameplay "$SPEAKUP_AC/fit" "$SPEAKUP_AC/fit/gameplay-transfer-results.json" \
            "$SPEAKUP_AC/cache/counterstrike1k-test"
        ;;
    transition-counterstrike1k)
        source="$SPEAKUP_AC/counterstrike1k"
        if [[ ! -d "$source/latents" ]]; then
            uv run --no-sync -m stage2.data.counterstrike1k "$SPEAKUP_AC/fit" "$source/release.parquet" \
                "$source/index-360p.parquet" "$source/latents" stage2/configs/counterstrike1k.yaml
        fi
        uv run --no-sync -m stage2.evals.transition counterstrike1k "$SPEAKUP_AC/fit" "$source/latents" "$source/results.json"
        ;;
    *)
        printf 'Unknown Stage 2 task: %s\n' "$task" >&2
        exit 2
        ;;
esac
