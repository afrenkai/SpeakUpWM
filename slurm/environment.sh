if [[ "${1:-}" == offline ]]; then
    module load "${@:2}"
    requested_extra=
else
    module load cuda ffmpeg git
    SPEAKUP_ROOT=/scratch/afrenk/speakup
    requested_extra=${SPEAKUP_EXTRA:-}
fi
export SPEAKUP_ROOT=${SPEAKUP_ROOT:-/scratch/afrenk/speakup}
export PATH="$HOME/.local/bin:$PATH"
ffmpeg_prefix=$(dirname "$(dirname "$(command -v ffmpeg)")")
export LD_LIBRARY_PATH="$ffmpeg_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME=/scratch/afrenk/huggingface UV_CACHE_DIR=/scratch/afrenk/uv_cache
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

capabilities=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
first_gpu=${capabilities%%$'\n'*}
capability=${first_gpu%%.*}
extra=${requested_extra:-$capability}
case "$extra" in
    8) extra=ampere ;;
    9) extra=hopper ;;
    10|12) extra=ampere13 ;;
    ampere|ampere13|hopper|cpu) ;;
    *) printf 'No dependency extra for %s\n' "${extra:-unknown GPU capability}" >&2; return 1 ;;
esac
export UV_PROJECT_ENVIRONMENT="$SPEAKUP_ROOT/venvs/$extra"

if [[ "${1:-}" == offline ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
else
    export SPEAKUP_CAPABILITY="$capability" SPEAKUP_EXTRA="$extra"
    export SPEAKUP_RUNS="$SPEAKUP_ROOT/stage1"
    export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
    export TRITON_CACHE_DIR="$SPEAKUP_ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$SPEAKUP_ROOT/cache/inductor"
    set -a
    source "${ENV_FILE:-.env}"
    set +a
fi
