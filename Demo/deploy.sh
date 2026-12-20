#!/bin/bash
set -e
export SPEAKUP_MODEL_PATH=SpeakUpWM/SpeakUp-Base
export SPEAKUP_WORLD_PATH=SpeakUpWM/SpeakUp-World
export SPEAKUP_POLICY_PATH=SpeakUpWM/SpeakUp-Policy
uv run --no-sync -m modal run -e main -m Demo.backend.deploy::cache_app.warm_cache
uv run --no-sync -m modal deploy -e main -m Demo.backend.deploy::app
