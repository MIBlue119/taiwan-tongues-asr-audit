#!/usr/bin/env bash
# Reproduce the whole benchmark: download -> convert -> transcribe -> score.
# Everything is resumable; re-running skips finished work.
#
#   uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
#   PYTHON=.venv/bin/python ./run_all.sh
#
# Optional environment variables (see common.py):
#   EVAL_CACHE_DIR (default ./cache)  EVAL_DATA_DIR  EVAL_CT2_DIR  EVAL_RESULTS_DIR  HF_HOME
#   MODELS / LANGS / SPLITS / CONFIGS  space-separated subsets
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-whisper-large-v2 taiwan-tongues-v1.0 breeze-asr-26 breeze-asr-25}"
LANGS="${LANGS:-zhtw hokkien hakka en}"
SPLITS="${SPLITS:-test trainsample}"
CONFIGS="${CONFIGS:-common upstream}"
# The upstream decoding settings are only run on the test split (as in the published results).
SKIP="${SKIP:-upstream:trainsample}"

# faster-whisper (CTranslate2) needs cuBLAS + cuDNN 9 on the loader path.
NV_LIBS="$("$PYTHON" - <<'EOF'
import importlib.util, os
out = []
for pkg in ("nvidia.cublas", "nvidia.cudnn"):
    spec = importlib.util.find_spec(pkg)
    if spec and spec.submodule_search_locations:
        out.append(os.path.join(list(spec.submodule_search_locations)[0], "lib"))
print(":".join(out))
EOF
)"
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# shellcheck disable=SC2086
"$PYTHON" download.py data --langs $LANGS
if [[ " $SPLITS " == *" trainsample "* ]]; then
  # shellcheck disable=SC2086
  "$PYTHON" download.py trainsample --langs $LANGS
fi
# shellcheck disable=SC2086
"$PYTHON" download.py models --models $MODELS
"$PYTHON" leakage.py

for model in $MODELS; do
  # one process per model: the model is loaded once and reused for every language/split/config
  # shellcheck disable=SC2086
  "$PYTHON" run_asr.py --model "$model" --lang $LANGS --split $SPLITS --config $CONFIGS --skip $SKIP
done

# shellcheck disable=SC2086
"$PYTHON" score.py --splits $SPLITS --configs $CONFIGS

"$PYTHON" verify.py --configs $CONFIGS
