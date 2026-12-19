#!/usr/bin/env bash
# Offline rerun in the audit environment. No package installation or upstream launchers.
set -euo pipefail
cd "$(dirname "$0")/.."
export HOME="$PWD/.home" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba"
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
envs=$CONDA_ENVS
evalpy=$AUDIT_WORK/work/eval/venv/bin/python
newpy=$ENV_T5/bin/python
mkdir -p results
probe_transformers() {
    "$1" -sB -u scripts/roundtrip.py >"results/$2.log" 2>&1
    "$1" -sB scripts/save_probe.py >"results/$2.model.log" 2>&1
}
probe_transformers "$envs/env-t35/bin/python" envs-env-t35
probe_transformers "$envs/env-t37/bin/python" envs-env-t37
probe_transformers "$envs/env-t44/bin/python" env-t44
probe_transformers "$newpy" env-t5
"$envs/env-t37/bin/python" -sB scripts/flags.py >results/flags_envs.txt
"$envs/env-t44/bin/python" -sB scripts/flags.py >results/flags_flux.txt
"$newpy" -sB scripts/flags.py >results/flags_env-t5.txt
for name in env-t35 env-aux; do
    "$envs/$name/bin/python" -sB scripts/lazy.py >"results/lazy_$name.txt" 2>&1
done
"$evalpy" -sB scripts/audit.py
"$evalpy" -sB scripts/weights.py >results/weights.txt
"$evalpy" -sB scripts/decode.py >results/decode.tsv
# Optional two-step CPU run. A fresh directory avoids inadvertent checkpoint resumption.
if [[ "${1:-}" == "--mini" ]]; then
    if [[ -e mini ]]; then echo "Use a fresh mini directory for a clean experiment." >&2; exit 1; fi
    LD_LIBRARY_PATH="$envs/audioghost/lib" "$envs/audioghost/bin/python" -sB scripts/mini.py >results/mini.log 2>&1
    "$evalpy" -sB scripts/mini_diff.py
fi
