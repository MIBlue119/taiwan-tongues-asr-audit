#!/usr/bin/env bash
set -euo pipefail
: "${HF_HOME:?Set HF_HOME to a readable cache with the snapshots in pins.tsv}"
here=$(cd -- "$(dirname -- "$0")" && pwd)
export RESULTS="${RESULTS:-$here/../results}"
mkdir -p "$RESULTS"
export TMPDIR="$RESULTS" TORCH_HOME="$RESULTS" XDG_CACHE_HOME="$RESULTS"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$here"
python3 inventory.py metadata CT SY HF V1 V2 V3 B25 TH OU XA SM
python3 hashes.py HF CT SY V1 V2 TH TW B25 SH B26 NY OU XA
python3 compare.py full V2 HF CT SY B25 TH V1
python3 compare.py extended V2 HF CT B25 TH B26 SH
python3 compare.py taiwan V2 HF CT TH TW B25 SH B26
python3 verify.py
python3 summary.py full extended taiwan
python3 layer_fit.py
for file in listings listings_search search_blobs hub_blobs commit_weights; do
    if [ ! -e "$RESULTS/$file.tsv" ]; then cp "$here/../results/$file.tsv" "$RESULTS/"; fi
done
python3 candidates.py
python3 audit_tables.py
python3 auxiliary.py
python3 extended_cpu.py
python3 joint_stats.py
python3 nearest.py
python3 scope.py
python3 check_release.py
