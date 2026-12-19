#!/usr/bin/env bash
# Full pipeline, sequential on one GPU, resumable (each step skips work already on disk).
#
#   export PYTHON=/path/to/venv/bin/python        # see requirements.txt
#   export HF_HOME=/path/to/hf-cache              # models + dataset snapshots (about 35 GB)
#   export MIA_WORK=/path/to/scratch              # extracted audio, checkpoints, logs (about 6 GB)
#   export BATCH=4 MIA_GPU_FRAC=0.3               # optional: scoring batch size, hard GPU memory cap
#   ./run_all.sh [stage ...]                      # default: all stages in order
#
# Stages: build score_main pad behaviour variants outside posctl formats weights analyze   (optional: controls)
set -u
cd "$(dirname "$0")/scripts"
PY="${PYTHON:-python}"
R=../results
score() {  # tag model prompt samples audio_lang [text_field] [name]
  "$PY" 02_score.py --model "$2" --name "${7:-$2}" --prompt-lang "$3" --samples "$4" --audio-dir "$MIA_WORK/audio/$5" \
      --text-field "${6:-sentence}" --out "$R/scores/$1__${7:-$2}__$3.jsonl.gz" --batch "${BATCH:-8}" --workers "${WORKERS:-4}" 2>&1 | grep --line-buffered -v -i warn
}
V=$R/samples_hokkien_variants.jsonl
NAN=thomas0104/whisper-large-v2-nan-tw-only-char   # large-v2 fine-tuned on Common Voice nan-tw, Han characters only

build() {      # demo datasets -> matched samples, extracted audio, probe set (CPU; needs network on first run)
  "$PY" 01_build_samples.py && "$PY" 01b_text_variants.py && "$PY" 01c_format_variants.py
  "$PY" 10_outside_split.py     # needs the Common Voice 22 files under $MIA_WORK/ext, see TRAINING_DATA.md
  "$PY" 04_positive_control.py prepare --n-filler "${PC_FILLER:-2600}"
  "$PY" 05_behaviour.py build   # needs the FLEURS / Hakka dictionary clips under $MIA_WORK/ext
  "$PY" 12_label_lengths.py
}
score_main() { # target and reference model on the four demo sets
  for m in ministry large-v2; do
    score zhtw    "$m" zh $R/samples_zhtw.jsonl zhtw
    score hokkien "$m" zh $R/samples_hokkien.jsonl hokkien
    score hakka   "$m" zh $R/samples_hakka.jsonl hakka
    score en      "$m" en $R/samples_en.jsonl en
    score en      "$m" zh $R/samples_en.jsonl en
  done
}
pad() {        # decoder-side probes: padding, prompt positions, timestamp segmentation
  for s in 08_pad_probe.py 08b_fill_probe.py 08c_prefix_probe.py 08d_timestamp_probe.py; do "$PY" $s 2>&1 | grep -v -i -E "warn|deprecated|attention mask" | cut -c1-400; done
}
behaviour() { for m in ministry large-v2; do "$PY" 05_behaviour.py run --model $m 2>&1 | grep --line-buffered -v -i warn; done; }
variants() {   # Taiwanese transcripts: October 2025 text (damaged diacritics), Han characters only, romanisation only
  for m in ministry large-v2; do
    for v in sentence_old hanzi lomaji; do score "hokkien-$v" "$m" zh $V hokkien $v; done
  done
  score hokkien-hanzi "$NAN" zh $V hokkien hanzi nan-tw-only-char
}
outside() {    # non-members from outside the ministry dataset: Common Voice 22 "other" clips
  for m in ministry large-v2; do
    score zhtw_other    "$m" zh $R/samples_zhtw_other.jsonl zhtw
    score hokkien_other "$m" zh $R/samples_hokkien_other.jsonl hokkien
  done
}
posctl() {     # known-membership control: fine-tune whisper-small, then score members / held-out / test
  "$PY" 04_positive_control.py train --batch "${PC_BATCH:-4}" --save-epochs 1 2 4 2>&1 | grep --line-buffered -v -i warn
  D=$R/positive_control_zhtw_design.jsonl
  "$PY" - <<'PYEOF'
import common as C
rows = [r for r in C.read_jsonl(C.RESULTS / "positive_control_zhtw_design.jsonl") if r["role"] != "filler"]
C.write_jsonl(C.RESULTS / "positive_control_zhtw_eval.jsonl", rows)
PYEOF
  E=$R/positive_control_zhtw_eval.jsonl
  score pc_zhtw openai/whisper-small zh $E zhtw sentence small
  for ep in 1 2 4; do score pc_zhtw "$MIA_WORK/positive_control/small_zhtw/epoch$ep" zh $E zhtw sentence small-ep$ep; done
}
controls() {   # optional, not in the default list and not run for the report: large-v3 as a second reference
  score zhtw    large-v3 zh $R/samples_zhtw.jsonl zhtw
  score hokkien large-v3 zh $R/samples_hokkien.jsonl hokkien
}
formats() {    # same audio, other surface forms of the transcript (punctuation, case, leading space)
  for m in ministry large-v2; do
    score hakka-nopunct "$m" zh $R/samples_hakka_formats.jsonl hakka nopunct
    score hakka-sentence "$m" zh $R/samples_hakka_formats.jsonl hakka sentence
    for v in sentence sp lower_nopunct lower_nopunct_sp; do
      score "en-$v" "$m" en $R/samples_en_formats.jsonl en $v
      score "en-$v" "$m" zh $R/samples_en_formats.jsonl en $v
    done
    # membership comparison repeated on the text form the model itself produces (all matched samples)
    score hakka_norm "$m" zh $R/samples_hakka_norm.jsonl hakka nopunct
    score en_norm    "$m" zh $R/samples_en_norm.jsonl en lower_nopunct
  done
}
weights() {    # CPU + network: reads byte ranges of public checkpoints
  "$PY" 06_weights.py 2>&1 | grep -v -i warn | cut -c1-300
  "$PY" 07_calibrate_extent.py 2>&1 | grep -v -i warn | tail -40
  "$PY" 07b_max_displacement.py 2>&1 | grep -v -i warn | tail -12
}
analyze() { "$PY" 03_analyze.py; "$PY" 09_summarize.py; "$PY" 11_plots.py; }

if [ $# -eq 0 ]; then set -- build score_main pad behaviour variants outside posctl formats weights analyze; fi
for stage in "$@"; do echo "=== $stage $(date +%T)"; "$stage"; done
echo ALL_DONE
