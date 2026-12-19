#!/usr/bin/env bash
# External public data used by the probes and by the outside-split comparison. About 1.4 GB.
# Everything goes to $MIA_WORK/ext. No Hugging Face token is needed; gated datasets are not used.
#
#   export MIA_WORK=/path/to/scratch
#   bash 00_fetch_external.sh
set -eu
: "${MIA_WORK:?set MIA_WORK}"
E="$MIA_WORK/ext"
HF=https://huggingface.co/datasets

# 1. FLEURS dev clips (ja, ko, fr, Mandarin): the first 24 MB of each tarball is enough for 20 clips.
for l in ja_jp ko_kr fr_fr cmn_hans_cn; do
  mkdir -p "$E/fleurs/$l"
  curl -s -m 60 -L -o "$E/fleurs/$l/dev.tsv" "$HF/google/fleurs/resolve/main/data/$l/dev.tsv"
  curl -s -m 300 -L -r 0-24000000 "$HF/google/fleurs/resolve/main/data/$l/audio/dev.tar.gz" | tar xz -C "$E/fleurs/$l" 2>/dev/null || true
  echo "fleurs $l: $(find "$E/fleurs/$l" -name '*.wav' | wc -l) clips"
done

# 2. Natural (human) Hakka: 100 Sixian dictionary entries from the ungated ouob/hakkadict_210430_sixian.
mkdir -p "$E/hakkadict"
curl -s -m 60 -o "$E/hakkadict/rows.json" \
  "https://datasets-server.huggingface.co/rows?dataset=ouob%2Fhakkadict_210430_sixian&config=default&split=train&offset=3000&length=100"
python3 - "$E/hakkadict" <<'PY'
import json, os, sys, urllib.request
d = sys.argv[1]
out = []
for r in json.load(open(os.path.join(d, "rows.json")))["rows"]:
    row = r["row"]
    fn = os.path.join(d, f"hd_{row['id']}.mp3")
    if not os.path.exists(fn):
        try:
            urllib.request.urlretrieve(row["path"][0]["src"], fn)   # signed URL, valid for a short time
        except Exception as e:
            print("skip", row["id"], e)
            continue
    out.append({"id": f"hd_{row['id']}", "audio": fn, "sentence": row["text"], "thrs": row["text_thrs"]})
json.dump(out, open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False)
print("hakkadict:", len(out), "clips")
PY

# 3. Common Voice 22 split files and the "other" audio shards, from the ungated mirror fsicoli/common_voice_22_0.
CV="$HF/fsicoli/common_voice_22_0/resolve/main"
for l in zh-TW nan-tw; do
  mkdir -p "$E/cv22/$l"
  for s in train dev test validated other invalidated; do curl -s -m 300 -L -o "$E/cv22/$l/$s.tsv" "$CV/transcript/$l/$s.tsv"; done
done
mkdir -p "$E/cv22/en" "$E/cv22_audio"
for s in test dev; do curl -s -m 300 -L -o "$E/cv22/en/$s.tsv" "$CV/transcript/en/$s.tsv"; done
for f in zh-TW/other/zh-TW_other_0.tar zh-TW/other/zh-TW_other_1.tar nan-tw/other/nan-tw_other_0.tar; do
  curl -s -m 1800 -L -o "$E/cv22_audio/$(basename "$f")" "$CV/audio/$f"
done
ls -la "$E/cv22_audio"
