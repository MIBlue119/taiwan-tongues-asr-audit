#!/usr/bin/env python
"""Check overlap between each dataset's test.tsv and train.tsv
(same clips / same sentences / same speakers) -> results/leakage.json."""
from __future__ import annotations

import json

import common as C
import textnorm as T
from download import read_tsv, utt_id


def main():
    out = {}
    for lang in C.LANGS:
        test = read_tsv(C.DATA_DIR / lang / "test.tsv")
        train = read_tsv(C.DATA_DIR / lang / "train.tsv")
        r = {"n_test": len(test), "n_train": len(train), "columns": list(test[0].keys())}

        tr_clips = {utt_id(x["path"]) for x in train}
        r["test_clips_also_in_train"] = sum(utt_id(x["path"]) in tr_clips for x in test)

        tr_sent = {x["sentence"].strip() for x in train}
        tr_sent_norm = {T.normalize_common(x["sentence"]) for x in train}
        r["test_utts_sentence_in_train_exact"] = sum(x["sentence"].strip() in tr_sent for x in test)
        r["test_utts_sentence_in_train_normalised"] = sum(
            T.normalize_common(x["sentence"]) in tr_sent_norm for x in test)
        r["test_unique_sentences"] = len({x["sentence"].strip() for x in test})
        r["train_unique_sentences"] = len(tr_sent)

        if "sentence_id" in test[0]:
            tr_sid = {x["sentence_id"] for x in train}
            r["test_utts_sentence_id_in_train"] = sum(x["sentence_id"] in tr_sid for x in test)
        if "client_id" in test[0]:
            tr_spk = {x["client_id"] for x in train}
            te_spk = {x["client_id"] for x in test}
            r["test_speakers"] = len(te_spk)
            r["train_speakers"] = len(tr_spk)
            r["test_speakers_also_in_train"] = len(te_spk & tr_spk)
            r["test_utts_speaker_in_train"] = sum(x["client_id"] in tr_spk for x in test)
        else:
            r["speaker_info"] = "none (single-source TTS; no speaker column)"
        if "locale" in test[0]:
            loc = {}
            for x in test:
                loc[x["locale"]] = loc.get(x["locale"], 0) + 1
            r["test_locale_counts"] = loc
        out[lang] = r
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "leakage.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
