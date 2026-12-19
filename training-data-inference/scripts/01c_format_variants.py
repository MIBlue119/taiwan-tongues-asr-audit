#!/usr/bin/env python
"""Transcript-format variants for Hakka and English, to separate "the model never saw this
text" from "the model saw it in another surface form".

hakka: nopunct          punctuation removed
en:    sp               leading space (the form vanilla Whisper emits; HF fine-tunes drop it)
       lower_nopunct    lower-cased, punctuation removed
       lower_nopunct_sp the same with a leading space
hakka: the 50 test clips plus the first 100 matched train clips; en: the first 150 test clips. Writes results/samples_<lang>_formats.jsonl.
"""
import re
import unicodedata

import common as C


def strip_punct(s: str) -> str:
    return re.sub(r"\s+", " ", "".join(ch for ch in s if unicodedata.category(ch)[0] != "P" or ch == "'")).strip()


for lang in ("hakka", "en"):
    rows = C.read_jsonl(C.RESULTS / f"samples_{lang}.jsonl")
    keep = [r for r in rows if r["group"] == "test"][:150] + [r for r in rows if r["group"] == "train"][: 100 if lang == "hakka" else 0]
    for r in keep:
        r["nopunct"] = strip_punct(r["sentence"])
        if lang == "en":
            r["sp"] = " " + r["sentence"]
            r["lower_nopunct"] = strip_punct(r["sentence"]).lower()
            r["lower_nopunct_sp"] = " " + r["lower_nopunct"]
    C.write_jsonl(C.RESULTS / f"samples_{lang}_formats.jsonl", keep)
    # every matched sample, with the normalised transcript, for the membership comparison in the model's own text form
    for r in rows:
        r["nopunct"] = strip_punct(r["sentence"])
        r["lower_nopunct"] = r["nopunct"].lower()
    C.write_jsonl(C.RESULTS / f"samples_{lang}_norm.jsonl", rows)
    print(lang, len(keep), {k: keep[0][k] for k in keep[0] if k in ("sentence", "nopunct", "sp", "lower_nopunct_sp")})
