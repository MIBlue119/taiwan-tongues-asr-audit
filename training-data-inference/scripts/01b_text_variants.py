#!/usr/bin/env python
"""Alternative reference texts for the Taiwanese (nan-tw) samples.

Common Voice nan-tw sentences have the form 漢字（lomaji）. A model could have been trained on
the full string, on the October 2025 TSV (where tone diacritics were destroyed and became "?"),
or on the Han characters only. Each variant is scored separately.
Writes results/samples_hokkien_variants.jsonl with fields sentence_old, hanzi, lomaji.
"""
import re

import common as C

rows = C.read_jsonl(C.RESULTS / "samples_hokkien.jsonl")
out = []
for r in rows:
    m = re.match(r"^(.*?)（(.*)）\s*$", r["sentence"])
    r["hanzi"] = (m.group(1) if m else r["sentence"]).strip()
    r["lomaji"] = (m.group(2) if m else "").strip()
    r["has_paren"] = bool(m)
    out.append(r)
C.write_jsonl(C.RESULTS / "samples_hokkien_variants.jsonl", out)
print(len(out), sum(r["has_paren"] for r in out), sum(r["sentence_old"] != r["sentence"] for r in out), out[0])
