#!/usr/bin/env python
"""Token length of every transcript in the published demo datasets (current and October 2025
revisions), as the training script would see it: 4 prefix tokens + text + <|endoftext|>, minus the
leading start token that the collator strips. A decoder position row j can only receive gradient if
some label is longer than j, so the maximum here bounds which rows the published script could
change when run on the published data. Writes results/label_lengths.json.
"""
import json

import numpy as np
from transformers import WhisperTokenizerFast

import common as C

tok = WhisperTokenizerFast.from_pretrained(C.MODELS["large-v2"])
out = {}
for rev, quoted in (("new", True), ("old", False)):
    for lang in ("zhtw", "hokkien", "hakka", "en"):
        for split in ("train", "test"):
            p = C.WORK / "meta" / rev / f"{lang}.{split}.tsv"
            if not p.exists():
                continue
            sents = [r.get("sentence") or "" for r in C.read_tsv(p, quoted=quoted)]
            n = np.array([len(x) for x in tok(sents, add_special_tokens=False).input_ids]) + 4  # zh/transcribe/notimestamps + eot
            out[f"{rev}/{lang}/{split}"] = {"n": int(len(n)), "median": float(np.median(n)), "p99": float(np.percentile(n, 99)),
                                           "max": int(n.max()), "n_over_100": int((n > 100).sum()), "n_over_448": int((n > 448).sum())}
            print(rev, lang, split, out[f"{rev}/{lang}/{split}"], flush=True)
(C.RESULTS / "label_lengths.json").write_text(json.dumps(out, indent=1))
