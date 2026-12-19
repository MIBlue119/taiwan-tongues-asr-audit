#!/usr/bin/env python3
"""Is (A - base) low-rank (i.e. a merged LoRA/adapter) or full-rank (full fine-tuning)?

For a sample of 2-D weight matrices it computes the singular values of the delta and reports
  stable rank  = ||D||_F^2 / ||D||_2^2
  r90 / r99    = number of singular values needed for 90% / 99% of the squared Frobenius norm
A merged LoRA of rank r gives r90 <= r (typically 8..64) for a 1280x1280 matrix; full fine-tuning
gives hundreds.  Note: with fp16 checkpoints the rounding noise (~1e-4 relative) is full-rank, so a
low-rank delta would still show up as a sharp knee followed by a flat noise floor.

Usage: python 05_delta_rank.py A [--base openai/whisper-large-v2] --out results/rank__A.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lineage_lib import open_model  # noqa: E402

NAMES = ([f"encoder.layers.{i}.self_attn.{p}.weight" for i in (0, 16, 31) for p in ("q_proj", "v_proj")]
         + [f"decoder.layers.{i}.self_attn.{p}.weight" for i in (0, 16, 31) for p in ("q_proj", "v_proj")]
         + [f"decoder.layers.{i}.encoder_attn.{p}.weight" for i in (0, 16, 31) for p in ("q_proj", "v_proj")]
         + [f"encoder.layers.{i}.fc1.weight" for i in (16,)] + [f"decoder.layers.{i}.fc2.weight" for i in (16,)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("--base", default="openai/whisper-large-v2"); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A, Z = open_model(args.a), open_model(args.base)
    res = []
    for n in NAMES:
        a, z = np.asarray(A.get(n)), np.asarray(Z.get(n))
        if a.dtype == np.float16 or z.dtype == np.float16:
            z = z.astype(np.float16)
        d = a.astype(np.float64) - z.astype(np.float64)
        s = np.linalg.svd(d, compute_uv=False)
        e = np.cumsum(s ** 2) / np.sum(s ** 2)
        r = dict(name=n, shape=list(d.shape), fro=float(np.sqrt((s ** 2).sum())), sigma_max=float(s[0]),
                 stable_rank=float((s ** 2).sum() / s[0] ** 2), r90=int(np.searchsorted(e, 0.90) + 1),
                 r99=int(np.searchsorted(e, 0.99) + 1), top8=[float(x) for x in s[:8]],
                 sigma_at=[float(s[k]) for k in (15, 63, 255, 639, len(s) - 1)])
        res.append(r)
        print(f"{n:48s} stable_rank={r['stable_rank']:7.1f} r90={r['r90']:5d} r99={r['r99']:5d} of {len(s)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(dict(a=args.a, base=args.base, results=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
