#!/usr/bin/env python3
"""Per-tensor weight comparison of two Whisper checkpoints relative to a common base.

Usage:
  python 03_compare_weights.py A B [--base openai/whisper-large-v2] [--out results/x.csv]

A / B / BASE are HF repo ids or local paths (safetensors, pytorch .bin, or CTranslate2 model.bin).
For every shared tensor it reports
  d_ab   = ||A-B|| / ||B||          cos_ab = cos(A, B)
  d_a0   = ||A-base|| / ||base||    d_b0   = ||B-base|| / ||base||
  cos_d  = cos(A-base, B-base)      (delta cosine: ~0 => independent fine-tunes, >0 => shared lineage)
If any of the three files is float16, all three are rounded through float16 first so that the
quantisation is matched (identical underlying weights then give exactly 0).
Also writes a per-group summary JSON next to the CSV (pooled over tensors).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lineage_lib import open_model, group_of, f64  # noqa: E402


def is_fp16(m, name):
    return np.asarray(m.get(name)).dtype == np.float16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--base", default="openai/whisper-large-v2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-fp16-match", action="store_true")
    args = ap.parse_args()

    A, B, Z = open_model(args.a), open_model(args.b), open_model(args.base)
    ka, kb, kz = set(A.keys()), set(B.keys()), set(Z.keys())
    names = sorted(ka & kb & kz)
    probe = "encoder.layers.0.fc1.weight"
    fp16 = (not args.no_fp16_match) and any(is_fp16(m, probe) for m in (A, B, Z))
    rows, skipped = [], []
    acc = {}
    for n in names:
        a, b, z = A.get(n), B.get(n), Z.get(n)
        if a.shape != b.shape or a.shape != z.shape:
            skipped.append((n, a.shape, b.shape, z.shape)); continue
        if not np.issubdtype(np.asarray(a).dtype, np.floating):
            continue
        a, b, z = f64(a, fp16), f64(b, fp16), f64(z, fp16)
        da, db, dab = a - z, b - z, a - b
        s = dict(aa=a @ a, bb=b @ b, zz=z @ z, ab=a @ b, dab=dab @ dab, da=da @ da, db=db @ db, dadb=da @ db)
        g = group_of(n)
        for key in (g, "ALL"):
            t = acc.setdefault(key, dict(n_tensors=0, n_params=0, n_identical_ab=0, n_identical_a0=0, n_identical_b0=0,
                                         **{k: 0.0 for k in s}))
            for k, v in s.items():
                t[k] += float(v)
            t["n_tensors"] += 1; t["n_params"] += a.size
            t["n_identical_ab"] += int(s["dab"] == 0); t["n_identical_a0"] += int(s["da"] == 0)
            t["n_identical_b0"] += int(s["db"] == 0)
        sq = np.sqrt
        rows.append(dict(
            name=n, group=g, shape="x".join(map(str, A.get(n).shape)), n=a.size,
            d_ab=sq(s["dab"] / s["bb"]) if s["bb"] else float("nan"),
            cos_ab=s["ab"] / sq(s["aa"] * s["bb"]) if s["aa"] * s["bb"] else float("nan"),
            d_a0=sq(s["da"] / s["zz"]) if s["zz"] else float("nan"),
            d_b0=sq(s["db"] / s["zz"]) if s["zz"] else float("nan"),
            cos_d=s["dadb"] / sq(s["da"] * s["db"]) if s["da"] * s["db"] else float("nan"),
            max_abs_ab=float(np.abs(dab).max()), identical_ab=bool(s["dab"] == 0),
            identical_a0=bool(s["da"] == 0), identical_b0=bool(s["db"] == 0)))
    summ = {}
    for g, t in acc.items():
        sq = np.sqrt
        per = [r for r in rows if g == "ALL" or r["group"] == g]
        cds = [r["cos_d"] for r in per if r["cos_d"] == r["cos_d"]]
        summ[g] = dict(
            n_tensors=t["n_tensors"], n_params=t["n_params"],
            d_ab=sq(t["dab"] / t["bb"]), cos_ab=t["ab"] / sq(t["aa"] * t["bb"]),
            d_a0=sq(t["da"] / t["zz"]), d_b0=sq(t["db"] / t["zz"]),
            cos_d=(t["dadb"] / sq(t["da"] * t["db"])) if t["da"] * t["db"] else None,
            cos_d_median_per_tensor=float(np.median(cds)) if cds else None,
            cos_d_min_per_tensor=float(np.min(cds)) if cds else None,
            cos_d_max_per_tensor=float(np.max(cds)) if cds else None,
            n_identical_ab=t["n_identical_ab"], n_identical_a0=t["n_identical_a0"], n_identical_b0=t["n_identical_b0"])
    out = dict(a=args.a, b=args.b, base=args.base, fp16_matched=fp16, n_shared=len(names),
               only_a=sorted(ka - kb)[:50], only_b=sorted(kb - ka)[:50], not_in_base=sorted((ka & kb) - kz)[:50],
               shape_mismatch=[list(map(str, s)) for s in skipped], summary=summ)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        json.dump(out, open(os.path.splitext(args.out)[0] + ".summary.json", "w"), indent=1)
    print(f"A={args.a}\nB={args.b}\nbase={args.base}\nfp16_matched={fp16} shared={len(names)} "
          f"only_a={len(ka-kb)} only_b={len(kb-ka)} shape_mismatch={len(skipped)}")
    print(f"{'group':14s} {'#t':>4s} {'d(A,B)':>10s} {'d(A,base)':>10s} {'d(B,base)':>10s} {'cos_delta':>9s} "
          f"{'med':>7s} {'A==B':>5s} {'A==0':>5s} {'B==0':>5s}")
    for g in ("enc_frontend", "encoder", "decoder", "dec_pos_embed", "tok_embed", "ALL"):
        if g in summ:
            s = summ[g]
            cd = "nan" if s["cos_d"] is None else f"{s['cos_d']:.4f}"
            md = "nan" if s["cos_d_median_per_tensor"] is None else f"{s['cos_d_median_per_tensor']:.4f}"
            print(f"{g:14s} {s['n_tensors']:4d} {s['d_ab']:10.3e} {s['d_a0']:10.3e} {s['d_b0']:10.3e} {cd:>9s} "
                  f"{md:>7s} {s['n_identical_ab']:5d} {s['n_identical_a0']:5d} {s['n_identical_b0']:5d}")


if __name__ == "__main__":
    main()
