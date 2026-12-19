#!/usr/bin/env python3
"""Is checkpoint A just the unmodified base? Per-tensor delta norms of A against a base checkpoint.

Usage: python 04_delta_vs_base.py A [--base openai/whisper-large-v2] --out results/delta__A__vs__base.csv

A / base: HF repo id or local path (safetensors, sharded safetensors, pytorch .bin, CTranslate2 model.bin).
If A or base is float16, base is rounded to float16 before comparing ("identical within float16
rounding": the delta is then exactly zero when A == fp16(base)).
Per tensor: ||base||, ||A-base||, relative delta, max |A-base|, fraction of elements that differ, bit-identical flag.
The summary JSON gives, per block, tensor counts, identical counts, pooled / mean / max relative delta,
and lists tensors of A that were NOT compared (missing in base or shape mismatch).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lineage_lib import open_model, group_of, f64  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("--base", default="openai/whisper-large-v2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A, Z = open_model(args.a), open_model(args.base)
    ka, kz = set(A.keys()), set(Z.keys())
    probe = "encoder.layers.0.fc1.weight"
    dt_a, dt_z = str(np.asarray(A.get(probe)).dtype), str(np.asarray(Z.get(probe)).dtype)
    fp16 = "float16" in (dt_a, dt_z)
    rows, mism = [], []
    for n in sorted(ka & kz):
        a, z = A.get(n), Z.get(n)
        if a.shape != z.shape:
            mism.append([n, list(a.shape), list(z.shape)]); continue
        shape = "x".join(map(str, a.shape))
        a, z = f64(a, fp16), f64(z, fp16)
        d = a - z
        nz, nd = float(np.sqrt(z @ z)), float(np.sqrt(d @ d))
        rows.append(dict(name=n, group=group_of(n), shape=shape, n=a.size, norm_base=nz, norm_a=float(np.sqrt(a @ a)),
                         norm_delta=nd, rel_delta=nd / nz if nz else float("nan"), max_abs_delta=float(np.abs(d).max()),
                         frac_elements_changed=float(np.count_nonzero(d)) / a.size, identical=bool(nd == 0)))
    summ = {}
    for g in sorted({r["group"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        rel = np.array([r["rel_delta"] for r in rs])
        summ[g] = dict(n_tensors=len(rs), n_params=int(sum(r["n"] for r in rs)),
                       n_identical=int(sum(r["identical"] for r in rs)),
                       frac_tensors_identical=float(np.mean([r["identical"] for r in rs])),
                       pooled_rel_delta=float(np.sqrt(sum(r["norm_delta"] ** 2 for r in rs) / sum(r["norm_base"] ** 2 for r in rs))),
                       mean_rel_delta=float(np.nanmean(rel)), median_rel_delta=float(np.nanmedian(rel)),
                       min_rel_delta=float(np.nanmin(rel)), max_rel_delta=float(np.nanmax(rel)),
                       argmax_rel_delta=rs[int(np.nanargmax(rel))]["name"],
                       frac_elements_changed=float(sum(r["frac_elements_changed"] * r["n"] for r in rs) / sum(r["n"] for r in rs)))
    out = dict(a=args.a, base=args.base, dtype_a=dt_a, dtype_base=dt_z, base_rounded_to_fp16=fp16,
               n_tensors_a=len(ka), n_tensors_base=len(kz), n_compared=len(rows),
               not_in_base=sorted(ka - kz), not_in_a=sorted(kz - ka), shape_mismatch=mism, summary=summ)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(out, open(os.path.splitext(args.out)[0] + ".summary.json", "w"), indent=1)
    print(f"A={args.a} ({dt_a})  base={args.base} ({dt_z})  base_rounded_to_fp16={fp16}")
    print(f"tensors: A={len(ka)} base={len(kz)} compared={len(rows)} not_in_base={len(ka-kz)} not_in_a={len(kz-ka)} "
          f"shape_mismatch={len(mism)}")
    print(f"{'block':14s} {'#t':>5s} {'ident':>5s} {'pooled':>10s} {'mean':>10s} {'min':>10s} {'max':>10s} {'elem_changed':>12s}")
    for g, s in summ.items():
        print(f"{g:14s} {s['n_tensors']:5d} {s['n_identical']:5d} {s['pooled_rel_delta']:10.3e} {s['mean_rel_delta']:10.3e} "
              f"{s['min_rel_delta']:10.3e} {s['max_rel_delta']:10.3e} {s['frac_elements_changed']:12.4f}")


if __name__ == "__main__":
    main()
