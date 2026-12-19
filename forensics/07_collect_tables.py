#!/usr/bin/env python3
"""Collect all results/pair__*.summary.json and results/delta__*.summary.json into two flat CSV tables.
Usage: python 07_collect_tables.py [--results results]
"""
import argparse, csv, glob, json, os

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.results, "pair__*.summary.json"))):
        d = json.load(open(f))
        for g, s in d["summary"].items():
            rows.append(dict(file=os.path.basename(f), a=d["a"], b=d["b"], base=d["base"], fp16_matched=d["fp16_matched"],
                             n_shared=d["n_shared"], n_shape_mismatch=len(d["shape_mismatch"]), block=g,
                             n_tensors=s["n_tensors"], d_ab=s["d_ab"], d_a_base=s["d_a0"], d_b_base=s["d_b0"],
                             cos_delta_pooled=s["cos_d"], cos_delta_median=s["cos_d_median_per_tensor"],
                             n_identical_ab=s["n_identical_ab"], n_identical_a_base=s["n_identical_a0"],
                             n_identical_b_base=s["n_identical_b0"]))
    with open(os.path.join(a.results, "summary_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rows2 = []
    for f in sorted(glob.glob(os.path.join(a.results, "delta__*.summary.json"))):
        d = json.load(open(f))
        for g, s in d["summary"].items():
            rows2.append(dict(file=os.path.basename(f), a=d["a"], base=d["base"], dtype_a=d["dtype_a"], dtype_base=d["dtype_base"],
                              n_tensors_a=d["n_tensors_a"], n_compared=d["n_compared"], not_in_base=";".join(d["not_in_base"]),
                              n_shape_mismatch=len(d["shape_mismatch"]), block=g, **s))
    with open(os.path.join(a.results, "summary_delta_vs_base.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0])); w.writeheader(); w.writerows(rows2)
    for r in rows:
        if r["block"] in ("encoder", "decoder"):
            print(f"{r['file'][6:-13]:62s} {r['block']:8s} dAB={r['d_ab']:.4f} dA0={r['d_a_base']:.4f} dB0={r['d_b_base']:.4f} "
                  f"cos={r['cos_delta_pooled']:.4f} med={r['cos_delta_median']:.4f} A==B:{r['n_identical_ab']}/{r['n_tensors']}")

if __name__ == "__main__":
    main()
