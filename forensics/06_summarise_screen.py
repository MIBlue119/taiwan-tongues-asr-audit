#!/usr/bin/env python3
"""Merge screener shard outputs and print the calibration statistics.

Usage: python 06_summarise_screen.py SHARD.json [SHARD.json ...] --out results/screen_fingerprint
Writes <out>.json (merged, full detail) and <out>.csv (one row per candidate).
"""
import argparse, collections, csv, json
import numpy as np

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("shards", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, head = {}, None
    for f in a.shards:
        d = json.load(open(f)); head = {k: d[k] for k in ("target", "base", "probes", "fp16_matched")}
        for r in d["results"]:
            R[r["repo"]] = r
    R = sorted(R.values(), key=lambda r: r["repo"])
    json.dump(dict(**head, results=R), open(a.out + ".json", "w"), indent=1)
    # The pooled probe cosine is dominated by small tensors and by encoder.conv1, whose fine-tuning delta points the
    # same way in unrelated models. The two 1280x1280 attention matrices are the discriminating probes.
    ENC2D, DEC2D = "encoder.layers.31.self_attn.q_proj.weight", "decoder.layers.31.encoder_attn.q_proj.weight"
    for r in R:
        pp = r.get("per_probe") or {}
        r["cos_enc2d"] = (pp.get(ENC2D) or [None] * 3)[2]
        r["cos_dec2d"] = (pp.get(DEC2D) or [None] * 3)[2]
        r["d_ct_dec2d"] = (pp.get(DEC2D) or [None] * 3)[1]
        r["d_c0_dec2d"] = (pp.get(DEC2D) or [None] * 3)[0]
    cols = ["repo", "status", "createdAt", "gated", "format", "dtypes", "n_probes", "d_c0", "d_ct", "cos_d",
            "cos_enc2d", "cos_dec2d", "d_c0_dec2d", "d_ct_dec2d",
            "name_or_path", "transformers_version", "torch_dtype", "apply_spec_augment", "mask_time_prob",
            "mask_feature_prob", "dropout", "added_tokens_max_id", "weight_sha256"]
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in R:
            c, wi = r.get("config") or {}, r.get("weights_info") or {}
            sha = ";".join(f"{k}:{v.get('sha256')}" for k, v in (r.get("weight_files") or {}).items()
                           if k.endswith(("model.safetensors", "pytorch_model.bin", "model.bin")) or k.startswith("model-"))
            w.writerow([r["repo"], r.get("status"), r.get("createdAt"), r.get("gated"), wi.get("format"),
                        "/".join(wi.get("dtypes") or []), r.get("n_probes"), r.get("d_c0"), r.get("d_ct"), r.get("cos_d"),
                        r.get("cos_enc2d"), r.get("cos_dec2d"), r.get("d_c0_dec2d"), r.get("d_ct_dec2d"),
                        c.get("_name_or_path"), c.get("transformers_version"), c.get("torch_dtype"),
                        c.get("apply_spec_augment"), c.get("mask_time_prob"), c.get("mask_feature_prob"), c.get("dropout"),
                        r.get("added_tokens_max_id"), sha])
    st = collections.Counter(str(r.get("status")).split(":")[0].split(";")[0] for r in R)
    print("candidates:", len(R)); [print(f"  {v:4d}  {k}") for k, v in st.most_common()]
    ok = [r for r in R if r.get("status") == "ok"]
    ident = [r["repo"] for r in ok if r["d_ct"] == 0]
    base_copy = [r["repo"] for r in ok if r["d_c0"] == 0]
    near = [r for r in ok if r["d_ct"] > 0 and r["d_c0"] > 0 and r["d_c0"] < 0.3]   # fine-tunes in base geometry/lineage
    far = [r for r in ok if r["d_c0"] >= 0.3]
    print("identical to target (d_ct==0):", ident)
    print("identical to base on probes (d_c0==0):", len(base_copy))
    print("other-base checkpoints (d_c0>=0.3, e.g. large-v1/v3/turbo):", len(far))
    cs = np.array([r["cos_d"] for r in near]); dt = np.array([r["d_ct"] for r in near])
    tgt0 = [r["d_ct"] for r in ok if r["d_c0"] == 0]
    print(f"fine-tunes of base screened with weights: {len(near)}")
    if len(near):
        print("  cos_d quantiles [min,5%,50%,95%,max]:", np.quantile(cs, [0, .05, .5, .95, 1]).round(4).tolist())
        print("  d_ct  quantiles [min,5%,50%,95%,max]:", np.quantile(dt, [0, .05, .5, .95, 1]).round(5).tolist())
        print("  d(target, base) on probes:", tgt0[0] if tgt0 else None)
        print("  closer to target than base is:", [(r["repo"], r["d_ct"]) for r in near if tgt0 and r["d_ct"] < tgt0[0]])
        for key in ("cos_enc2d", "cos_dec2d"):
            v = [(r[key], r["repo"]) for r in near if r.get(key) is not None]
            a_ = np.array([x[0] for x in v])
            print(f"  {key} (single 1280x1280 matrix) n={len(v)} quantiles [min,5%,50%,95%,max]:",
                  np.quantile(a_, [0, .05, .5, .95, 1]).round(4).tolist(), "top5:", [(n, round(c, 4)) for c, n in sorted(v, reverse=True)[:5]])
        top = sorted(near, key=lambda r: -r["cos_d"])[:10]
        for r in top:
            print(f"  top cos_d: {r['repo']:80s} d_c0={r['d_c0']:.4f} d_ct={r['d_ct']:.4f} cos_d={r['cos_d']:.4f}")

if __name__ == "__main__":
    main()
