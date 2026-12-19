#!/usr/bin/env python
"""Second extent estimator: the largest per-coordinate displacement.

Under Adam, one optimiser step moves a coordinate by at most about one learning rate, so after
training no coordinate can have moved much further than S = sum_t lr_t, and coordinates whose
gradient kept one sign approach that bound. The upper percentiles of |w_finetuned - w_base|
in a large matrix therefore estimate S without assuming anything about the data.
Measured on decoder.layers.16.fc1.weight and encoder.layers.16.fc1.weight (6.5 M coordinates
each) for the same documented public fine-tunes as 07_calibrate_extent.py.
Writes results/extent_calibration_abs.json.
"""
import importlib
import json
import math

import numpy as np

import common as C

m = importlib.import_module("07_calibrate_extent")
from huggingface_hub import hf_hub_download

TENSORS = ["encoder.layers.16.fc1.weight", "decoder.layers.16.fc1.weight"]


def measure(src, base):
    out = {}
    for name in TENSORS:
        a, dtype = m.full(src, name)
        b, _ = m.full(base, name)
        if dtype in ("F16", "BF16"):
            b = b.astype(np.float16).astype(np.float32)
        d = np.abs(a - b).ravel()
        k = name.split(".")[0]
        out[k] = {"p50": float(np.percentile(d, 50)), "p99": float(np.percentile(d, 99)),
                  "p999": float(np.percentile(d, 99.9)), "max": float(d.max()), "rms": float(np.sqrt((d ** 2).mean()))}
    return out


def main():
    base = m.Local(hf_hub_download("openai/whisper-large-v2", "model.safetensors"))
    cal = json.loads((C.RESULTS / "extent_calibration.json").read_text())
    out_p = C.RESULTS / "extent_calibration_abs.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {"models": {}}
    for mid, info in cal["models"].items():
        if "error" in info or mid in res["models"]:
            continue
        try:
            r = measure(m.Remote(mid), base)
        except Exception as e:
            print(mid, repr(e))
            continue
        r["sum_lr"] = info["sum_lr"]
        r["peak_lr"] = info["lr"]
        r["steps"] = info["steps"]
        res["models"][mid] = r
        print(mid, "S=%.4f" % r["sum_lr"], {k: round(v["p999"] / r["sum_lr"], 3) for k, v in r.items() if isinstance(v, dict)}, flush=True)
        out_p.write_text(json.dumps(res, indent=1))
    tgt = measure(m.Local(hf_hub_download(cal["target"]["id"], "model.safetensors")), base)
    res["target"] = tgt
    fit = {}
    for k in ("encoder", "decoder"):
        for q in ("p99", "p999", "max", "rms"):
            ratios = np.log10([r[k][q] / r["sum_lr"] for r in res["models"].values()])
            # leave-one-out style spread of the ratio statistic/S across documented models
            est = tgt[k][q] / 10 ** np.median(ratios)
            fit[f"{k}.{q}"] = {"median_ratio": float(10 ** np.median(ratios)), "sd_log10_ratio": float(ratios.std(ddof=1)),
                               "min_ratio": float(10 ** ratios.min()), "max_ratio": float(10 ** ratios.max()),
                               "target_value": tgt[k][q], "target_sum_lr_estimate": float(est),
                               "target_sum_lr_range_from_min_max_ratio": [float(tgt[k][q] / 10 ** ratios.max()), float(tgt[k][q] / 10 ** ratios.min())]}
    res["fit"] = fit
    out_p.write_text(json.dumps(res, indent=1))
    for k, v in fit.items():
        print(k, {a: (round(b, 5) if isinstance(b, float) else [round(x, 5) for x in b]) for a, b in v.items()})


if __name__ == "__main__":
    main()
