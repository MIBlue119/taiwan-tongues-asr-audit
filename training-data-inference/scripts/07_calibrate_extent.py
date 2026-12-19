#!/usr/bin/env python
"""Order-of-magnitude calibration of training extent from embedding drift.

Observation (checked on the controls below): in an Adam fine-tune of Whisper, rows of
decoder.embed_tokens.weight that belong to tokens the fine-tuning text does not use still
move, because the tied output matrix receives a small, sign-consistent softmax gradient at
every step and Adam turns that into a step of about one learning rate. Their displacement
therefore grows with the sum of the learning rate over all optimiser steps (S = sum_t lr_t).

This script measures, for public whisper-large-v2 full fine-tunes whose model cards document
learning rate, warm-up and number of steps, the median per-coordinate RMS displacement of two
fixed blocks of token rows (default rows 20000-23999 and 40000-43999), fits
log(drift) = a + b log(S), and inverts the fit for the ministry checkpoint.

Only the needed byte ranges of each remote model.safetensors are fetched (about 95 MB each).
A second fit uses the relative change of two mid-depth MLP matrices instead of the token rows.
What the result is NOT: an estimate of hours of audio. S does not depend on batch size or
on how many distinct clips were used.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np

import common as C

BLOCKS = [(20000, 24000), (40000, 44000)]
DT = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (None, 2), "F64": (np.float64, 8)}


def _get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "safetensors-range-reader"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


class Remote:
    def __init__(self, repo):
        self.url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
        n = struct.unpack("<Q", _get(self.url, 0, 8))[0]
        self.header = json.loads(_get(self.url, 8, 8 + n))
        self.base = 8 + n

    def read(self, off, nbytes):
        return _get(self.url, self.base + off, self.base + off + nbytes)


class Local:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.base = 8 + n

    def read(self, off, nbytes):
        self.f.seek(self.base + off)
        return self.f.read(nbytes)


def rows(src, suffix, r0, r1):
    key = next(k for k in src.header if k.endswith(suffix))
    meta = src.header[key]
    dt, size = DT[meta["dtype"]]
    ncol = meta["shape"][1]
    raw = src.read(meta["data_offsets"][0] + r0 * ncol * size, (r1 - r0) * ncol * size)
    if meta["dtype"] == "BF16":  # bfloat16 = upper 16 bits of float32
        a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(raw, dtype=dt).astype(np.float32)
    return a.reshape(r1 - r0, ncol), meta["dtype"]


BODY = ["encoder.layers.16.fc1.weight", "decoder.layers.16.fc1.weight"]


def full(src, suffix):
    key = next(k for k in src.header if k.endswith(suffix))
    return rows(src, suffix, 0, src.header[key]["shape"][0])


def measure(src, base):
    out = {}
    num = den = 0.0
    for name in BODY:  # relative change of two mid-depth MLP matrices (5120 x 1280 each)
        a, dtype = full(src, name)
        b, _ = full(base, name)
        if dtype in ("F16", "BF16"):
            b = b.astype(np.float16).astype(np.float32)
        out["body_rel_delta::" + name] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        num += float(((a - b) ** 2).sum())
        den += float((b ** 2).sum())
    out["body_rel_delta"] = math.sqrt(num / den)
    drifts = []
    for r0, r1 in BLOCKS:
        a, dtype = rows(src, "decoder.embed_tokens.weight", r0, r1)
        b, _ = rows(base, "decoder.embed_tokens.weight", r0, r1)
        if dtype in ("F16", "BF16"):
            b = b.astype(np.float16).astype(np.float32)
        d = a - b
        rms = np.sqrt((d ** 2).mean(1))
        drifts.append(rms)
        out[f"drift_median_rows_{r0}_{r1}"] = float(np.median(rms))
    allr = np.concatenate(drifts)
    out["dtype"] = dtype
    out["drift_median"] = float(np.median(allr))
    out["drift_p10"], out["drift_p90"] = (float(x) for x in np.percentile(allr, [10, 90]))
    out["rows_bit_identical_frac"] = float((allr == 0).mean())
    a, _ = rows(src, "decoder.embed_positions.weight", 0, 448)
    b, _ = rows(base, "decoder.embed_positions.weight", 0, 448)
    if dtype in ("F16", "BF16"):
        b = b.astype(np.float16).astype(np.float32)
    dn = np.linalg.norm(a - b, axis=1)
    out["position_rows_changed"] = int((dn > 0).sum())
    out["position_last_changed_row"] = int(np.where(dn > 0)[0][-1]) if (dn > 0).any() else -1
    out["position_rel_delta_rows_4_19"] = float((dn / np.linalg.norm(b, axis=1))[4:20].mean())
    return out


def sum_lr(lr, steps, warmup, schedule="linear", planned=None):
    """Sum of the learning rate over optimiser steps for warm-up + linear decay to zero."""
    planned = planned or steps
    s = 0.0
    for t in range(steps):
        s += lr * (t + 1) / warmup if t < warmup else lr * max(0.0, (planned - t) / max(1, planned - warmup))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(C.RESULTS / "extent_calibration_models.json"))
    ap.add_argument("--base", default="openai/whisper-large-v2")
    ap.add_argument("--target", default="adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download

    base = Local(hf_hub_download(a.base, "model.safetensors"))
    cands = json.loads(Path(a.candidates).read_text())
    cache_p = C.RESULTS / "extent_calibration.json"
    res = json.loads(cache_p.read_text()) if cache_p.exists() else {"models": {}}
    for c in cands:
        if "body_rel_delta" in res["models"].get(c["id"], {}):
            continue
        try:
            m = measure(Remote(c["id"]), base)
        except Exception as e:
            m = {"error": repr(e)}
        m.update(c)
        if "error" not in m:
            m["sum_lr"] = sum_lr(c["lr"], c["steps"], c["warmup"], planned=c.get("planned_steps"))
        res["models"][c["id"]] = m
        print(c["id"], {k: v for k, v in m.items() if k in ("drift_median", "sum_lr", "position_rows_changed", "dtype", "error")}, flush=True)
        cache_p.write_text(json.dumps(res, indent=1))
    tgt = measure(Local(hf_hub_download(a.target, "model.safetensors")), base)
    res["target"] = {"id": a.target, **tgt}

    res["fit"] = {}
    for key in ("drift_median", "body_rel_delta"):
        ok = [m for m in res["models"].values() if "error" not in m and m.get(key, 0) > 0 and m.get("use", True)]
        x = np.log10([m["sum_lr"] for m in ok])
        y = np.log10([m[key] for m in ok])
        b, a0 = np.polyfit(x, y, 1)
        resid = y - (a0 + b * x)
        s = float(np.sqrt((resid ** 2).sum() / max(1, len(ok) - 2)))
        xt = (math.log10(tgt[key]) - a0) / b
        # inverse prediction: residual scatter in y mapped to x, 2 sd
        lo, hi = xt - 2 * s / abs(b), xt + 2 * s / abs(b)
        res["fit"][key] = {
            "n_models": len(ok), "slope": float(b), "intercept": float(a0), "resid_sd_log10": s,
            "r2": float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "calibration_sum_lr_range": [float(10 ** x.min()), float(10 ** x.max())],
            "calibration_value_range": [float(10 ** y.min()), float(10 ** y.max())],
            "target_value": tgt[key], "target_sum_lr_estimate": float(10 ** xt),
            "target_sum_lr_2sd_band": [float(10 ** lo), float(10 ** hi)],
            "target_inside_calibration_range": bool(x.min() <= xt <= x.max()),
            "steps_if_peak_lr_1e-5_linear_decay": float(2 * 10 ** xt / 1e-5),
            "steps_band_if_peak_lr_1e-5_linear_decay": [float(2 * 10 ** lo / 1e-5), float(2 * 10 ** hi / 1e-5)]}
    cache_p.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["fit"], indent=1))
    print("target", tgt)


if __name__ == "__main__":
    main()
