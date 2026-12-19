#!/usr/bin/env python3
"""Cheap remote screening of many HF candidates via HTTP Range requests (no full download).

For each candidate repo it fetches a fixed set of PROBE tensors (~12 MB as fp32) straight out of
model.safetensors (header + byte ranges) or pytorch_model.bin (remote zip + data.pkl parsed with a
stub unpickler that never imports or executes anything), and compares them with the same tensors of
the TARGET (default: adi pretrained) and BASE (default: openai/whisper-large-v2), which must be in
the local HF cache.

Output: results/screen_fingerprint.json with, per candidate and pooled over probes,
  d_c0 = ||cand-base||/||base||, d_ct = ||cand-target||/||target||, cos_d = cos(cand-base, target-base)
plus file hashes, config provenance fields and tokenizer added-token info.

Usage: python 02_remote_fingerprint.py --candidates candidates.txt [--target REPO] [--base REPO]
"""
import argparse
import io
import json
import os
import pickle
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lineage_lib import open_model, norm_name, ST_DTYPES, bf16_to_f32  # noqa: E402

UA = {"User-Agent": "lineage-audit-script"}
L = [0, 15, 31]
PROBES = (["encoder.conv1.bias", "encoder.conv1.weight", "encoder.layer_norm.weight", "decoder.layer_norm.weight",
           "decoder.embed_positions.weight", "decoder.layers.31.encoder_attn.q_proj.weight",
           "encoder.layers.31.self_attn.q_proj.weight"]
          + [f"encoder.layers.{i}.{s}" for i in L for s in ("self_attn.q_proj.bias", "fc2.bias", "final_layer_norm.weight")]
          + [f"decoder.layers.{i}.{s}" for i in L for s in ("self_attn.q_proj.bias", "encoder_attn.q_proj.bias", "fc2.bias",
                                                            "final_layer_norm.weight")])


def http(url, rng=None, retries=4):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    err = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            err = e
        except Exception as e:  # transient
            err = e
        time.sleep(2 * (i + 1))
    raise err


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range with a small read-ahead cache."""

    def __init__(self, url, size, readahead=1 << 18):
        self.url, self.size, self.pos, self.ra = url, size, 0, readahead
        self.cache = (0, b"")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        c0, cb = self.cache
        if not (c0 <= self.pos and self.pos + n <= c0 + len(cb)):
            end = min(self.size, self.pos + max(n, self.ra)) - 1
            self.cache = (self.pos, http(self.url, (self.pos, end)))
            c0, cb = self.cache
        out = cb[self.pos - c0:self.pos - c0 + n]
        self.pos += n
        return out


class _Stub:
    def __init__(self, *a, **k): self.args = a
    def __call__(self, *a, **k): return _Stub(*a)
    def __setstate__(self, s): pass


class _StubUnpickler(pickle.Unpickler):
    """Parses a torch data.pkl into {name: (storage_key, dtype_name, offset, shape)} without importing anything."""

    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, *a: ("T", storage, offset, tuple(size))
        if name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if name.endswith("Storage"):
            return name
        if name == "_rebuild_parameter":
            return lambda data, *a: data
        return _Stub

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        return (pid[1], pid[2])


TORCH_DT = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64}
# NOTE: BFloat16Storage in a pytorch .bin is not decoded; such a repo is reported as shape-mismatch with n_probes=0
# and must be checked by hand (status review step).


def fetch_probes_safetensors(urls):
    """`urls`: one URL, or several for a sharded checkpoint (headers are merged)."""
    hdr, meta, out = {}, None, {}
    for url in ([urls] if isinstance(urls, str) else urls):
        n = struct.unpack("<Q", http(url, (0, 7)))[0]
        h1 = json.loads(http(url, (8, 8 + n - 1)))
        meta = h1.pop("__metadata__", None) or meta
        for k, v in h1.items():
            v["_url"], v["_base"] = url, 8 + n
        hdr.update(h1)
    names = {norm_name(k): k for k in hdr}
    for p in PROBES:
        if p not in names:
            continue
        h = hdr[names[p]]
        s, e = h["data_offsets"]
        raw = http(h["_url"], (h["_base"] + s, h["_base"] + e - 1))
        if h["dtype"] == "BF16":
            out[p] = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(h["shape"])
            continue
        dt = ST_DTYPES.get(h["dtype"])
        if dt is None:
            continue
        out[p] = np.frombuffer(raw, dtype=dt).reshape(h["shape"])
    info = dict(format="safetensors", n_tensors=len(hdr), st_metadata=meta,
                dtypes=sorted({v["dtype"] for v in hdr.values()}),
                has_proj_out="proj_out.weight" in names,
                vocab_rows=hdr[names["decoder.embed_tokens.weight"]]["shape"][0] if "decoder.embed_tokens.weight" in names else None,
                mel_bins=hdr[names["encoder.conv1.weight"]]["shape"][1] if "encoder.conv1.weight" in names else None,
                key_sample=list(hdr)[:2])
    return out, info


def fetch_probes_torchbin(url, size):
    zf = zipfile.ZipFile(HttpFile(url, size))
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    root = pkl[:-len("data.pkl")]
    sd = _StubUnpickler(io.BytesIO(zf.read(pkl))).load()
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    idx = {norm_name(k): v for k, v in sd.items() if isinstance(v, tuple) and v and v[0] == "T"}
    out = {}
    for p in PROBES:
        if p not in idx:
            continue
        _, (stype, key), off, shape = idx[p]
        dt = TORCH_DT.get(stype)
        if dt is None:
            continue
        cnt = int(np.prod(shape))
        zi = zf.getinfo(f"{root}data/{key}")
        assert zi.compress_type == 0
        f = zf.fp; f.seek(zi.header_offset); lh = f.read(30)
        nl, el = struct.unpack("<HH", lh[26:30])
        start = zi.header_offset + 30 + nl + el + off * np.dtype(dt).itemsize
        raw = http(url, (start, start + cnt * np.dtype(dt).itemsize - 1))
        out[p] = np.frombuffer(raw, dtype=dt).reshape(shape)
    emb = idx.get("decoder.embed_tokens.weight")
    c1 = idx.get("encoder.conv1.weight")
    info = dict(format="torch-zip", n_tensors=len(idx), dtypes=sorted({v[1][0] for v in idx.values()}),
                has_proj_out="proj_out.weight" in idx, vocab_rows=emb[3][0] if emb else None,
                mel_bins=c1[3][1] if c1 else None, key_sample=list(sd)[:2])
    return out, info


def small_json(repo, fn):
    try:
        return json.loads(http(f"https://huggingface.co/{repo}/resolve/main/{fn}"))
    except Exception:
        return None


def screen(repo, T, Z, fp16_target):
    r = dict(repo=repo)
    try:
        api = json.loads(http(f"https://huggingface.co/api/models/{repo}?blobs=true"))
    except Exception as e:
        r["status"] = f"api-error: {e}"; return r
    r.update(createdAt=api.get("createdAt"), lastModified=api.get("lastModified"), gated=api.get("gated"),
             private=api.get("private"), sha=api.get("sha"), base_model=(api.get("cardData") or {}).get("base_model"))
    sib = {s["rfilename"]: s for s in api.get("siblings", [])}
    r["weight_files"] = {k: dict(size=v.get("size"), sha256=(v.get("lfs") or {}).get("sha256")) for k, v in sib.items()
                         if k.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".h5", ".gguf"))}
    cfg = small_json(repo, "config.json") or {}
    r["config"] = {k: cfg.get(k) for k in ("_name_or_path", "architectures", "transformers_version", "vocab_size",
                                           "num_mel_bins", "torch_dtype", "d_model", "encoder_layers", "decoder_layers",
                                           "apply_spec_augment", "mask_time_prob", "mask_feature_prob", "dropout")}
    at = small_json(repo, "added_tokens.json")
    if isinstance(at, dict):
        r["added_tokens_n"] = len(at)
        r["added_tokens_max_id"] = max(at.values()) if at else None
        r["added_tokens_nonstandard"] = {k: v for k, v in at.items() if v > 51865} or None
    ts = small_json(repo, "trainer_state.json")
    if ts:
        r["trainer_state"] = {k: ts.get(k) for k in ("global_step", "epoch", "best_model_checkpoint", "max_steps")}
    try:
        base = f"https://huggingface.co/{repo}/resolve/main/"
        shards = sorted(k for k in sib if k.startswith("model-") and k.endswith(".safetensors") and "/" not in k)
        if "model.safetensors" in sib:
            P, info = fetch_probes_safetensors(base + "model.safetensors")
        elif shards:
            P, info = fetch_probes_safetensors([base + k for k in shards])
        elif "pytorch_model.bin" in sib:
            P, info = fetch_probes_torchbin(base + "pytorch_model.bin", sib["pytorch_model.bin"]["size"])
        else:
            r["status"] = "no-hf-weights (CT2/GGML/adapter-only or other)"; return r
    except Exception as e:
        r["status"] = f"fetch-error: {type(e).__name__}: {e}"; return r
    r["weights_info"] = info
    acc = dict(c0=0.0, ct=0.0, zz=0.0, tt=0.0, dd=0.0, t0=0.0, dot=0.0)
    used, per = 0, {}
    for p, c in P.items():
        z, t = np.asarray(Z.get(p)), np.asarray(T.get(p))
        if c.shape != z.shape:
            continue
        q = (lambda a: a.astype(np.float16).astype(np.float64).ravel()) if fp16_target else (lambda a: a.astype(np.float64).ravel())
        c, z, t = q(c), q(z), q(t)
        dc, dt_ = c - z, t - z
        s = dict(c0=dc @ dc, ct=(c - t) @ (c - t), zz=z @ z, tt=t @ t, t0=dt_ @ dt_, dot=dc @ dt_)
        for k, v in s.items():
            acc[k] += float(v)
        used += 1
        per[p] = [float(np.sqrt(s["c0"] / s["zz"])), float(np.sqrt(s["ct"] / s["tt"])),
                  float(s["dot"] / np.sqrt(s["c0"] * s["t0"])) if s["c0"] * s["t0"] else None]
    r["n_probes"] = used
    if used < len(PROBES) // 2:
        r["status"] = f"shape-mismatch (not large-v1/v2 geometry); probes matched={used}"; return r
    sq = np.sqrt
    r.update(status="ok", d_c0=sq(acc["c0"] / acc["zz"]), d_ct=sq(acc["ct"] / acc["tt"]), d_t0=sq(acc["t0"] / acc["zz"]),
             cos_d=(acc["dot"] / sq(acc["c0"] * acc["t0"])) if acc["c0"] * acc["t0"] else None, per_probe=per)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="text file, one HF repo id per line (# comments ok)")
    ap.add_argument("--target", default="adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0")
    ap.add_argument("--base", default="openai/whisper-large-v2")
    ap.add_argument("--out", default="results/screen_fingerprint.json")
    a = ap.parse_args()
    T, Z = open_model(a.target), open_model(a.base)
    fp16 = np.asarray(T.get(PROBES[0])).dtype == np.float16
    done = {}
    if os.path.exists(a.out):
        done = {r["repo"]: r for r in json.load(open(a.out))["results"]}
    cands = [l.split("#")[0].strip() for l in open(a.candidates)]
    cands = [c for c in cands if c]
    for i, c in enumerate(cands):
        if c in done and not str(done[c].get("status", "")).startswith(("api-error", "fetch-error", "no-hf-weights", "shape-mismatch")):
            continue
        r = screen(c, T, Z, fp16)
        done[c] = r
        print(f"[{i+1}/{len(cands)}] {c}: {r.get('status')} d_c0={r.get('d_c0')} d_ct={r.get('d_ct')} cos_d={r.get('cos_d')}",
              flush=True)
        json.dump(dict(target=a.target, base=a.base, probes=PROBES, fp16_matched=bool(fp16),
                       results=[done[k] for k in done]), open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
