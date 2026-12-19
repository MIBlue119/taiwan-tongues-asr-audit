#!/usr/bin/env python
"""Transcribe one (model, language, split) with faster-whisper and write a jsonl.

Every model runs through the same backend (CTranslate2 float16 via faster-whisper)
with the same decoding options. The runner is resumable: utterances whose id is
already present in the output jsonl are skipped.

  python run_asr.py --model whisper-large-v2 --lang zhtw [--split test] [--config common] [--limit 20]

--lang, --split and --config accept several values; the model is loaded once.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import common as C


def _preload_nvidia_libs():
    """Make pip-installed cuBLAS/cuDNN visible even if LD_LIBRARY_PATH is not set."""
    import ctypes
    import importlib.util

    for pkg, libs in (("nvidia.cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
                      ("nvidia.cudnn", ["libcudnn.so.9"])):
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        libdir = Path(list(spec.submodule_search_locations)[0]) / "lib"
        for lib in libs:
            p = libdir / lib
            if p.exists():
                try:
                    ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                except OSError as e:  # fall back to LD_LIBRARY_PATH
                    print(f"[warn] could not preload {p}: {e}", file=sys.stderr)


def load_todo(model, lang, split, config, limit, out_override=None):
    manifest = [json.loads(l) for l in open(C.manifest_path(lang, split), encoding="utf-8")]
    if limit:
        manifest = manifest[:limit]
    out = Path(out_override) if out_override else C.hyp_path(model, lang, split, config)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # truncated last line from an interrupted run
    todo = [r for r in manifest if r["id"] not in done]
    print(f"[{model} | {lang} | {split} | {config}] {len(done)} done, {len(todo)} to do", flush=True)
    return out, todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=C.MODEL_KEYS)
    ap.add_argument("--lang", required=True, nargs="+", choices=C.LANGS)
    ap.add_argument("--split", default=["test"], nargs="+")
    ap.add_argument("--config", default=["common"], nargs="+", choices=list(C.DECODE_CONFIGS))
    ap.add_argument("--skip", nargs="*", default=[], metavar="CONFIG:SPLIT",
                    help="config:split combinations to leave out, e.g. upstream:trainsample")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances (sanity runs)")
    ap.add_argument("--out", default=None, help="output path (only with a single lang/split/config)")
    ap.add_argument("--device", default=os.environ.get("EVAL_DEVICE", "cuda"))
    ap.add_argument("--compute-type", default=os.environ.get("EVAL_COMPUTE_TYPE", "float16"))
    a = ap.parse_args()

    jobs = []
    for config in a.config:
        for split in a.split:
            if f"{config}:{split}" in a.skip:
                continue
            for lang in a.lang:
                if not C.manifest_path(lang, split).exists():
                    print(f"[skip] no manifest for {lang}/{split}", file=sys.stderr)
                    continue
                out, todo = load_todo(a.model, lang, split, config, a.limit, a.out)
                if todo:
                    jobs.append((config, split, lang, out, todo))
    if not jobs:
        return

    if a.device == "cuda":
        _preload_nvidia_libs()
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    model = WhisperModel(str(C.model_dir(a.model)), device=a.device, compute_type=a.compute_type)
    for config, split, lang, out, todo in jobs:
        opts = dict(C.DECODE_CONFIGS[config])
        language = C.whisper_language(lang, config)
        t0 = time.time()
        with open(out, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo, 1):
                audio = decode_audio(str(C.DATA_DIR / lang / r["audio"]), sampling_rate=16000)
                segments, info = model.transcribe(
                    audio, language=language, task=C.WHISPER_TASK, **opts
                )
                segs = list(segments)
                rec = {
                    "id": r["id"],
                    "ref": r["ref"],
                    "hyp": "".join(s.text for s in segs),
                    "duration": round(len(audio) / 16000, 3),
                    "n_segments": len(segs),
                    "model": a.model,
                    "lang": lang,
                    "split": split,
                    "config": config,
                    "language_token": language,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"  [{lang}|{split}|{config}] {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
