#!/usr/bin/env python
"""Reference runs through Hugging Face transformers (PyTorch, float32).

Purpose 1 - backend check ("hf-matched"): same language token and beam size as the
            faster-whisper runs, to show that converting to CTranslate2 float16
            does not change the results materially.
Purpose 2 - model-card usage ("hf-card"): the pipeline exactly as the Breeze-ASR-25
            model card shows it (no language given -> Whisper auto-detects, the
            pipeline's default generation settings - beam 5 in transformers 4.57 -
            and return_timestamps=True). Breeze-ASR-26's card has no
            code snippet, so the same pipeline is used for it.

  python run_hf_reference.py --model breeze-asr-25 --lang zhtw hokkien hakka --mode hf-card hf-matched
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[k for k, m in C.MODELS.items() if m["kind"] == "hf"])
    ap.add_argument("--lang", required=True, nargs="+", choices=C.LANGS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", required=True, nargs="+", choices=["hf-matched", "hf-card"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    jobs = []
    for mode in a.mode:
        for lang in a.lang:
            manifest = [json.loads(l) for l in open(C.manifest_path(lang, a.split), encoding="utf-8")]
            if a.limit:
                manifest = manifest[: a.limit]
            out = C.hyp_path(a.model, lang, a.split, mode)
            out.parent.mkdir(parents=True, exist_ok=True)
            done = set()
            if out.exists():
                for line in open(out, encoding="utf-8"):
                    try:
                        done.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
            todo = [r for r in manifest if r["id"] not in done]
            print(f"[{a.model} | {lang} | {a.split} | {mode}] {len(done)} done, {len(todo)} to do", flush=True)
            if todo:
                jobs.append((mode, lang, out, todo))
    if not jobs:
        return

    import torch
    from faster_whisper.audio import decode_audio  # same audio decoding as run_asr.py
    from huggingface_hub import snapshot_download
    from transformers import (AutomaticSpeechRecognitionPipeline, WhisperForConditionalGeneration,
                              WhisperProcessor)

    m = C.MODELS[a.model]
    snap = snapshot_download(m["repo"], revision=m["revision"], allow_patterns=m["allow"] + C.COMMON_ALLOW)
    processor = WhisperProcessor.from_pretrained(snap)
    model = WhisperForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.float32).to(a.device).eval()
    pipe = AutomaticSpeechRecognitionPipeline(
        model=model, tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor,
        chunk_length_s=0, device=a.device,
    )
    for mode, lang, out, todo in jobs:
        gen = {}
        if mode == "hf-matched":
            gen = {"language": C.whisper_language(lang, mode), "task": C.WHISPER_TASK, "num_beams": 5}
        with open(out, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo, 1):
                audio = decode_audio(str(C.DATA_DIR / lang / r["audio"]), sampling_rate=16000)
                res = pipe({"raw": audio, "sampling_rate": 16000}, return_timestamps=True,
                           generate_kwargs=dict(gen))
                rec = {"id": r["id"], "ref": r["ref"], "hyp": res["text"],
                       "duration": round(len(audio) / 16000, 3), "model": a.model, "lang": lang,
                       "split": a.split, "config": mode}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"  [{lang}|{mode}] {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
