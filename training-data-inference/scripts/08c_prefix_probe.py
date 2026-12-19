#!/usr/bin/env python
"""What does the model predict at the three prompt positions (language, task, timestamp mode)?

A fine-tune whose labels always start <|zh|><|transcribe|><|notimestamps|> and whose loss covers
those positions (the Hugging Face recipe) drives P(<|notimestamps|>) towards 1. A mixture of
samples with and without timestamps would settle near the mixture proportion, independent of the
audio. Reports mean and sd over clips of the probability mass on <|notimestamps|>, on all
timestamp tokens and on <|0.00|>, plus the task position. Writes results/prefix_probe.json.
"""
from __future__ import annotations

import argparse
import json

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ministry", "large-v2", "thomas0104/whisper-large-v2-nan-tw-only-char"])
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    sets = {lang: [r for r in C.read_jsonl(C.RESULTS / f"samples_{lang}.jsonl") if r["group"] == "test"][: a.n] for lang in ("zhtw", "hokkien", "hakka", "en")}
    out_p = C.RESULTS / "prefix_probe.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    C.cap_gpu()
    for mk in a.models:
        repo = C.MODELS.get(mk, mk)
        name = mk.split("/")[-1]
        proc = WhisperProcessor.from_pretrained(repo)
        tok = proc.tokenizer
        sot, zh, tr, tl, nots = (tok.convert_tokens_to_ids(t) for t in ("<|startoftranscript|>", "<|zh|>", "<|transcribe|>", "<|translate|>", "<|notimestamps|>"))
        t0 = nots + 1
        model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
        out[name] = {}
        with torch.inference_mode():
            for lang, rows in sets.items():
                acc = {k: [] for k in ("p_zh", "p_transcribe", "p_translate", "p_notimestamps", "p_any_timestamp", "p_ts_0.00")}
                for r in rows:
                    p = next(iter((C.WORK / "audio" / lang).glob(r["id"] + ".*")))
                    wav, _ = librosa.load(p, sr=16000, mono=True)
                    feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
                    pr = torch.softmax(model(input_features=feats, decoder_input_ids=torch.tensor([[sot, zh, tr]]).cuda()).logits[0].float(), -1)
                    acc["p_zh"].append(float(pr[0, zh]))
                    acc["p_transcribe"].append(float(pr[1, tr]))
                    acc["p_translate"].append(float(pr[1, tl]))
                    acc["p_notimestamps"].append(float(pr[2, nots]))
                    acc["p_any_timestamp"].append(float(pr[2, t0:].sum()))
                    acc["p_ts_0.00"].append(float(pr[2, t0]))
                out[name][lang] = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for k, v in acc.items()} | {"n": len(rows)}
                print(name, lang, json.dumps(out[name][lang]), flush=True)
        out_p.write_text(json.dumps(out, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
