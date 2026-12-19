#!/usr/bin/env python
"""How does the model segment multi-sentence audio when asked for timestamps?

Clips are k Common Voice zh-TW test sentences joined with 0.4 s of silence (built by
05_behaviour.py). Whisper's own training data is segmented into phrases with a start and an end
timestamp each. A model fine-tuned on single utterances that were given one <|0.00|> ... <|end|>
pair would emit one segment for the whole clip. Writes results/timestamp_probe.json.
"""
from __future__ import annotations

import argparse
import json
import re

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ministry", "large-v2"])
    a = ap.parse_args()
    probes = [p for p in C.read_jsonl(C.RESULTS / "probes.jsonl") if p["set"] in ("concat_zhtw_k1", "concat_zhtw_k4", "concat_zhtw_k6")]
    out_p = C.RESULTS / "timestamp_probe.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    C.cap_gpu()
    for mk in a.models:
        repo = C.MODELS.get(mk, mk)
        proc = WhisperProcessor.from_pretrained(repo)
        model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
        model.generation_config.forced_decoder_ids = None
        res = {}
        with torch.inference_mode():
            for p in probes:
                wav, _ = librosa.load(C.WORK / p["audio"], sr=16000, mono=True)
                feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
                ids = model.generate(feats, language="zh", task="transcribe", return_timestamps=True, num_beams=1, do_sample=False, max_new_tokens=300)[0]
                txt = proc.tokenizer.decode(ids, skip_special_tokens=False, decode_with_timestamps=True)
                txt = re.sub(r"<\|(?!\d)[^|]*\|>", "", txt)
                stamps = [float(x) for x in re.findall(r"<\|(\d+\.\d+)\|>", txt)]
                d = res.setdefault(p["set"], {"n_stamps": [], "last_minus_dur": [], "first": [], "examples": []})
                d["n_stamps"].append(len(stamps))
                d["first"].append(stamps[0] if stamps else None)
                d["last_minus_dur"].append(stamps[-1] - len(wav) / 16000 if stamps else None)
                if len(d["examples"]) < 3:
                    d["examples"].append({"ref": p["ref"], "dur": round(len(wav) / 16000, 2), "hyp": txt})
        out[mk] = {}
        for s, d in res.items():
            ns = np.array(d["n_stamps"])
            lm = [x for x in d["last_minus_dur"] if x is not None]
            out[mk][s] = {"n_clips": len(ns), "mean_timestamp_tokens": float(ns.mean()), "share_exactly_one_segment": float((ns == 2).mean()),
                          "share_no_timestamps": float((ns == 0).mean()), "share_first_is_0.00": float(np.mean([x == 0.0 for x in d["first"]])),
                          "median_last_timestamp_minus_duration_s": float(np.median(lm)) if lm else None, "examples": d["examples"]}
            print(mk, s, json.dumps({k: v for k, v in out[mk][s].items() if k != "examples"}), d["examples"][0]["hyp"][:200], flush=True)
        out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
