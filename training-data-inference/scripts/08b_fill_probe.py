#!/usr/bin/env python
"""Follow-up to 08_pad_probe.py: which token, if any, was the model trained to emit at padded positions?

The change of decoder position rows 100-447 in the ministry checkpoint has one dominant shared
direction (see TRAINING_DATA.md), which is what a constant target at those positions would produce.
For each candidate fill token F the decoder input is prompt + transcript + <|endoftext|> + F F F ...
up to 448 positions. A model trained with unmasked padding token F predicts F after F with
probability near 1 at every position. Writes results/fill_probe.json.
"""
from __future__ import annotations

import argparse
import json

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import common as C

FILLS = {"<|endoftext|>": 50257, "last-bpe-50256": 50256, "id-0": 0, "space-220": 220, "<|startoftranscript|>": 50258,
         "<|zh|>": 50260, "<|notimestamps|>": 50363, "<|nocaptions|>": 50362}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ministry", "large-v2"])
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    rows = [r for r in C.read_jsonl(C.RESULTS / "samples_zhtw.jsonl") if r["group"] == "test"][: a.n]
    out = {}
    C.cap_gpu()
    for mk in a.models:
        repo = C.MODELS.get(mk, mk)
        proc = WhisperProcessor.from_pretrained(repo)
        tok = proc.tokenizer
        tok.set_prefix_tokens(language="zh", task="transcribe", predict_timestamps=False)
        eot = tok.eos_token_id
        model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
        res = {k: {"p_same": [], "top": {}} for k in FILLS}
        with torch.inference_mode():
            for r in rows:
                p = next(iter((C.WORK / "audio" / "zhtw").glob(r["id"] + ".*")))
                wav, _ = librosa.load(p, sr=16000, mono=True)
                feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
                seq = tok.prefix_tokens + tok(r["sentence"], add_special_tokens=False).input_ids + [eot]
                for k, f in FILLS.items():
                    dec = torch.tensor([seq + [f] * (448 - len(seq))]).cuda()
                    lp = torch.log_softmax(model(input_features=feats, decoder_input_ids=dec).logits[0].float(), -1)
                    res[k]["p_same"].append(lp[100:, f].exp().cpu().numpy())
                    for i in lp[100:].argmax(-1).tolist():
                        t = tok.convert_ids_to_tokens(i)
                        res[k]["top"][t] = res[k]["top"].get(t, 0) + 1
        out[mk] = {k: {"mean_p_fill_after_fill_pos100_447": float(np.mean(v["p_same"])),
                       "mean_p_fill_pos300_447": float(np.mean([x[200:] for x in v["p_same"]])),
                       "argmax_top4": dict(sorted(v["top"].items(), key=lambda kv: -kv[1])[:4])} for k, v in res.items()}
        print(mk, json.dumps(out[mk], ensure_ascii=False), flush=True)
        (C.RESULTS / "fill_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
