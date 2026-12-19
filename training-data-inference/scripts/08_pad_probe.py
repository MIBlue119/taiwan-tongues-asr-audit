#!/usr/bin/env python
"""Was the loss computed on padding?

Every row of the ministry checkpoint's decoder position embedding differs from large-v2, up to
row 447. In fine-tunes made with the Hugging Face recipe (padding masked with -100) the rows
past the longest label stay bit-identical (see 07_calibrate_extent.py). Two explanations:
  (1) labels were padded to 448 tokens with <|endoftext|> and the padding was not masked, so
      the model was trained at every position to predict <|endoftext|> after <|endoftext|>;
  (2) the training transcripts really were hundreds of tokens long.
Test for (1): feed prompt + transcript + <|endoftext|> repeated up to 448 positions and read
P(<|endoftext|>) at the padded positions. A model trained under (1) gives ~1 everywhere;
large-v2 was never trained past the first <|endoftext|>.
Test for (2): feed the same clip's transcript repeated to ~400 tokens (text that does not match
the audio) - not informative by itself, so only (1) is run. Writes results/pad_probe.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    rows = [r for r in C.read_jsonl(C.RESULTS / "samples_zhtw.jsonl") if r["group"] == "test"][: a.n]
    out_p = C.RESULTS / "pad_probe.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    C.cap_gpu()
    for mk in a.models:
        repo = C.MODELS.get(mk, mk)
        name = mk.split("/")[-1]
        proc = WhisperProcessor.from_pretrained(repo)
        tok = proc.tokenizer
        tok.set_prefix_tokens(language="zh", task="transcribe", predict_timestamps=False)
        eot = tok.eos_token_id
        model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
        prof, top = [], {}
        with torch.inference_mode():
            for r in rows:
                p = next(iter((C.WORK / "audio" / "zhtw").glob(r["id"] + ".*")))
                wav, _ = librosa.load(p, sr=16000, mono=True)
                feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
                seq = tok.prefix_tokens + tok(r["sentence"], add_special_tokens=False).input_ids
                first = len(seq)  # index of the first <|endoftext|> in the decoder input
                dec = torch.tensor([seq + [eot] * (448 - len(seq))]).cuda()
                lp = torch.log_softmax(model(input_features=feats, decoder_input_ids=dec).logits[0].float(), -1)
                p_eot = lp[:, eot].exp().cpu().numpy()
                v = np.full(448, np.nan)
                v[first:] = p_eot[first:]  # predictions made AFTER reading at least one <|endoftext|>
                prof.append(v)
                for i in lp[first:].argmax(-1).tolist():
                    t = tok.convert_ids_to_tokens(i)
                    top[t] = top.get(t, 0) + 1
        prof = np.array(prof)
        bins = [(20, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 448)]
        out[name] = {"n_clips": len(rows),
                     "mean_p_eot_after_eot_by_position": {f"{a0}-{b0 - 1}": float(np.nanmean(prof[:, a0:b0])) for a0, b0 in bins},
                     "min_over_positions_of_mean_p_eot": float(np.nanmin(np.nanmean(prof, 0)[50:])),
                     "argmax_token_counts_at_padded_positions": dict(sorted(top.items(), key=lambda kv: -kv[1])[:8])}
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
        out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
