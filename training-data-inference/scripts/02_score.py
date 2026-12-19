#!/usr/bin/env python
"""Teacher-forced scoring: per-utterance negative log-likelihood of the reference transcript.

Decoder input: <|startoftranscript|><|LANG|><|transcribe|><|notimestamps|> + tokens(sentence),
target = tokens(sentence) + <|endoftext|>, exactly what the upstream train_asr.py feeds the model
(tokenizer.set_prefix_tokens(language=..., task="transcribe", predict_timestamps=False), raw sentence text).
The loss is averaged over text tokens and the final EOT; the prompt tokens are not scored.

Also records, from the same forward pass, the language-token distribution after <|startoftranscript|>
and P(<|notimestamps|>) after the task token. Resumable: ids already present in the output are skipped.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import common as C


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, audio_dir, fe):
        self.rows, self.audio_dir, self.fe = rows, Path(audio_dir), fe

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = next(iter(self.audio_dir.glob(r["id"] + ".*")), None) if "audio" not in r else Path(r["audio"])
        if p is None:
            return None
        try:
            wav, _ = librosa.load(p, sr=16000, mono=True)
        except Exception as e:  # unreadable clip: reported, not silently dropped
            return {"row": r, "error": repr(e)}
        feat = self.fe(wav, sampling_rate=16000, return_tensors="np").input_features[0]
        return {"row": r, "feat": feat, "dur": len(wav) / 16000, "rms": float(np.sqrt(np.mean(wav ** 2) + 1e-12))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in common.MODELS, a HF repo id, or a local path")
    ap.add_argument("--name", help="label written to the output (default: --model)")
    ap.add_argument("--samples", required=True, help="jsonl with id, sentence (optional: audio)")
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--prompt-lang", default="zh")
    ap.add_argument("--text-field", default="sentence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    C.cap_gpu()
    repo = C.MODELS.get(a.model, a.model)
    name = a.name or a.model
    proc = WhisperProcessor.from_pretrained(repo)
    tok = proc.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
    tok.set_prefix_tokens(language=a.prompt_lang, task="transcribe", predict_timestamps=False)
    prefix = tok.prefix_tokens  # [sot, lang, transcribe, notimestamps]
    eot = tok.eos_token_id
    lang_ids = sorted(model.generation_config.lang_to_id.values())
    id2lang = {v: k for k, v in model.generation_config.lang_to_id.items()}
    zh_id, en_id = (model.generation_config.lang_to_id[x] for x in ("<|zh|>", "<|en|>"))
    notime = tok.convert_tokens_to_ids("<|notimestamps|>")

    rows = C.read_jsonl(Path(a.samples))
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in gzip.open(out, "rt", encoding="utf-8") if x.strip()}
    rows = [r for r in rows if r["id"] not in done]
    print(f"{name}: {len(rows)} to score, {len(done)} done", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    dl = torch.utils.data.DataLoader(DS(rows, a.audio_dir, proc.feature_extractor), batch_size=a.batch,
                                     num_workers=a.workers, collate_fn=lambda b: b)
    n = 0
    with gzip.open(out, "at", encoding="utf-8") as f, torch.inference_mode():
        for batch in dl:
            bad = [b for b in batch if b is None or "error" in b]
            for b in bad:
                if b is not None:
                    f.write(json.dumps({"id": b["row"]["id"], "model": name, "error": b["error"]}) + "\n")
            batch = [b for b in batch if b is not None and "error" not in b]
            if not batch:
                continue
            texts = [tok(b["row"][a.text_field], add_special_tokens=False).input_ids for b in batch]
            L = max(len(t) for t in texts) + len(prefix)
            dec = torch.full((len(batch), L), eot, dtype=torch.long)
            tgt = torch.full((len(batch), L), -100, dtype=torch.long)
            for i, t in enumerate(texts):
                seq = prefix + t
                dec[i, : len(seq)] = torch.tensor(seq)
                tgt[i, len(prefix) - 1: len(seq)] = torch.tensor(t + [eot])
            feats = torch.from_numpy(np.stack([b["feat"] for b in batch])).cuda().half()
            logits = model(input_features=feats, decoder_input_ids=dec.cuda()).logits.float()
            lp = torch.log_softmax(logits, -1)
            tg = tgt.cuda()
            mask = tg != -100
            tok_lp = lp.gather(-1, tg.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
            lang_lp = torch.log_softmax(logits[:, 0, lang_ids], -1)
            for i, b in enumerate(batch):
                nt = int(mask[i].sum())
                per = (-tok_lp[i][mask[i]]).tolist()
                top = int(lang_lp[i].argmax())
                rec = {
                    "id": b["row"]["id"], "model": name, "prompt_lang": a.prompt_lang,
                    "nll_sum": sum(per), "n_tok": nt, "nll_mean": sum(per) / nt,
                    "nll_eot": per[-1], "nll_text_mean": (sum(per[:-1]) / (nt - 1)) if nt > 1 else None,
                    "dur": round(b["dur"], 3), "rms": b["rms"],
                    "lang_top": id2lang[lang_ids[top]], "lang_top_p": float(lang_lp[i, top].exp()),
                    "lang_zh_p": float(lang_lp[i, lang_ids.index(zh_id)].exp()),
                    "lang_en_p": float(lang_lp[i, lang_ids.index(en_id)].exp()),
                    "notimestamps_p": float(lp[i, 2, notime].exp()),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += len(batch)
            if n % 400 < a.batch:
                print(name, n, flush=True)
                f.flush()
    print("done", name, flush=True)


if __name__ == "__main__":
    main()
