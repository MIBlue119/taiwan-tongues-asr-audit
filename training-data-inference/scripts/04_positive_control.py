#!/usr/bin/env python
"""Positive / negative control with known membership.

Fine-tunes a small Whisper (default openai/whisper-small; the 8 GB GPU budget rules out large-v2)
on a known subset of the zh-TW demo train split, with the upstream recipe's learning rate (1e-5),
linear warm-up and decay, and the same label format as train_asr.py.

Training set  = half A of the speaker-matched member candidates (both designs) + N random other train clips.
Held out      = half B of the member candidates (same distribution, NOT trained on), all test clips,
                all Common Voice "other" clips.
After training:
  A-train vs A-test  -> positive control (membership known to be true)
  B-train vs B-test  -> negative control (membership known to be false, same model, same matching)
Checkpoints are written after the epochs listed in --save-epochs so AUC can be read against the
number of times each clip was seen.

Step `prepare` writes the list of clips to extract; step `train` runs the fine-tune.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import common as C


def prepare(a):
    rows = C.read_jsonl(C.RESULTS / f"samples_{a.lang}.jsonl")
    rng = random.Random(a.seed)
    pairs = sorted({r["pair"] for r in rows if r["group"] == "train"})
    rng.shuffle(pairs)
    half_a = set(pairs[: len(pairs) // 2])
    used = {r["id"] for r in rows}
    snap = C.snapshot(a.lang, C.NEW_REV[a.lang], ["*.tsv"])
    train = [r for r in C.read_tsv(snap / "train.tsv", quoted=True) if C.clip_id(r["path"]) not in used]
    rng.shuffle(train)
    out = []
    for r in rows:
        if r["group"] == "train":
            out.append({"id": r["id"], "sentence": r["sentence"], "pair": r["pair"],
                        "role": "member_A" if r["pair"] in half_a else "heldout_B"})
        elif r["group"] == "test":
            out.append({"id": r["id"], "sentence": r["sentence"], "pair": r["pair"],
                        "role": "test_A" if r["pair"] in half_a else "test_B"})
    # outside design (10_outside_split.py): train clips paired with Common Voice "other" clips
    op = C.RESULTS / f"samples_{a.lang}_other.jsonl"
    if op.exists():
        orows = C.read_jsonl(op)
        opairs = sorted({r["pair"] for r in orows})
        rng.shuffle(opairs)
        o_a = set(opairs[: len(opairs) // 2])
        for r in orows:
            half = "A" if r["pair"] in o_a else "B"
            role = {"train": "omember_A" if half == "A" else "oheldout_B", "test": f"other_{half}"}[r["group"]]
            out.append({"id": r["id"], "sentence": r["sentence"], "pair": r["pair"], "role": role})
        used |= {r["id"] for r in orows}
        train = [r for r in train if C.clip_id(r["path"]) not in used]
    out += [{"id": C.clip_id(r["path"]), "sentence": r["sentence"], "pair": -1, "role": "filler"}
            for r in train[: a.n_filler]]
    C.write_jsonl(C.RESULTS / f"positive_control_{a.lang}_design.jsonl", out)
    print({k: sum(o["role"] == k for o in out) for k in sorted({o["role"] for o in out})})
    # extract filler audio
    import importlib
    b = importlib.import_module("01_build_samples")
    snap = C.snapshot(a.lang, C.NEW_REV[a.lang], ["*.tsv", "train/*.tar", "test/*.tar"])
    missing = b.extract(a.lang, snap, out, C.WORK / "audio" / a.lang)
    print("missing", len(missing))


def train(a):
    import librosa
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    design = C.read_jsonl(C.RESULTS / f"positive_control_{a.lang}_design.jsonl")
    audio_dir = C.WORK / "audio" / a.lang
    have = {p.stem: p for p in audio_dir.iterdir()}
    tr = [d for d in design if d["role"] in ("member_A", "omember_A", "filler") and d["id"] in have]
    proc = WhisperProcessor.from_pretrained(a.base)
    tok = proc.tokenizer
    tok.set_prefix_tokens(language="zh", task="transcribe", predict_timestamps=False)
    prefix, eot = tok.prefix_tokens, tok.eos_token_id

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(tr)

        def __getitem__(self, i):
            d = tr[i]
            wav, _ = librosa.load(have[d["id"]], sr=16000, mono=True)
            feat = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="np").input_features[0]
            return feat, prefix + tok(d["sentence"], add_special_tokens=False).input_ids + [eot]

    def collate(b):
        L = max(len(x[1]) for x in b)
        if a.pad_unmasked:  # labels padded to the full 448 positions with <|endoftext|>, padding NOT masked
            L = 449
        dec = torch.full((len(b), L - 1), eot, dtype=torch.long)
        tgt = torch.full((len(b), L - 1), eot if a.pad_unmasked else -100, dtype=torch.long)
        for i, (_, ids) in enumerate(b):
            dec[i, : len(ids) - 1] = torch.tensor(ids[:-1])
            # like the HF collator: loss on everything after <|startoftranscript|>
            tgt[i, : len(ids) - 1] = torch.tensor(ids[1:])
        return torch.from_numpy(np.stack([x[0] for x in b])), dec, tgt

    torch.manual_seed(a.seed)
    C.cap_gpu()
    model = WhisperForConditionalGeneration.from_pretrained(a.base).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    dl = torch.utils.data.DataLoader(DS(), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=True)
    epochs = max(a.save_epochs)
    total = epochs * len(dl)
    warm = min(a.warmup, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler()
    out_root = C.WORK / "positive_control" / a.tag
    log = {"base": a.base, "n_train": len(tr), "batch": a.batch, "lr": a.lr, "warmup": warm,
           "steps_per_epoch": len(dl), "epochs": epochs, "loss": []}
    step, t0 = 0, time.time()
    for ep in range(1, epochs + 1):
        for feats, dec, tgt in dl:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_features=feats.cuda(), decoder_input_ids=dec.cuda()).logits
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), tgt.cuda().flatten(), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0:
                log["loss"].append([step, float(loss)])
                print(f"ep {ep} step {step}/{total} loss {float(loss):.4f} {time.time()-t0:.0f}s", flush=True)
        if ep in a.save_epochs:
            d = out_root / f"epoch{ep}"
            model.save_pretrained(d)
            proc.save_pretrained(d)
            # relative weight change vs the base, same definition as the forensics report
            base = WhisperForConditionalGeneration.from_pretrained(a.base).state_dict()
            num = den = 0.0
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    b0 = base[k].float()
                    num += float(((v.float().cpu() - b0) ** 2).sum())
                    den += float((b0 ** 2).sum())
            log.setdefault("rel_delta", {})[str(ep)] = math.sqrt(num / den)
            sd = model.state_dict()
            pos = (sd["model.decoder.embed_positions.weight"].float().cpu() - base["model.decoder.embed_positions.weight"].float()).norm(dim=1)
            log.setdefault("position_rows_changed", {})[str(ep)] = int((pos > 0).sum())
            tokd = sd["model.decoder.embed_tokens.weight"].float().cpu() - base["model.decoder.embed_tokens.weight"].float()
            blocks = torch.cat([tokd[20000:24000], tokd[40000:44000]])
            log.setdefault("token_drift_median", {})[str(ep)] = float(blocks.pow(2).mean(1).sqrt().median())
            fc = "model.decoder.layers.6.fc1.weight"
            log.setdefault("body_rel_delta_dec_fc1", {})[str(ep)] = float((sd[fc].float().cpu() - base[fc].float()).norm() / base[fc].float().norm())
            del base
            (out_root / "train_log.json").write_text(json.dumps(log))
            print("saved", d, "rel_delta", log["rel_delta"][str(ep)], flush=True)
    (C.RESULTS / f"positive_control_{a.tag}_train_log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train"])
    ap.add_argument("--lang", default="zhtw")
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--tag", default="small_zhtw")
    ap.add_argument("--n-filler", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--save-epochs", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--pad-unmasked", action="store_true",
                    help="mechanism check: pad labels to 448 with <|endoftext|> and compute the loss on the padding")
    a = ap.parse_args()
    {"prepare": prepare, "train": train}[a.step](a)
