#!/usr/bin/env python
"""Behavioural probes: what do the model's outputs look like, compared with vanilla large-v2?

build : writes results/probes.jsonl (demo test clips, concatenated multi-sentence clips,
        FLEURS ja/ko/fr/cmn dev clips, natural Hakka dictionary words). External audio must
        already be under $MIA_WORK/ext (see TRAINING_DATA.md for the fetch commands).
run   : greedy decoding for one model in several prompt modes, plus the language-token
        distribution and P(<|notimestamps|>) from a single decoder step.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import random
from pathlib import Path

import common as C


def build(a):
    import numpy as np
    import librosa
    import soundfile as sf

    rng = random.Random(a.seed)
    probes = []
    aud = C.WORK / "audio"
    for lang, n in (("zhtw", 150), ("hokkien", 150), ("hakka", 50), ("en", 120)):
        rows = [r for r in C.read_jsonl(C.RESULTS / f"samples_{lang}.jsonl") if r["group"] == "test"]
        rng.shuffle(rows)
        for r in rows[:n]:
            p = next(iter((aud / lang).glob(r["id"] + ".*")), None)
            if p:
                modes = ["zh"] + (["en"] if lang == "en" else [])
                probes.append({"id": r["id"], "set": f"demo_{lang}_test", "audio": rel(p), "ref": r["sentence"],
                               "modes": modes + (["zh_ts", "zh_translate"] if lang == "zhtw" and len(probes) < 40 else [])})
    # Hakka TTS train clips (member candidates) for the output-convention comparison
    rows = [r for r in C.read_jsonl(C.RESULTS / "samples_hakka.jsonl") if r["group"] == "train"]
    rng.shuffle(rows)
    for r in rows[:50]:
        p = next(iter((aud / "hakka").glob(r["id"] + ".*")), None)
        if p:
            probes.append({"id": r["id"], "set": "demo_hakka_train", "audio": rel(p), "ref": r["sentence"], "modes": ["zh"]})
    # multi-sentence clips: k demo zh-TW test clips of one speaker joined with 0.3 s of silence
    rows = [r for r in C.read_jsonl(C.RESULTS / "samples_zhtw.jsonl") if r["group"] in ("test", "train")]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    cat_dir = C.WORK / "concat"
    cat_dir.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 4, 6):
        made = 0
        spk = [s for s in sorted(by) if len(by[s]) >= k]
        rng.shuffle(spk)
        for s in spk:
            if made >= 30:
                break
            pick = rng.sample(by[s], k)
            wavs = []
            for r in pick:
                p = next(iter((aud / "zhtw").glob(r["id"] + ".*")), None)
                if p is None:
                    break
                w, _ = librosa.load(p, sr=16000, mono=True)
                w, _ = librosa.effects.trim(w, top_db=35)
                wavs += [w, np.zeros(4800, dtype=np.float32)]
            else:
                w = np.concatenate(wavs[:-1])
                if len(w) > 29 * 16000:
                    continue
                out = cat_dir / f"cat{k}_{made:03d}.wav"
                sf.write(out, w, 16000)
                probes.append({"id": out.stem, "set": f"concat_zhtw_k{k}", "audio": rel(out),
                               "ref": " | ".join(r["sentence"] for r in pick), "dur": len(w) / 16000, "modes": ["zh"]})
                made += 1
    ext = C.WORK / "ext"
    for code, lang in (("ja_jp", "ja"), ("ko_kr", "ko"), ("fr_fr", "fr"), ("cmn_hans_cn", "zh")):
        d = ext / "fleurs" / code
        if not d.exists():
            continue
        ref = {}
        with open(d / "dev.tsv", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                ref[row[1]] = row[2]
        wavs = sorted(d.rglob("*.wav"))[:-1]  # the last file of a range-truncated tar is incomplete
        for p in wavs[:20]:
            if p.name in ref:
                probes.append({"id": f"fleurs_{code}_{p.stem}", "set": f"fleurs_{code}", "audio": rel(p), "ref": ref[p.name],
                               "native": lang, "modes": ["native", "zh", "auto", "native_translate"]})
    hd = ext / "hakkadict" / "meta.json"
    if hd.exists():
        for r in json.loads(hd.read_text())[:60]:
            probes.append({"id": r["id"], "set": "hakkadict_natural", "audio": rel(r["audio"]), "ref": r["sentence"], "modes": ["zh"]})
    C.write_jsonl(C.RESULTS / "probes.jsonl", probes)
    print(collections.Counter(p["set"] for p in probes))


def rel(p) -> str:
    """Audio path relative to $MIA_WORK, so that probes.jsonl carries no machine-specific path."""
    return os.path.relpath(str(p), str(C.WORK))


def run(a):
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    C.cap_gpu()
    repo = C.MODELS.get(a.model, a.model)
    proc = WhisperProcessor.from_pretrained(repo)
    tok = proc.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
    gc = model.generation_config
    gc.forced_decoder_ids = None
    lang_ids = sorted(gc.lang_to_id.values())
    id2lang = {v: k.strip("<|>") for k, v in gc.lang_to_id.items()}
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    notime = tok.convert_tokens_to_ids("<|notimestamps|>")
    out = C.RESULTS / f"behaviour_{a.model}.jsonl.gz"
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in gzip.open(out, "rt", encoding="utf-8") if x.strip()}
    probes = [p for p in C.read_jsonl(C.RESULTS / "probes.jsonl") if p["id"] not in done]
    print(a.model, len(probes), "probes", flush=True)
    with gzip.open(out, "at", encoding="utf-8") as f, torch.inference_mode():
        for n, p in enumerate(probes):
            try:
                wav, _ = librosa.load(C.WORK / p["audio"], sr=16000, mono=True)
            except Exception as e:
                f.write(json.dumps({"id": p["id"], "set": p["set"], "error": repr(e)}) + "\n")
                continue
            feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
            enc = model.get_encoder()(feats)
            lg = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([[sot]]).cuda()).logits[0, 0].float()
            lp = torch.log_softmax(lg[lang_ids], -1)
            top = int(lp.argmax())
            rec = {"id": p["id"], "set": p["set"], "model": a.model, "ref": p["ref"], "dur": round(len(wav) / 16000, 2),
                   "lang_top": id2lang[lang_ids[top]], "lang_top_p": float(lp[top].exp()),
                   "lang_zh_p": float(lp[lang_ids.index(gc.lang_to_id["<|zh|>"])].exp()), "hyp": {}}
            for mode in p["modes"]:
                lang = {"zh": "zh", "en": "en", "auto": rec["lang_top"], "native": p.get("native"),
                        "zh_ts": "zh", "zh_translate": "zh", "native_translate": p.get("native")}[mode]
                task = "translate" if mode.endswith("translate") else "transcribe"
                ts = mode.endswith("_ts")
                prompt = [sot, gc.lang_to_id[f"<|{lang}|>"], gc.task_to_id[task]]
                if mode == "zh":
                    l2 = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([prompt]).cuda()).logits[0, -1].float()
                    rec["notimestamps_p"] = float(torch.softmax(l2, -1)[notime])
                ids = model.generate(encoder_outputs=enc, language=lang, task=task, return_timestamps=ts,
                                     num_beams=1, do_sample=False, max_new_tokens=220)[0]
                rec["hyp"][mode] = tok.decode(ids, skip_special_tokens=not ts, decode_with_timestamps=ts)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 100 == 0:
                print(a.model, n, rec["set"], rec["hyp"], flush=True)
                f.flush()
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "run"])
    ap.add_argument("--model", default="ministry")
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()
    {"build": build, "run": run}[a.step](a)
