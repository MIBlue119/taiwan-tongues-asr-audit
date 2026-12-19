#!/usr/bin/env python
"""Is "English text for a Mandarin clip" the model's behaviour or a harness artefact?

For one faster-whisper model and one language/split, take every utterance whose
headline hypothesis is a language switch (see textnorm.is_language_switch) plus
an equal number of fixed-seed control utterances, and

  1. print the exact decoder prompt faster-whisper builds (token ids + text);
  2. decode again by calling CTranslate2 directly with a hand-built prompt
     <|startoftranscript|><|zh|><|transcribe|>, bypassing faster-whisper's
     transcribe() loop entirely;
  3. ask the model for its own language-ID probabilities on each clip;
  4. decode with variants: no-timestamps prompt, greedy, the two upstream settings
     (evaluate_asr.py and api/file_asr.py), and automatic language detection;
  5. optionally decode the same clips with a transformers checkpoint (--hf-repo),
     e.g. the ministry's "pretrained" HF checkpoint;
  6. record clip properties (duration, leading silence, level, locale, speaker).

  python diagnose_langswitch.py --model taiwan-tongues-v1.0 --lang zhtw \
      --hf-repo adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 \
      --hf-revision 44a55e62fef44a5508ad146ca6120e850a98ecaf
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

import common as C
import textnorm as T
from run_asr import _preload_nvidia_libs


def leading_silence(audio: np.ndarray, sr: int = 16000) -> float:
    """Seconds before the first 20 ms frame whose RMS exceeds 10% of the clip's peak frame RMS."""
    hop = sr // 50
    n = len(audio) // hop
    if n == 0:
        return 0.0
    rms = np.sqrt((audio[: n * hop].reshape(n, hop) ** 2).mean(1))
    above = np.nonzero(rms > 0.1 * rms.max())[0]
    return float(above[0] * hop / sr) if len(above) else len(audio) / sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="taiwan-tongues-v1.0", choices=C.MODEL_KEYS)
    ap.add_argument("--lang", default="zhtw", choices=C.LANGS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default="common")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-revision", default=None)
    ap.add_argument("--also-model", nargs="*", default=["whisper-large-v2", "taiwan-tongues-pretrained-v1.0"],
                    help="other faster-whisper models to decode the same clips with (headline settings)")
    a = ap.parse_args()

    manifest = {}
    for line in open(C.manifest_path(a.lang, a.split), encoding="utf-8"):
        r = json.loads(line)
        manifest[r["id"]] = r
    hyp = {}
    for line in open(C.hyp_path(a.model, a.lang, a.split, a.config), encoding="utf-8"):
        r = json.loads(line)
        hyp[r["id"]] = r
    switch_ids = sorted(i for i, r in hyp.items() if T.is_language_switch(r["ref"], r["hyp"], a.lang))
    rest = sorted(set(hyp) - set(switch_ids))
    control_ids = sorted(random.Random(C.SEED).sample(rest, min(len(switch_ids), len(rest))))
    print(f"{len(switch_ids)} language-switch utterances, {len(control_ids)} controls", flush=True)

    _preload_nvidia_libs()
    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from faster_whisper.tokenizer import Tokenizer

    language = C.whisper_language(a.lang, a.config)
    model = WhisperModel(str(C.model_dir(a.model)), device="cuda", compute_type="float16")
    tok = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task=C.WHISPER_TASK, language=language)
    prompt_ids = model.get_prompt(tok, [], without_timestamps=False)
    report = {
        "model": a.model, "lang": a.lang, "split": a.split, "config": a.config,
        "language_argument": language,
        "faster_whisper_prompt_ids": list(prompt_ids),
        "faster_whisper_prompt_tokens": [model.hf_tokenizer.id_to_token(i) for i in prompt_ids],
        "n_switch": len(switch_ids), "n_control": len(control_ids), "clips": [],
    }
    print("decoder prompt:", report["faster_whisper_prompt_ids"], report["faster_whisper_prompt_tokens"], flush=True)

    variants = {
        "rerun_headline": dict(C.DECODE_CONFIGS["common"], language=language),
        "no_timestamps": dict(C.DECODE_CONFIGS["common"], language=language, without_timestamps=True),
        "greedy": dict(C.DECODE_CONFIGS["common"], language=language, beam_size=1),
        "upstream_evaluate_asr": dict(C.DECODE_CONFIGS["upstream"], language="zh"),
        "upstream_api_file_asr": dict(C.DECODE_CONFIGS["upstream"], language="zh",
                                      condition_on_previous_text=False),
        "auto_language": dict(C.DECODE_CONFIGS["common"], language=None),
    }
    manual_prompt = [model.hf_tokenizer.token_to_id(t)
                     for t in ("<|startoftranscript|>", f"<|{language}|>", "<|transcribe|>")]
    audios = {}
    for group, ids in (("switch", switch_ids), ("control", control_ids)):
        for uid in ids:
            m = manifest[uid]
            audio = decode_audio(str(C.DATA_DIR / a.lang / m["audio"]), sampling_rate=16000)
            audios[uid] = audio
            rec = {
                "id": uid, "group": group, "ref": m["ref"], "headline_hyp": hyp[uid]["hyp"],
                "duration": round(len(audio) / 16000, 3),
                "leading_silence": round(leading_silence(audio), 3),
                "rms_dbfs": round(float(20 * np.log10(np.sqrt((audio ** 2).mean()) + 1e-9)), 1),
                "locale": m.get("locale", ""), "speaker": m.get("client_id", "")[:8],
                "variants": {},
            }
            # direct CTranslate2 call with a hand-built prompt
            feats = model.feature_extractor(audio)[:, : model.feature_extractor.nb_max_frames]
            from faster_whisper.transcribe import pad_or_trim
            feats = pad_or_trim(feats)
            enc = model.encode(feats)
            res = model.model.generate(enc, [manual_prompt], beam_size=5, max_length=448)[0]
            rec["variants"]["direct_ct2_manual_prompt"] = model.hf_tokenizer.decode(
                [t for t in res.sequences_ids[0] if t < tok.eot])
            probs = dict(model.model.detect_language(enc)[0][:5])
            rec["language_id_top5"] = {k: round(v, 4) for k, v in probs.items()}
            for name, opts in variants.items():
                segs, info = model.transcribe(audio, task=C.WHISPER_TASK, **opts)
                rec["variants"][name] = "".join(s.text for s in segs)
                if name == "auto_language":
                    rec["auto_detected_language"] = info.language
            report["clips"].append(rec)
    del model

    # same CTranslate2 weights computed in float32 instead of float16 (precision check)
    m32 = WhisperModel(str(C.model_dir(a.model)), device="cuda", compute_type="float32")
    for rec in report["clips"]:
        segs, _ = m32.transcribe(audios[rec["id"]], task=C.WHISPER_TASK, language=language,
                                 **C.DECODE_CONFIGS["common"])
        rec["variants"]["ct2_float32"] = "".join(s.text for s in segs)
    del m32

    for other in a.also_model:
        if other == a.model or not (C.model_dir(other) / "model.bin").exists():
            continue
        om = WhisperModel(str(C.model_dir(other)), device="cuda", compute_type="float16")
        for rec in report["clips"]:
            enc = om.encode(pad_or_trim(om.feature_extractor(audios[rec["id"]])[:, : om.feature_extractor.nb_max_frames]))
            rec.setdefault("language_id_top5_other", {})[other] = {
                k: round(v, 4) for k, v in om.model.detect_language(enc)[0][:5]}
            segs, _ = om.transcribe(audios[rec["id"]], task=C.WHISPER_TASK, language=language,
                                    **C.DECODE_CONFIGS["common"])
            rec["variants"][f"other:{other}"] = "".join(s.text for s in segs)
        del om

    if a.hf_repo:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        snap = snapshot_download(a.hf_repo, revision=a.hf_revision,
                                 allow_patterns=["*.json", "*.safetensors", "merges.txt"])
        proc = WhisperProcessor.from_pretrained(snap)
        hf = WhisperForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.float32).to("cuda").eval()
        report["hf_repo"], report["hf_revision"] = a.hf_repo, a.hf_revision
        for rec in report["clips"]:
            feats = proc(audios[rec["id"]], sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
            with torch.no_grad():
                out = hf.generate(feats, language=language, task=C.WHISPER_TASK, num_beams=5,
                                  return_timestamps=True)
            rec["variants"]["hf_checkpoint"] = proc.batch_decode(out, skip_special_tokens=True)[0]

    # summary: how many clips are a language switch under each variant
    names = sorted({k for rec in report["clips"] for k in rec["variants"]})
    summary = {}
    for g in ("switch", "control"):
        clips = [r for r in report["clips"] if r["group"] == g]
        summary[g] = {
            "n": len(clips),
            "n_switch_by_variant": {
                k: sum(T.is_language_switch(r["ref"], r["variants"].get(k, ""), a.lang) for r in clips)
                for k in names},
            "n_identical_to_headline": {
                k: sum(r["variants"].get(k, "").strip() == r["headline_hyp"].strip() for r in clips)
                for k in names},
            "mean_duration": float(np.mean([r["duration"] for r in clips])) if clips else None,
            "mean_leading_silence": float(np.mean([r["leading_silence"] for r in clips])) if clips else None,
            "mean_rms_dbfs": float(np.mean([r["rms_dbfs"] for r in clips])) if clips else None,
            "n_speakers": len({r["speaker"] for r in clips}),
            "locales": {loc: sum(r["locale"] == loc for r in clips) for loc in {r["locale"] for r in clips}},
            "mean_p_zh": float(np.mean([r["language_id_top5"].get("<|zh|>", 0.0) for r in clips])) if clips else None,
            "mean_p_en": float(np.mean([r["language_id_top5"].get("<|en|>", 0.0) for r in clips])) if clips else None,
        }
    report["summary"] = summary
    out = C.RESULTS_DIR / f"langswitch_diagnosis.{a.model}.{a.lang}.{a.split}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
