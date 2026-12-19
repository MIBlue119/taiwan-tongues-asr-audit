#!/usr/bin/env python
"""Checks that the CER numbers measure recognition and nothing else.

For every hypothesis file: is every manifest utterance present exactly once, with
the right reference, a non-zero audio duration, and a non-empty output? How many
outputs look like hallucination (repetition loops, output much longer than the
reference) or are written in another script? Also verifies the language/task
tokens in each model's tokenizer and, optionally, compares two result trees
(repeat run or another backend) file by file.

  python verify.py                              # -> results/verification.json
  python verify.py --compare OTHER_RESULTS_DIR  # repeat-run / backend agreement
  python verify.py --compare-configs common hf-matched
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zlib
from pathlib import Path

import common as C
import textnorm as T
from rapidfuzz.distance import Levenshtein
from score import find_hyp, read_jsonl

KANA_HANGUL = re.compile(r"[぀-ヿ가-힯]")
LATIN = re.compile(r"[a-z]")
HAN = re.compile(r"[\u3400-\u9fff]")


def repetition_flag(text: str) -> bool:
    """zlib compression ratio > 2.4 (Whisper's own heuristic) on outputs of >= 20 chars,
    or any 1-4 character unit repeated 5+ times in a row."""
    if re.search(r"(.{1,4}?)\1{4,}", text):
        return True
    b = text.encode("utf-8")
    return len(text) >= 20 and len(b) / len(zlib.compress(b)) > 2.4


def check_file(model, lang, split, config) -> dict | None:
    p = find_hyp(model, lang, split, config)
    if p is None:
        return None
    manifest = {}
    with open(C.manifest_path(lang, split), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            manifest[r["id"]] = r
    raw_lines = sum(1 for _ in (open(p, encoding="utf-8") if p.suffix != ".gz" else __import__("gzip").open(p, "rt")))
    rows = read_jsonl(p)
    ids = {r["id"] for r in rows}
    durs = [r.get("duration", 0.0) for r in rows]
    norm = [(T.normalize_common(r["ref"]), T.normalize_common(r["hyp"])) for r in rows]
    out = {
        "file": str(p.relative_to(C.RESULTS_DIR)),
        "n_manifest": len(manifest),
        "n_rows": len(rows),
        "n_duplicate_lines": raw_lines - len(rows),
        "n_missing": len(set(manifest) - ids),
        "n_unexpected": len(ids - set(manifest)),
        "n_ref_mismatch": sum(1 for r in rows if r["id"] in manifest and manifest[r["id"]]["ref"] != r["ref"]),
        "n_zero_duration": sum(1 for d in durs if d <= 0.1),
        "min_duration": min(durs), "max_duration": max(durs),
        "n_longer_than_30s": sum(1 for d in durs if d > 30.0),
        "audio_hours": sum(durs) / 3600,
        "n_empty_hyp_raw": sum(1 for r in rows if not r["hyp"].strip()),
        "n_empty_hyp_normalised": sum(1 for _, h in norm if not h),
        "n_no_segments": sum(1 for r in rows if r.get("n_segments", 1) == 0),
        "n_multi_segment": sum(1 for r in rows if r.get("n_segments", 1) > 1),
        "n_repetition_flag": sum(1 for _, h in norm if repetition_flag(h)),
        "n_hyp_twice_ref_length": sum(1 for r, h in norm if len(h) > 2 * len(r) + 2),
        "n_hyp_has_kana_or_hangul": sum(1 for _, h in norm if KANA_HANGUL.search(h)),
        "n_hyp_has_latin": sum(1 for _, h in norm if LATIN.search(h)),
        "n_hyp_has_han": sum(1 for _, h in norm if HAN.search(h)),
        "language_tokens": sorted({r.get("language_token", "not recorded") for r in rows}),
        "n_ref_has_latin": sum(1 for r, _ in norm if LATIN.search(r)),
        "n_hyp_changed_by_s2tw": sum(1 for r in rows if T._s2tw.convert(r["hyp"]) != r["hyp"]),
        "n_cer_gt_100": sum(1 for r, h in norm if r and Levenshtein.distance(r, h) > len(r)),
    }
    subset = config.startswith("hf-")  # transformers reference runs cover a subset by design
    out["subset_run"] = subset
    out["ok"] = ((subset or (out["n_rows"] == out["n_manifest"] and out["n_missing"] == 0))
                 and out["n_unexpected"] == 0 and out["n_ref_mismatch"] == 0 and out["n_zero_duration"] == 0)
    return out


def check_tokens() -> dict:
    out = {}
    for key in C.MODEL_KEYS:
        d = C.model_dir(key)
        tj = d / "tokenizer.json"
        if not tj.exists():
            continue
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tj))
        cfg = json.loads((d / "config.json").read_text())
        out[key] = {
            "tokenizer_json_sha256": hashlib.sha256(tj.read_bytes()).hexdigest(),
            "vocab_size": tok.get_vocab_size(),
            "id_zh": tok.token_to_id("<|zh|>"),
            "id_transcribe": tok.token_to_id("<|transcribe|>"),
            "id_translate": tok.token_to_id("<|translate|>"),
            "has_nan_token": tok.token_to_id("<|nan|>") is not None,
            "has_hak_token": tok.token_to_id("<|hak|>") is not None,
            "has_yue_token": tok.token_to_id("<|yue|>") is not None,
            "ct2_lang_ids_count": len(cfg.get("lang_ids", [])),
            "model_bin_bytes": (d / "model.bin").stat().st_size,
        }
    return out


def compare_trees(other: Path, splits, configs) -> dict:
    out = {}
    for split in splits:
        for config in configs:
            for model in C.MODEL_KEYS:
                for lang in C.LANGS:
                    a = find_hyp(model, lang, split, config)
                    b = other / "hyp" / config / split / f"{model}.{lang}.jsonl"
                    if a is None or not b.exists():
                        continue
                    ra = {r["id"]: r["hyp"] for r in read_jsonl(a)}
                    rb = {r["id"]: r["hyp"] for r in read_jsonl(b)}
                    common_ids = sorted(set(ra) & set(rb))
                    out[f"{split}/{config}/{model}/{lang}"] = {
                        "n_compared": len(common_ids),
                        "n_identical": sum(ra[i] == rb[i] for i in common_ids),
                    }
    return out


def compare_configs(c1: str, c2: str, splits) -> dict:
    """Agreement between two decode configs / backends on the utterances both contain."""
    out = {}
    # The ministry's HF checkpoint converts to a byte-identical model.bin, so its transformers
    # run is compared with the CTranslate2 run of the inference model.
    same_weights = {"taiwan-tongues-pretrained-v1.0": "taiwan-tongues-v1.0"}
    for split in splits:
        for model in C.ALL_MODEL_KEYS:
            for lang in C.LANGS:
                a, b = find_hyp(same_weights.get(model, model), lang, split, c1), find_hyp(model, lang, split, c2)
                if a is None or b is None:
                    continue
                ra = {r["id"]: r for r in read_jsonl(a)}
                rb = {r["id"]: r for r in read_jsonl(b)}
                ids = sorted(set(ra) & set(rb))
                e1 = e2 = n = same = sw1 = sw2 = long1 = long2 = e1x = e2x = nx = 0
                words = lang in C.WER_LANGS  # English: word errors
                for i in ids:
                    if words:
                        ref, h1, h2 = (T.english_words(x) for x in (ra[i]["ref"], ra[i]["hyp"], rb[i]["hyp"]))
                    else:
                        ref, h1, h2 = (T.normalize_common(x) for x in (ra[i]["ref"], ra[i]["hyp"], rb[i]["hyp"]))
                    e1 += Levenshtein.distance(ref, h1)
                    e2 += Levenshtein.distance(ref, h2)
                    n += len(ref)
                    same += h1 == h2
                    # runaway output: more than 3x the reference length (+10 units)
                    l1, l2 = len(h1) > 3 * len(ref) + 10, len(h2) > 3 * len(ref) + 10
                    long1 += l1
                    long2 += l2
                    if not (l1 or l2):
                        e1x += Levenshtein.distance(ref, h1)
                        e2x += Levenshtein.distance(ref, h2)
                        nx += len(ref)
                    sw1 += T.is_language_switch(ra[i]["ref"], ra[i]["hyp"], lang)
                    sw2 += T.is_language_switch(rb[i]["ref"], rb[i]["hyp"], lang)
                out[f"{split}/{model}/{lang}"] = {
                    "n_compared": len(ids), "n_identical_after_normalisation": same,
                    "metric": "wer" if words else "cer",
                    f"err_{c1}": e1 / n, f"err_{c2}": e2 / n,
                    f"n_lang_switch_{c1}": sw1, f"n_lang_switch_{c2}": sw2,
                    f"n_runaway_{c1}": long1, f"n_runaway_{c2}": long2,
                    f"err_excl_runaway_{c1}": e1x / max(nx, 1), f"err_excl_runaway_{c2}": e2x / max(nx, 1),
                }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test", "trainsample"])
    ap.add_argument("--configs", nargs="+", default=["common", "upstream", "hf-matched", "hf-card"])
    ap.add_argument("--compare", default=None, help="another results dir holding a repeat run")
    ap.add_argument("--compare-configs", nargs=2, action="append", default=[])
    a = ap.parse_args()

    report = {"files": {}, "tokens": check_tokens()}
    bad = 0
    for split in a.splits:
        for config in a.configs:
            for model in C.ALL_MODEL_KEYS:
                for lang in C.LANGS:
                    r = check_file(model, lang, split, config)
                    if r is None:
                        continue
                    report["files"][f"{split}/{config}/{model}/{lang}"] = r
                    bad += not r["ok"]
    if a.compare:
        report["repeat_run"] = compare_trees(Path(a.compare).resolve(), a.splits, a.configs)
    for c1, c2 in a.compare_configs:
        report[f"agreement_{c1}_vs_{c2}"] = compare_configs(c1, c2, a.splits)
    report["n_files"] = len(report["files"])
    report["n_files_not_ok"] = bad
    (C.RESULTS_DIR / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["n_rows", "n_missing", "n_empty_hyp_normalised", "n_repetition_flag", "n_hyp_twice_ref_length",
            "n_hyp_has_kana_or_hangul", "n_hyp_has_latin", "n_hyp_has_han", "n_hyp_changed_by_s2tw", "n_cer_gt_100", "max_duration"]
    print("file | ok | " + " | ".join(cols))
    for k, r in report["files"].items():
        print(k, "|", r["ok"], "|", " | ".join(str(round(r[c], 2)) for c in cols))
    for k in report:
        if k.startswith("agreement_") or k == "repeat_run":
            print(k, json.dumps(report[k], ensure_ascii=False, indent=1))
    print("tokens", json.dumps(report["tokens"], indent=1))
    print(f"{report['n_files']} files checked, {bad} not ok")


if __name__ == "__main__":
    main()
