#!/usr/bin/env python
"""Score hypothesis jsonl files -> results/summary.json + results/summary.md.

CER is corpus-level: sum(edit distance) / sum(reference characters), with a
percentile bootstrap 95% CI over utterances (10,000 resamples, fixed seed).

Normalisations reported for every (split, decode-config, model, language):
  common            headline normalisation (textnorm.normalize_common)
  ministry          ministry post-processing (evaluate_asr.py + cer.py clean_text),
                    corpus-level Levenshtein CER
  ministry_upstream same text processing, scored exactly like upstream cer.py:
                    difflib-opcode error count, mean of per-utterance CER,
                    utterances with an empty hypothesis are skipped
  common_rawref     like common but WITHOUT removing parenthesised romanisation
                    from the reference (only differs for Hokkien)
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
from rapidfuzz.distance import Levenshtein

import common as C
import textnorm as T

N_BOOT = 10_000


def read_jsonl(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    rows, seen = [], set()
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["id"] not in seen:
                seen.add(r["id"])
                rows.append(r)
    return rows


def find_hyp(model, lang, split, config) -> Path | None:
    p = C.hyp_path(model, lang, split, config)
    for cand in (p, p.with_suffix(".jsonl.gz")):
        if cand.exists():
            return cand
    return None


def bootstrap_ci(edits: np.ndarray, lens: np.ndarray, seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    n = len(edits)
    stats = np.empty(N_BOOT)
    for b0 in range(0, N_BOOT, 500):  # chunked to bound memory
        idx = rng.integers(0, n, size=(min(500, N_BOOT - b0), n))
        stats[b0:b0 + len(idx)] = edits[idx].sum(1) / np.maximum(lens[idx].sum(1), 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def score_pairs(pairs: list[tuple[str, str]]) -> dict:
    """pairs: normalised (ref, hyp). Utterances whose reference is empty are dropped."""
    kept = [(r, h) for r, h in pairs if len(r)]
    edits = np.array([Levenshtein.distance(r, h) for r, h in kept], dtype=np.int64)
    lens = np.array([len(r) for r, _ in kept], dtype=np.int64)
    s = d = i = 0
    for r, h in kept:
        a, b, c = T.edit_counts(r, h)
        s, d, i = s + a, d + b, i + c
    assert s + d + i == int(edits.sum())
    cer = float(edits.sum() / lens.sum())
    # cross-check against jiwer (empty hypotheses are not accepted by jiwer)
    nz = [(r, h) for r, h in kept if len(h)]
    if nz and len(nz) == len(kept):
        if isinstance(kept[0][0], str):
            jc = jiwer.cer([r for r, _ in nz], [h for _, h in nz])
        else:
            jc = jiwer.wer([" ".join(r) for r, _ in nz], [" ".join(h) for _, h in nz])
        assert abs(jc - cer) < 1e-9, (jc, cer)
    lo, hi = bootstrap_ci(edits, lens)
    per_utt = edits / lens
    return {
        "cer": cer, "ci95": [lo, hi],
        "n_utt": len(kept), "n_dropped_empty_ref": len(pairs) - len(kept),
        "ref_chars": int(lens.sum()), "edits": int(edits.sum()),
        "sub": s, "del": d, "ins": i,
        "n_cer_gt_100": int((per_utt > 1.0).sum()),
        "n_exact": int((edits == 0).sum()),
        "n_empty_hyp": sum(1 for _, h in kept if not len(h)),
        "mean_utt_cer": float(per_utt.mean()),
        "_edits": edits, "_lens": lens,
    }


def score_ministry_upstream(pairs: list[tuple[str, str]]) -> dict:
    cers = []
    for r, h in pairs:
        if not r or not h:  # upstream compare_texts() returns None -> file not counted
            continue
        cers.append(T.ministry_difflib_errors(r, h) / len(r))
    return {"mean_utt_cer_difflib": float(np.mean(cers)) if cers else None,
            "n_utt": len(cers), "n_skipped": len(pairs) - len(cers)}


def score_file(rows: list[dict], lang: str) -> dict:
    out = {}
    if lang in C.WER_LANGS:
        # English: WER is the headline; "common" holds the CER on the same normalised text.
        out["wer"] = score_pairs([(T.english_words(r["ref"]), T.english_words(r["hyp"])) for r in rows])
        out["common"] = score_pairs(
            [(T.normalize_english_chars(r["ref"]), T.normalize_english_chars(r["hyp"])) for r in rows])
    else:
        out["common"] = score_pairs([(T.normalize_common(r["ref"]), T.normalize_common(r["hyp"])) for r in rows])
        out["common_rawref"] = score_pairs(
            [(T.normalize_common(r["ref"], strip_roman=False), T.normalize_common(r["hyp"])) for r in rows])
    # language-switch outputs (wrong script for the clip): count them, and re-score without them
    keep = [r for r in rows if not T.is_language_switch(r["ref"], r["hyp"], lang)]
    out["n_lang_switch"] = len(rows) - len(keep)
    if lang in C.WER_LANGS:
        out["excl_lang_switch"] = score_pairs([(T.english_words(r["ref"]), T.english_words(r["hyp"])) for r in keep])
    else:
        out["excl_lang_switch"] = score_pairs(
            [(T.normalize_common(r["ref"]), T.normalize_common(r["hyp"])) for r in keep])
    head = out["wer" if lang in C.WER_LANGS else "common"]
    out["lang_switch_edits"] = head["edits"] - out["excl_lang_switch"]["edits"]
    mp = [(T.normalize_ministry_ref(r["ref"]), T.normalize_ministry_hyp(r["hyp"])) for r in rows]
    out["ministry"] = score_pairs(mp)
    out["ministry_upstream"] = score_ministry_upstream(mp)
    out["audio_hours"] = sum(r.get("duration", 0.0) for r in rows) / 3600
    out["n_files"] = len(rows)
    return out


def pooled(parts: list[dict]) -> dict | None:
    parts = [p for p in parts if p]
    if not parts:
        return None
    edits = np.concatenate([p["_edits"] for p in parts])
    lens = np.concatenate([p["_lens"] for p in parts])
    lo, hi = bootstrap_ci(edits, lens)
    return {"cer": float(edits.sum() / lens.sum()), "ci95": [lo, hi], "n_utt": int(len(edits)),
            "ref_chars": int(lens.sum()), "n_cer_gt_100": int(((edits / lens) > 1).sum())}


def paired_diff(a: dict, b: dict):
    """Paired bootstrap of CER(a) - CER(b) on the same utterances."""
    if len(a["_edits"]) != len(b["_edits"]):
        return None
    rng = np.random.default_rng(C.SEED)
    n = len(a["_edits"])
    diffs = np.empty(N_BOOT)
    for b0 in range(0, N_BOOT, 500):
        idx = rng.integers(0, n, size=(min(500, N_BOOT - b0), n))
        la = np.maximum(a["_lens"][idx].sum(1), 1)
        lb = np.maximum(b["_lens"][idx].sum(1), 1)
        diffs[b0:b0 + len(idx)] = a["_edits"][idx].sum(1) / la - b["_edits"][idx].sum(1) / lb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": a["cer"] - b["cer"], "ci95": [float(lo), float(hi)]}


def strip_private(o):
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not k.startswith("_")}
    return o


def pct(x):
    return "–" if x is None else f"{100 * x:.2f}"


def cell(s):
    if not s:
        return "–"
    return f"{pct(s['cer'])} [{pct(s['ci95'][0])}, {pct(s['ci95'][1])}]"


def md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test", "trainsample"])
    ap.add_argument("--configs", nargs="+", default=list(C.DECODE_CONFIGS))
    ap.add_argument("--n-examples", type=int, default=10)
    a = ap.parse_args()

    summary: dict = {"n_boot": N_BOOT, "seed": C.SEED, "results": {}, "by_origin": {}, "paired": {}}
    hyps: dict = {}
    md: list[str] = ["# ASR benchmark summary (auto-generated by score.py)", ""]

    for split in a.splits:
        for config in a.configs:
            res: dict = defaultdict(dict)
            for model in C.MODEL_KEYS:
                for lang in C.LANGS:
                    p = find_hyp(model, lang, split, config)
                    if p is None:
                        continue
                    rows = read_jsonl(p)
                    mp = C.manifest_path(lang, split)
                    if mp.exists() and not config.startswith("hf-"):
                        n_manifest = sum(1 for _ in open(mp, encoding="utf-8"))
                        if len(rows) != n_manifest:  # never score an unfinished run as if complete
                            print(f"[skip] {p.name} ({split}/{config}): {len(rows)}/{n_manifest} utterances",
                                  file=sys.stderr)
                            continue
                    hyps[(split, config, model, lang)] = {r["id"]: r for r in rows}
                    res[model][lang] = score_file(rows, lang)
            if not res:
                continue
            key = f"{split}/{config}"
            summary["results"][key] = strip_private(res)
            models = [m for m in C.MODEL_KEYS if m in res]

            md += [f"## split = `{split}`, decoding = `{config}`", ""]
            any_model = models[0]
            md += ["| 語言 | 來源 | N | 音檔時數 | 參考字元數 (common) | 參考詞數 (WER) |", "|---|---|---:|---:|---:|---:|"]
            for lang in C.LANGS:
                if lang in res[any_model]:
                    s = res[any_model][lang]
                    md.append(f"| {C.DATASETS[lang]['label']} ({lang}) | {C.DATASETS[lang]['origin']} | "
                              f"{s['common']['n_utt']} | {s['audio_hours']:.2f} | {s['common']['ref_chars']} | "
                              f"{s['wer']['ref_chars'] if 'wer' in s else '–'} |")
            md.append("")
            wer_langs = [l for l in C.WER_LANGS if any(l in res[m] for m in models)]
            if wer_langs:
                md += ["### WER % — English headline (Whisper EnglishTextNormalizer on ref and hyp), [95% bootstrap CI]",
                       "", "| 模型 | " + " | ".join(C.DATASETS[l]["label"] for l in wer_langs) + " |",
                       "|---|" + "---:|" * len(wer_langs)]
                for m in models:
                    md.append(f"| {C.MODELS[m]['label']} | " +
                              " | ".join(cell(res[m].get(l, {}).get("wer")) for l in wer_langs) + " |")
                md.append("")
            for norm, title in (("common", "CER % — common normalisation (headline), [95% bootstrap CI]"),
                                ("ministry", "CER % — ministry post-processing, corpus-level Levenshtein, [95% CI]")):
                md += [f"### {title}", "", "| 模型 | " + " | ".join(C.DATASETS[l]["label"] for l in C.LANGS) + " |",
                       "|---|" + "---:|" * len(C.LANGS)]
                for m in models:
                    md.append(f"| {C.MODELS[m]['label']} | " +
                              " | ".join(cell(res[m].get(l, {}).get(norm)) for l in C.LANGS) + " |")
                md.append("")
            md += ["### CER % — ministry pipeline scored exactly as upstream `cer.py` "
                   "(difflib opcodes, mean of per-utterance CER, empty hypotheses skipped)", "",
                   "| 模型 | " + " | ".join(C.DATASETS[l]["label"] for l in C.LANGS) + " |",
                   "|---|" + "---:|" * len(C.LANGS)]
            for m in models:
                md.append(f"| {C.MODELS[m]['label']} | " + " | ".join(
                    pct(res[m].get(l, {}).get("ministry_upstream", {}).get("mean_utt_cer_difflib"))
                    for l in C.LANGS) + " |")
            md.append("")

            # by audio origin (Common Voice vs TTS) and overall, pooled over languages
            origins = sorted({C.DATASETS[l]["origin"] for l in C.HAN_LANGS})
            by_origin = {}
            md += ["### CER % by audio origin — common normalisation, pooled over the three Han-script languages "
                   "(English is Common Voice and is reported on its own), [95% CI]", "",
                   "| 模型 | " + " | ".join(origins) + " | overall |", "|---|" + "---:|" * (len(origins) + 1)]
            for m in models:
                row = {}
                for o in origins:
                    row[o] = pooled([res[m][l]["common"] for l in C.HAN_LANGS
                                     if l in res[m] and C.DATASETS[l]["origin"] == o])
                row["overall"] = pooled([res[m][l]["common"] for l in C.HAN_LANGS if l in res[m]])
                by_origin[m] = row
                md.append(f"| {C.MODELS[m]['label']} | " + " | ".join(cell(row[o]) for o in origins) +
                          f" | {cell(row['overall'])} |")
            md.append("")
            summary["by_origin"][key] = by_origin

            md += ["### Error breakdown — common normalisation (characters; English row counts words)", "",
                   "| 模型 | 語言 | sub | del | ins | 完全正確句數 | 空輸出 | 錯誤率>100% 句數 | 平均句錯誤率 % |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            for m in models:
                for l in C.LANGS:
                    if l in res[m]:
                        s = res[m][l]["wer" if l in C.WER_LANGS else "common"]
                        md.append(f"| {C.MODELS[m]['label']} | {C.DATASETS[l]['label']}"
                                  f"{' (詞)' if l in C.WER_LANGS else ''} | {s['sub']} | {s['del']} | "
                                  f"{s['ins']} | {s['n_exact']}/{s['n_utt']} | {s['n_empty_hyp']} | "
                                  f"{s['n_cer_gt_100']} | {pct(s['mean_utt_cer'])} |")
            md.append("")

            md += ["### Language-switch outputs (hypothesis in the wrong script) and the error rate without them", "",
                   "Han-script languages: hypothesis contains no Han character. English: at least half of the "
                   "hypothesis is Han/kana/hangul. Error rate = CER (English: WER), common normalisation.", "",
                   "| 模型 | 語言 | 語言切換句數 / N | 這些句子貢獻的編輯數 / 全部編輯數 | 全部句子 % | 排除語言切換句 % [95% CI] |",
                   "|---|---|---:|---:|---:|---:|"]
            for m in models:
                for l in C.LANGS:
                    if l in res[m]:
                        r = res[m][l]
                        h = r["wer" if l in C.WER_LANGS else "common"]
                        md.append(f"| {C.MODELS[m]['label']} | {C.DATASETS[l]['label']} | "
                                  f"{r['n_lang_switch']} / {h['n_utt']} | {r['lang_switch_edits']} / {h['edits']} | "
                                  f"{pct(h['cer'])} | {cell(r['excl_lang_switch'])} |")
            md.append("")

            # paired bootstrap: ministry model minus each other model
            base = "taiwan-tongues-v1.0"
            if base in res:
                paired = {}
                md += [f"### Paired bootstrap: CER({C.MODELS[base]['label']}) − CER(other), percentage points, "
                       "common normalisation (English: WER)", "",
                       "| 對照模型 | " + " | ".join(C.DATASETS[l]["label"] for l in C.LANGS) + " |",
                       "|---|" + "---:|" * len(C.LANGS)]
                for m in models:
                    if m == base:
                        continue
                    cells = []
                    for l in C.LANGS:
                        d = None
                        if l in res[m] and l in res[base]:
                            k = "wer" if l in C.WER_LANGS else "common"
                            d = paired_diff(res[base][l][k], res[m][l][k])
                        paired.setdefault(m, {})[l] = d
                        cells.append("–" if d is None else
                                     f"{100 * d['diff']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]")
                    md.append(f"| {C.MODELS[m]['label']} | " + " | ".join(cells) + " |")
                md.append("")
                summary["paired"][key] = paired

            if config == "common":
                md += [f"### Examples (fixed-seed random sample, raw text) — `{split}`", ""]
                for l in C.LANGS:
                    avail = [m for m in models if (split, config, m, l) in hyps]
                    if not avail:
                        continue
                    ids = sorted(hyps[(split, config, avail[0], l)])
                    pick = random.Random(C.SEED).sample(ids, min(a.n_examples, len(ids)))
                    md += [f"#### {C.DATASETS[l]['label']} ({l})", "",
                           "| id | ref | " + " | ".join(avail) + " |", "|---|---|" + "---|" * len(avail)]
                    for uid in pick:
                        ref = hyps[(split, config, avail[0], l)][uid]["ref"]
                        md.append(f"| {uid} | {md_escape(ref)} | " + " | ".join(
                            md_escape(hyps[(split, config, m, l)].get(uid, {}).get("hyp", "–").strip())
                            for m in avail) + " |")
                    md.append("")

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "summary.json").write_text(
        json.dumps(strip_private(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (C.RESULTS_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
