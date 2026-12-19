#!/usr/bin/env python
"""Weights-side evidence about the training transcripts. Reads three tensors per checkpoint.

1. decoder.embed_positions.weight (448 rows). Row p only receives a gradient when a training
   label is longer than p tokens. With no weight decay, rows past the longest label stay
   bit-identical to the base; the per-row delta profile follows how often each position was
   reached. This says how long the training transcripts were, in decoder tokens.
2. decoder.embed_tokens.weight (51865 rows). A token's row moves when the token occurs in the
   training labels (as decoder input, and as a softmax target through the tied output matrix).
   Rows of tokens that never occur move far less. Comparing per-token deltas with the token
   counts of candidate corpora shows which transcript conventions were in the training text.
3. The same quantities for checkpoints whose training text is known (controls).

No pickle is loaded; safetensors only. Outputs results/weights_*.json / .csv.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

import common as C


def find_weights(repo_or_path: str) -> Path:
    p = Path(repo_or_path)
    if p.exists():
        return p / "model.safetensors"
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_or_path, "model.safetensors"))


def tensors(path: Path, names):
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), framework="np") as f:
        keys = set(f.keys())
        for n in names:
            k = n if n in keys else ("model." + n if "model." + n in keys else None)
            if k:
                out[n] = f.get_tensor(k).astype(np.float32)
    return out


NAMES = ["decoder.embed_positions.weight", "decoder.embed_tokens.weight", "proj_out.weight"]


def row_delta(a, b, fp16):
    if fp16:  # compare at the precision of the stored checkpoint
        b = b.astype(np.float16).astype(np.float32)
        a = a.astype(np.float16).astype(np.float32)
    d = a - b
    return np.linalg.norm(d, axis=1), np.linalg.norm(b, axis=1), d, b


def token_counts(tok, texts):
    c = collections.Counter()
    lens = []
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids
        c.update(ids)
        lens.append(len(ids) + 4)  # + sot, lang, task, notimestamps (decoder input positions used)
    return c, lens


def spearman(x, y):
    from scipy import stats

    return float(stats.spearmanr(x, y).statistic)


def auc(pos, neg):
    from scipy import stats

    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=[
        "ministry=adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0=openai/whisper-large-v2",
        "thomas_nan_tw=thomas0104/whisper_large_v2_nan_tw=openai/whisper-large-v2",
        "thomas_nan_tw_only_char=thomas0104/whisper-large-v2-nan-tw-only-char=openai/whisper-large-v2",
        "breeze25=MediaTek-Research/Breeze-ASR-25=openai/whisper-large-v2",
    ], help="name=checkpoint=base")
    ap.add_argument("--corpora", nargs="*", default=[], help="name=path.tsv[:field] extra transcript lists")
    a = ap.parse_args()
    from transformers import WhisperTokenizer

    tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v2")
    vocab_n = 51865

    # candidate transcript corpora: the October 2025 demo train TSVs (what the old card called the training data)
    corpora = {}
    for lang in C.LANGS:
        old = C.snapshot(lang, C.OLD_REV[lang], ["*.tsv"])
        new = C.snapshot(lang, C.NEW_REV[lang], ["*.tsv"])
        corpora[f"demo_{lang}_oct2025"] = [r["sentence"] for r in C.read_tsv(old / "train.tsv")]
        corpora[f"demo_{lang}_dec2026"] = [r["sentence"] for r in C.read_tsv(new / "train.tsv", quoted=True)]
    corpora["demo_hokkien_hanzi_only"] = [re.sub(r"（.*）\s*$", "", s).strip() for s in corpora["demo_hokkien_dec2026"]]
    for spec in a.corpora:
        name, path = spec.split("=", 1)
        field = "sentence"
        if ":" in path:
            path, field = path.rsplit(":", 1)
        corpora[name] = [r[field] for r in C.read_tsv(Path(path))]
    stats_c, counts = {}, {}
    for name, texts in corpora.items():
        c, lens = token_counts(tok, texts)
        counts[name] = c
        lens = np.array(lens)
        stats_c[name] = {"n_sentences": len(texts), "label_len_tokens_incl_prompt": {
            "mean": float(lens.mean()), "p50": float(np.percentile(lens, 50)), "p95": float(np.percentile(lens, 95)),
            "p99": float(np.percentile(lens, 99)), "max": int(lens.max())}, "distinct_tokens": len(c)}

    # token classes for the convention read-out
    def ids(chars):
        out = []
        for ch in chars:
            i = tok(ch, add_special_tokens=False).input_ids
            if len(i) == 1:
                out.append(i[0])
        return sorted(set(out))

    special = {t: tok.convert_tokens_to_ids(t) for t in
               ["<|startoftranscript|>", "<|zh|>", "<|en|>", "<|ja|>", "<|ko|>", "<|id|>", "<|transcribe|>", "<|translate|>",
                "<|notimestamps|>", "<|startofprev|>", "<|nocaptions|>", "<|endoftext|>"]}
    classes = {
        "zh_fullwidth_punct": ids("，。？！、；：「」"),
        "fullwidth_parens": ids("（）"),
        "ascii_punct": ids(list(",.?!") + [" ,", " .", " ?"]),
        "arabic_digits": ids(list("0123456789") + [" 1", " 2", " 3", " 10", " 20"]),
        "zh_numerals": ids("一二三四五六七八九十百千萬"),
        "simplified_only": ids("这们说时个为来过对会还没关东车长见问间门马"),
        "traditional_counterparts": ids("這們說時個為來過對會還沒關東車長見問間門馬"),
        "taiwanese_han": ids("佇毋閣袂予遮欲啥咧矣莫攏偌誠"),
        "hakka_han": ids("佢厥摎毋个仰恁做得盡當"),
        "lomaji_letters": ids(["á", "à", "â", "ā", "í", "ì", "î", "ī", "ó", "ò", "ô", "ō", "ú", "ù", "û", "ū", "é", "è", "ê", "ē", "-"]),
        "japanese_kana": ids("のにはをたがでてとしれさあるいうんか"),
        "korean": ids("이다는에가을의한로하"),
        "timestamps_0-29s": list(range(50364, 50364 + 1500, 50)),
    }

    summary = {"corpora": stats_c, "models": {}}
    rows_out = []
    for spec in a.targets:
        name, ckpt, base = spec.split("=")
        try:
            ta = tensors(find_weights(ckpt), NAMES)
            tb = tensors(find_weights(base), NAMES)
        except Exception as e:
            summary["models"][name] = {"error": repr(e)}
            continue
        from safetensors import safe_open

        with safe_open(str(find_weights(ckpt)), framework="np") as f:
            fp16 = str(f.get_tensor([k for k in f.keys() if k.endswith("decoder.embed_positions.weight")][0]).dtype) == "float16"
        m = {"checkpoint": ckpt, "base": base, "stored_fp16": fp16}
        if "proj_out.weight" in ta:
            m["proj_out_equals_embed_tokens"] = bool(np.array_equal(ta["proj_out.weight"], ta["decoder.embed_tokens.weight"]))
        # --- positions
        dn, bn, d, b = row_delta(ta["decoder.embed_positions.weight"], tb["decoder.embed_positions.weight"], fp16)
        cosw = (d * b).sum(1) / (dn * bn + 1e-20)
        unchanged = np.where(dn == 0)[0]
        m["positions"] = {
            "rows_bit_identical": int(len(unchanged)),
            "first_identical_row": int(unchanged[0]) if len(unchanged) else None,
            "last_changed_row": int(np.where(dn > 0)[0][-1]),
            "rel_delta_by_row": [round(float(x), 5) for x in dn / bn],
            "cos_delta_vs_base_by_row_last50_mean": float(cosw[-50:].mean()),
            "rel_delta_rows_0_3": [float(x) for x in (dn / bn)[:4]],
            "rel_delta_mean_rows_4_19": float((dn / bn)[4:20].mean()),
            "rel_delta_mean_rows_20_49": float((dn / bn)[20:50].mean()),
            "rel_delta_mean_rows_50_99": float((dn / bn)[50:100].mean()),
            "rel_delta_mean_rows_100_199": float((dn / bn)[100:200].mean()),
            "rel_delta_mean_rows_200_299": float((dn / bn)[200:300].mean()),
            "rel_delta_mean_rows_300_447": float((dn / bn)[300:448].mean()),
        }
        # --- tokens
        dn, bn, d, b = row_delta(ta["decoder.embed_tokens.weight"], tb["decoder.embed_tokens.weight"], fp16)
        rel = dn / (bn + 1e-20)
        text_ids = np.arange(0, 50257)
        m["tokens"] = {"median_rel_delta_text_tokens": float(np.median(rel[text_ids])),
                       "p10": float(np.percentile(rel[text_ids], 10)), "p90": float(np.percentile(rel[text_ids], 90)),
                       "p99": float(np.percentile(rel[text_ids], 99)),
                       "special": {k: round(float(rel[v]), 5) for k, v in special.items()},
                       "class_median_rel_delta": {k: (round(float(np.median(rel[v])), 5), len(v)) for k, v in classes.items() if v},
                       "class_percentile_of_median": {k: round(float((rel[text_ids] < np.median(rel[v])).mean()), 3) for k, v in classes.items() if v}}
        top = np.argsort(-rel[text_ids])[:300]
        m["tokens"]["top300_most_changed"] = [tok.decode([int(i)]) for i in top]
        # agreement with each candidate corpus: do tokens present in the corpus have larger deltas than absent ones?
        m["corpus_fit"] = {}
        for cname, c in counts.items():
            present = np.array([i for i in text_ids if c.get(int(i), 0) >= 5])
            absent = np.array([i for i in text_ids if c.get(int(i), 0) == 0])
            cnt = np.array([c.get(int(i), 0) for i in text_ids], float)
            m["corpus_fit"][cname] = {
                "n_tokens_present_ge5": int(len(present)),
                "auc_present_vs_absent": round(auc(rel[present], rel[absent]), 4),
                "spearman_delta_vs_count": round(spearman(rel[text_ids], cnt), 4),
                "median_rel_delta_present": float(np.median(rel[present])), "median_rel_delta_absent": float(np.median(rel[absent])),
                # tokens the corpus uses often that barely moved: evidence the corpus text was NOT in training
                "frequent_but_unmoved": [tok.decode([int(i)]) for i in sorted(present, key=lambda i: -c[int(i)])[:400]
                                         if rel[i] < np.percentile(rel[text_ids], 50)][:40],
            }
        summary["models"][name] = m
        for i in range(vocab_n):
            rows_out.append([name, i, tok.convert_ids_to_tokens(i), round(float(rel[i]), 6)])
        print(name, json.dumps({k: v for k, v in m["positions"].items() if k != "rel_delta_by_row"}), flush=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "weights_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    import gzip

    with gzip.open(C.RESULTS / "weights_token_rel_delta.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "token_id", "token", "rel_delta"])
        w.writerows(rows_out)


if __name__ == "__main__":
    main()
