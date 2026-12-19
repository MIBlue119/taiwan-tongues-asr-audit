#!/usr/bin/env python
"""Membership-inference statistics from the per-utterance losses.

For every language and every (target, reference) model pair:
  raw score        NLL_target
  calibrated score NLL_target - NLL_reference   (intrinsic difficulty cancels)
AUC = P(score_train < score_test), 95% CI by bootstrap over speakers (clusters), 2000 resamples.
Paired statistics use the matched (test clip, train clip) pairs.
Writes results/mia_summary.json and results/mia_table.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import unicodedata
import zlib

import numpy as np
from scipy import stats

import common as C


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), Mann-Whitney."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auc(rows, key, rng, B=2000):
    """rows: dicts with group, cluster, score[key]. Members should have the LOWER score."""
    clusters = collections.defaultdict(list)
    for r in rows:
        clusters[r["cluster"]].append(r)
    names = list(clusters)
    m = np.array([-r[key] for r in rows if r["group"] == "train"])
    n = np.array([-r[key] for r in rows if r["group"] == "test"])
    point = auc(m, n)
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(names), len(names))
        mm, nn = [], []
        for i in pick:
            for r in clusters[names[i]]:
                (mm if r["group"] == "train" else nn).append(-r[key])
        if mm and nn:
            bs.append(auc(mm, nn))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"auc": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_train": len(m), "n_test": len(n),
            "n_clusters": len(names)}


def paired(rows, key):
    by = collections.defaultdict(dict)
    for r in rows:
        if r["pair"] >= 0:
            by[r["pair"]].setdefault(r["group"], []).append(r[key])
    d = np.array([np.mean(v["train"]) - np.mean(v["test"]) for v in by.values() if "train" in v and "test" in v])
    if len(d) < 5:
        return None
    w = stats.wilcoxon(d)
    return {"n_pairs": len(d), "mean_diff_train_minus_test": round(float(d.mean()), 4),
            "median_diff": round(float(np.median(d)), 4), "frac_train_lower": round(float((d < 0).mean()), 4),
            "wilcoxon_p": float(w.pvalue),
            "cohens_dz": round(float(d.mean() / d.std(ddof=1)), 4)}


def level(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4), "frac_negative": round(float((v < 0).mean()), 4)}


def load(lang, model, prompt):
    p = C.RESULTS / "scores" / f"{lang}__{model}__{prompt}.jsonl.gz"
    if not p.exists():
        return None
    out, err = {}, 0
    for r in C.read_jsonl(p):
        if "error" in r:
            err += 1
        else:
            out[r["id"]] = r
    return out, err


def analyse(lang, prompt, targets, refs, metric, rng, groups=("train", "test"), samples=None, tag=None, seed_note=""):
    samples = samples or C.read_jsonl(C.RESULTS / f"samples_{lang}.jsonl")
    # one generator per analysis, seeded from its name, so that adding an analysis does not move the other intervals
    rng = np.random.default_rng(zlib.crc32(f"{tag or lang}|{prompt}|{groups}|{seed_note}".encode()))
    res = {"lang": lang, "prompt": prompt, "metric": metric}
    sc = {}
    for m in sorted(set(targets) | set(refs)):
        got = load(tag or lang, m, prompt)
        if got:
            sc[m], res.setdefault("errors", {})[m] = got
    if not sc:
        return res
    base = []
    for s in samples:
        if s["group"] not in groups or not all(s["id"] in sc[m] for m in sc):
            continue
        r = {"id": s["id"], "group": "train" if s["group"] == groups[0] else "test", "pair": s["pair"],
             "cluster": s.get("speaker") or f"pair{s['pair']}", "n_chars": s.get("n_chars", 0), "text_exposure": s.get("text_exposure", 0),
             "punct": any(unicodedata.category(ch)[0] == "P" for ch in s.get("sentence", ""))}
        for m in sc:
            r[m] = sc[m][s["id"]][metric]
        r["dur"] = next(iter(sc.values()))[s["id"]]["dur"]
        r["n_tok"] = next(iter(sc.values()))[s["id"]]["n_tok"]
        base.append(r)
    res["n"] = dict(collections.Counter(r["group"] for r in base))
    if len(res["n"]) < 2:
        return res
    for cov in ("n_chars", "dur", "n_tok", "text_exposure"):
        res[f"covariate_auc_{cov}"] = boot_auc(base, cov, rng, B=300)["auc"]
        res[f"covariate_mean_{cov}"] = {g: round(float(np.mean([r[cov] for r in base if r["group"] == g])), 3) for g in ("train", "test")}
    for m in sc:
        res[f"raw::{m}"] = boot_auc(base, m, rng)
        res[f"raw::{m}"]["mean_nll"] = {g: round(float(np.mean([r[m] for r in base if r["group"] == g])), 4) for g in ("train", "test")}
        res[f"raw::{m}"]["median_nll"] = {g: round(float(np.median([r[m] for r in base if r["group"] == g])), 4) for g in ("train", "test")}
        res[f"raw::{m}"]["paired"] = paired(base, m)
    for t in targets:
        for ref in refs:
            if t == ref or t not in sc or ref not in sc:
                continue
            k = f"cal::{t}-{ref}"
            for r in base:
                r[k] = r[t] - r[ref]
            res[k] = boot_auc(base, k, rng)
            res[k]["paired"] = paired(base, k)
            # level of the calibrated score: negative = the target model fits this transcript better than its base
            res[k]["level"] = {g: level([r[k] for r in base if r["group"] == g]) for g in ("train", "test")}
            res[k]["level_refs_without_punctuation"] = {g: level([r[k] for r in base if r["group"] == g and not r["punct"]]) for g in ("train", "test")}
            # text-exposure strata: test clips whose sentence is / is not in train.tsv, with their matched train clips
            seen_pairs = {r["pair"] for r in base if r["group"] == "test" and r["text_exposure"] >= 1}
            for nm, sub in (("sentence_in_train", [r for r in base if r["pair"] in seen_pairs]),
                            ("sentence_not_in_train", [r for r in base if r["pair"] not in seen_pairs and r["pair"] >= 0])):
                if sum(r["group"] == "test" for r in sub) >= 20 and sum(r["group"] == "train" for r in sub) >= 20:
                    res[k][nm] = boot_auc(sub, k, rng, B=1000)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="nll_mean")
    a = ap.parse_args()
    rng = np.random.default_rng(20261219)
    out = {"main": [], "normalised_text": [], "outside": [], "positive_control": []}
    for lang in C.LANGS:
        for prompt in (["zh", "en"] if lang == "en" else ["zh"]):
            r = analyse(lang, prompt, ["ministry", "large-v3", "breeze25"], ["large-v2"], a.metric, rng)
            if r.get("n"):
                out["main"].append(r)
    # same train/test comparison, scored on normalised transcripts (no punctuation; English lower-cased)
    for lang in ("hakka", "en"):
        if (C.RESULTS / "scores" / f"{lang}_norm__ministry__zh.jsonl.gz").exists():
            r = analyse(lang, "zh", ["ministry"], ["large-v2"], a.metric, rng, tag=f"{lang}_norm")
            r["lang"] = f"{lang}_norm"
            if r.get("n"):
                out["normalised_text"].append(r)
    # non-members taken from Common Voice "other" (outside both ministry splits)
    for lang in ("zhtw_other", "hokkien_other"):
        if (C.RESULTS / f"samples_{lang}.jsonl").exists():
            r = analyse(lang, "zh", ["ministry", "large-v3"], ["large-v2"], a.metric, rng)
            if r.get("n"):
                out["outside"].append(r)
    # positive / negative control: design roles become groups
    dp = C.RESULTS / "positive_control_zhtw_design.jsonl"
    if dp.exists():
        design = C.read_jsonl(dp)
        base = {s["id"]: s for f in ("samples_zhtw.jsonl", "samples_zhtw_other.jsonl") if (C.RESULTS / f).exists()
                for s in C.read_jsonl(C.RESULTS / f)}
        eps = sorted({p.name.split("__")[1] for p in (C.RESULTS / "scores").glob("pc_zhtw__small-ep*__zh.jsonl.gz")})
        specs = [("member_A", "test_A", "train-vs-test design, POSITIVE: train clips were in the fine-tuning set"),
                 ("heldout_B", "test_B", "train-vs-test design, NEGATIVE: train clips held out of the fine-tuning set"),
                 ("omember_A", "other_A", "train-vs-other design, POSITIVE: train clips were in the fine-tuning set"),
                 ("oheldout_B", "other_B", "train-vs-other design, NEGATIVE: train clips held out of the fine-tuning set")]
        for mem, non, label in specs:
            samples = []
            for d in design:
                if d["role"] in (mem, non):
                    s = dict(base[d["id"]])
                    s["group"] = "train" if d["role"] == mem else "test"
                    samples.append(s)
            if not samples or not eps:
                continue
            r = analyse("zhtw", "zh", eps, ["small"], a.metric, rng, samples=samples, tag="pc_zhtw", seed_note=mem)
            r["control"] = label
            out["positive_control"].append(r)
    (C.RESULTS / "mia_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    lines = ["| set | prompt | score | N train / test | AUC | 95% CI | paired mean diff | frac train lower | Wilcoxon p |", "|---|---|---|---|---|---|---|---|---|"]
    for sec in ("main", "normalised_text", "outside", "positive_control"):
        for r in out[sec]:
            name = r["lang"] + (" | control: " + r["control"].split(":")[0] if "control" in r else "")
            for k, v in r.items():
                if isinstance(v, dict) and "auc" in v:
                    p = v.get("paired") or {}
                    lines.append(f"| {name} | {r['prompt']} | {k} | {v['n_train']} / {v['n_test']} | {v['auc']:.3f} | {v['ci95'][0]:.3f}-{v['ci95'][1]:.3f} | "
                                 f"{p.get('mean_diff_train_minus_test','')} | {p.get('frac_train_lower','')} | {p.get('wilcoxon_p', float('nan')):.2g} |")
    lines += ["", "Level of the calibrated score (NLL_target - NLL_reference, nats per token; negative = target fits better than its base)", "",
              "| set | score | group | N | mean | median | share negative | N (refs without punctuation) | median | share negative |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sec in ("main", "normalised_text", "outside", "positive_control"):
        for r in out[sec]:
            name = r["lang"] + (" | control: " + r["control"].split(":")[0] if "control" in r else "") + f" ({r['prompt']})"
            for k, v in r.items():
                if isinstance(v, dict) and "level" in v:
                    for g in ("train", "test"):
                        a1, a2 = v["level"][g], v["level_refs_without_punctuation"][g] or {}
                        lines.append(f"| {name} | {k} | {g} | {a1['n']} | {a1['mean']} | {a1['median']} | {a1['frac_negative']} | {a2.get('n','')} | {a2.get('median','')} | {a2.get('frac_negative','')} |")
    (C.RESULTS / "mia_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
