#!/usr/bin/env python
"""Tables for the report: transcript-variant losses and output-convention statistics.

Reads results/scores/*.jsonl.gz and results/behaviour_*.jsonl.gz.
Writes results/variant_losses.json, results/behaviour_summary.json, results/behaviour_examples.md.
"""
from __future__ import annotations

import collections
import json
import re
import statistics as st
import unicodedata

import jiwer
import opencc

import common as C

S2T = opencc.OpenCC("s2t")
PUNCT_ZH = "，。？！、；：「」『』（）…—"
HAN = re.compile(r"[一-鿿㐀-䶿]")
ZH_NUM = re.compile(r"[一二三四五六七八九十百千萬兩零]")
# Taiwanese / Hakka writing that Mandarin text does not use
TAI_HAN = set("佇毋閣袂予遮欲啥咧矣攏偌𪜶𠢕恁阮咱")
HAK_HAN = set("佢厥摎𠊎个仰恁毋盡當")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in "LN")


def cer(ref: str, hyp: str) -> float | None:
    r, h = norm(ref), norm(hyp)
    if not r:
        return None
    return jiwer.cer(r, h) if h else 1.0


def conv_stats(hyps: list[str]) -> dict:
    n = len(hyps)
    if not n:
        return {}
    han = sum(len(HAN.findall(h)) for h in hyps)
    simp = sum(sum(a != b for a, b in zip(h, S2T.convert(h))) for h in hyps)
    return {
        "n": n,
        "mean_chars": round(st.mean(len(h.strip()) for h in hyps), 1),
        "empty": round(sum(not h.strip() for h in hyps) / n, 3),
        "has_zh_punct": round(sum(any(c in PUNCT_ZH for c in h) for h in hyps) / n, 3),
        "has_ascii_punct": round(sum(bool(re.search(r"[,.?!]", h)) for h in hyps) / n, 3),
        "has_arabic_digit": round(sum(bool(re.search(r"\d", h)) for h in hyps) / n, 3),
        "has_zh_numeral": round(sum(bool(ZH_NUM.search(h)) for h in hyps) / n, 3),
        "has_latin": round(sum(bool(re.search(r"[A-Za-z]", h)) for h in hyps) / n, 3),
        "has_uppercase": round(sum(bool(re.search(r"[A-Z]", h)) for h in hyps) / n, 3),
        "has_fullwidth_paren": round(sum("（" in h for h in hyps) / n, 3),
        "has_question_mark_ascii": round(sum("?" in h for h in hyps) / n, 3),
        "simplified_char_rate": round(simp / han, 4) if han else None,
        "has_taiwanese_han": round(sum(any(c in TAI_HAN for c in h) for h in hyps) / n, 3),
        "has_hakka_han": round(sum(any(c in HAK_HAN for c in h) for h in hyps) / n, 3),
        "has_timestamp_token": round(sum("<|" in h for h in hyps) / n, 3),
    }


def variant_losses():
    out = {}
    for p in sorted((C.RESULTS / "scores").glob("*.jsonl.gz")):
        tag, model, prompt = p.name[: -len(".jsonl.gz")].split("__")
        lang = tag.split("-")[0].replace("pc_zhtw", "zhtw")
        sp = C.RESULTS / f"samples_{lang}.jsonl"
        if not sp.exists() or tag.startswith("pc_"):
            continue
        grp = {r["id"]: r["group"] for r in C.read_jsonl(sp)}
        rows = [r for r in C.read_jsonl(p)]
        err = sum("error" in r for r in rows)
        rows = [r for r in rows if "error" not in r]
        d = {"errors": err}
        for g in ("test", "train", "train_random"):
            v = [r for r in rows if grp.get(r["id"]) == g]
            if v:
                d[g] = {"n": len(v), "nll_mean": round(st.mean(r["nll_mean"] for r in v), 4),
                        "nll_median": round(st.median(r["nll_mean"] for r in v), 4),
                        "nll_text_mean": round(st.mean(r["nll_text_mean"] for r in v if r["nll_text_mean"] is not None), 4),
                        "nll_eot_mean": round(st.mean(r["nll_eot"] for r in v), 4),
                        "mean_tokens": round(st.mean(r["n_tok"] for r in v), 1),
                        "lang_top": dict(collections.Counter(r["lang_top"] for r in v).most_common(4)),
                        "lang_zh_p_mean": round(st.mean(r["lang_zh_p"] for r in v), 4),
                        "notimestamps_p_mean": round(st.mean(r["notimestamps_p"] for r in v), 4),
                        "dur_mean": round(st.mean(r["dur"] for r in v), 2)}
        out[f"{tag}|{model}|{prompt}"] = d
    (C.RESULTS / "variant_losses.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def behaviour():
    summary, ex = {}, ["# Example outputs (first 8 probes of each set, same clips for every model)\n"]
    data = {}
    for p in sorted(C.RESULTS.glob("behaviour_*.jsonl.gz")):
        model = p.name[len("behaviour_"): -len(".jsonl.gz")]
        data[model] = {r["id"]: r for r in C.read_jsonl(p) if "error" not in r}
    if not data:
        return
    probes = C.read_jsonl(C.RESULTS / "probes.jsonl")
    sets = collections.defaultdict(list)
    for p in probes:
        sets[p["set"]].append(p)
    for sname, plist in sets.items():
        ex.append(f"\n## {sname}\n")
        for model, recs in data.items():
            have = [recs[p["id"]] for p in plist if p["id"] in recs]
            if not have:
                continue
            s = {"n": len(have), "lang_top": dict(collections.Counter(r["lang_top"] for r in have).most_common(5)),
                 "lang_zh_p_mean": round(st.mean(r["lang_zh_p"] for r in have), 4)}
            if any("notimestamps_p" in r for r in have):
                s["notimestamps_p_mean"] = round(st.mean(r["notimestamps_p"] for r in have if "notimestamps_p" in r), 4)
            for mode in sorted({m for r in have for m in r["hyp"]}):
                hy = [(r, r["hyp"][mode]) for r in have if mode in r["hyp"]]
                m = conv_stats([h for _, h in hy])
                refs = [r["ref"] for r, _ in hy]
                if sname == "demo_hokkien_test":
                    hanzi = [re.sub(r"（.*）\s*$", "", x).strip() for x in refs]
                    cs = [cer(a, h) for a, (_, h) in zip(hanzi, hy)]
                    m["cer_vs_han_only_ref"] = round(st.mean(c for c in cs if c is not None), 4)
                if sname.startswith("concat"):
                    refs = [x.replace(" | ", "") for x in refs]
                    m["len_ratio_hyp_over_ref"] = round(st.mean(len(norm(h)) / max(1, len(norm(x))) for x, (_, h) in zip(refs, hy)), 3)
                if "translate" not in mode:
                    cs = [cer(x, h) for x, (_, h) in zip(refs, hy)]
                    cs = [c for c in cs if c is not None]
                    m["cer_mean"] = round(st.mean(cs), 4)
                    m["cer_median"] = round(st.median(cs), 4)
                    cs2 = [cer(S2T.convert(x), S2T.convert(h)) for x, (_, h) in zip(refs, hy)]
                    m["cer_mean_after_s2t"] = round(st.mean(c for c in cs2 if c is not None), 4)
                    m["exact_match"] = round(sum(norm(x) == norm(h) for x, (_, h) in zip(refs, hy)) / len(hy), 3)
                    m["exact_match_with_punct"] = round(sum(x.strip() == h.strip() for x, (_, h) in zip(refs, hy)) / len(hy), 3)
                else:
                    m["mostly_ascii"] = round(sum(sum(ord(c) < 128 for c in h) > 0.8 * max(1, len(h)) for _, h in hy) / len(hy), 3)
                s[mode] = m
            summary.setdefault(sname, {})[model] = s
        for p in plist[:8]:
            ex.append(f"- `{p['id']}` ref: {p['ref']}")
            for model, recs in data.items():
                if p["id"] in recs:
                    for mode, h in recs[p["id"]]["hyp"].items():
                        ex.append(f"    - {model} [{mode}]: {h.strip()}")
    (C.RESULTS / "behaviour_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (C.RESULTS / "behaviour_examples.md").write_text("\n".join(ex) + "\n")


def tables():
    """Markdown tables used in TRAINING_DATA.md."""
    L = []
    vp = C.RESULTS / "variant_losses.json"
    if vp.exists():
        v = json.loads(vp.read_text())
        L += ["## Mean token NLL by set, model, prompt\n",
              "| scored text | model | prompt | N test | NLL test | N train | NLL train | tokens/utt | P(zh) | P(notimestamps) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, d in v.items():
            tag, model, prompt = k.split("|")
            te, tr = d.get("test", {}), d.get("train", {})
            L.append(f"| {tag} | {model} | {prompt} | {te.get('n','')} | {te.get('nll_mean','')} | {tr.get('n','')} | {tr.get('nll_mean','')} | "
                     f"{te.get('mean_tokens','')} | {te.get('lang_zh_p_mean','')} | {te.get('notimestamps_p_mean','')} |")
    bp = C.RESULTS / "behaviour_summary.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        cols = ["n", "cer_mean", "cer_mean_after_s2t", "exact_match", "mean_chars", "has_zh_punct", "has_arabic_digit", "has_latin",
                "has_fullwidth_paren", "simplified_char_rate", "has_taiwanese_han", "has_hakka_han", "len_ratio_hyp_over_ref",
                "has_timestamp_token", "mostly_ascii"]
        L += ["\n## Output conventions by probe set\n", "| set | model | mode | lang-id top | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 4)]
        for sname, models in b.items():
            for model, s in models.items():
                for mode, m in s.items():
                    if isinstance(m, dict) and "n" in m:
                        top = ",".join(f"{k}:{v}" for k, v in list(s["lang_top"].items())[:2])
                        L.append(f"| {sname} | {model} | {mode} | {top} | " + " | ".join(str(m.get(c, "")) for c in cols) + " |")
    (C.RESULTS / "summary_tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    v = variant_losses()
    for k, d in v.items():
        print(k, {g: (x["n"], x["nll_mean"]) for g, x in d.items() if isinstance(x, dict)})
    behaviour()
    tables()
