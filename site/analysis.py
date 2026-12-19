"""Per-utterance analysis of the benchmark hypotheses.

Everything here is computed from eval/results/hyp/**.jsonl with the eval's own
normalisation (eval/textnorm.py) and edit distance (rapidfuzz Levenshtein), so the
per-utterance numbers add up to the corpus-level numbers in summary.json.
"""
from __future__ import annotations

import collections
import csv
import html
import io
import json
import re
from pathlib import Path

from rapidfuzz.distance import Levenshtein

import common as C  # eval/common.py
import textnorm as T  # eval/textnorm.py

MODELS = list(C.MODEL_KEYS)
SUBJECT = "taiwan-tongues-v1.0"
BASELINE = "whisper-large-v2"
_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_LATIN = re.compile(r"[a-z]")

HIST_EDGES = [0.0, 0.10, 0.25, 0.50, 1.0]  # bins: =0, (0,10], (10,25], (25,50], (50,100], >100
HIST_LABELS = ["0%（全對）", "大於 0 至 10%", "10–25%", "25–50%", "50–100%", "超過 100%"]
DUR_EDGES = [3.0, 5.0, 8.0]
DUR_LABELS = ["未滿 3 秒", "3–5 秒", "5–8 秒", "8 秒以上"]


def short(model: str) -> str:
    return C.MODELS[model]["label"].split("/")[-1]


def mcls(model: str) -> str:
    """CSS class carrying a model's colour (static/style.css defines one per model key)."""
    return "m-" + re.sub(r"[^a-z0-9]+", "-", model.lower())


def mlabel(model: str) -> str:
    """Model name with its colour key; the same mark is used in every chart, table and card."""
    return f'<span class="mlab {mcls(model)}"><i class="mdot" aria-hidden="true"></i>{short(model)}</span>'


def unit(lang: str) -> str:
    return "WER" if lang in C.WER_LANGS else "CER"


def tokens(lang: str, text: str) -> list[str]:
    """Scoring units: words for English (WER), characters otherwise (CER)."""
    if lang in C.WER_LANGS:
        return T.english_words(text)
    return list(T.normalize_common(text))


def read_hyp(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line of a run still in progress
                rows.setdefault(r["id"], r)
    return rows


def load(results_dir: Path, split: str = "test", config: str = "common") -> tuple[dict, list[tuple[str, str, int, int]]]:
    """-> (data, incomplete).
    data[lang] = {"models": [...complete runs...], "rows": [row, ...]} with
    row = {id, dur, ref, rtok, hyp{m}, htok{m}, edits{m}, err{m}, mismatch{m}}.
    incomplete = [(model, lang, n_done, n_manifest)] for runs that exist but are unfinished;
    like eval/score.py, unfinished runs are never scored."""
    data, incomplete = {}, []
    for lang in C.LANGS:
        mp = C.manifest_path(lang, split)
        if not mp.exists():
            continue
        manifest = [json.loads(l) for l in open(mp, encoding="utf-8")]
        hyps = {}
        for m in MODELS:
            p = results_dir / "hyp" / config / split / f"{m}.{lang}.jsonl"
            if not p.exists():
                continue
            h = read_hyp(p)
            if len(h) == len(manifest):
                hyps[m] = h
            else:
                incomplete.append((m, lang, len(h), len(manifest)))
        if not hyps:
            continue
        rows = []
        for man in manifest:
            uid = man["id"]
            first = hyps[next(iter(hyps))][uid]
            rtok = tokens(lang, first["ref"])
            if not rtok:
                continue  # eval/score.py drops empty references too
            row = {"id": uid, "dur": float(first.get("duration") or 0.0), "ref": first["ref"], "rtok": rtok,
                   "audio": man["audio"], "hyp": {}, "htok": {}, "edits": {}, "err": {}, "mismatch": {}}
            for m, h in hyps.items():
                raw = h[uid]["hyp"]
                ht = tokens(lang, raw)
                e = Levenshtein.distance(rtok, ht)
                row["hyp"][m], row["htok"][m], row["edits"][m] = raw, ht, e
                row["err"][m] = e / len(rtok)
                row["mismatch"][m] = T.is_language_switch(first["ref"], raw, lang)  # eval/textnorm.py definition
            rows.append(row)
        data[lang] = {"models": list(hyps), "rows": rows, "n_manifest": len(manifest)}
    return data, incomplete


def diff_html(lang: str, rtok: list[str], htok: list[str], tags=("mark class=\"sub\"", "mark", "ins", "ins", "del", "del")) -> str:
    """Hypothesis rendered against the reference: substituted and inserted tokens are marked
    on the hypothesis, deleted reference tokens are shown struck out at their position."""
    sub_o, sub_c, ins_o, ins_c, del_o, del_c = tags
    if not htok:
        return '<span class="meta">（空輸出，整句沒有辨識結果）</span>'
    sep = " " if lang in C.WER_LANGS else ""
    ops, dels = {}, collections.defaultdict(list)
    for op in Levenshtein.editops(rtok, htok):
        if op.tag == "delete":
            dels[op.dest_pos].append(op.src_pos)
        else:
            ops[op.dest_pos] = op.tag
    out = []
    for j in range(len(htok) + 1):
        for i in dels.get(j, []):
            out.append(f"<{del_o}>{html.escape(rtok[i])}</{del_c}>")
        if j < len(htok):
            tok = html.escape(htok[j])
            tag = ops.get(j)
            out.append(f"<{sub_o}>{tok}</{sub_c}>" if tag == "replace" else f"<{ins_o}>{tok}</{ins_c}>" if tag == "insert" else tok)
    return sep.join(out)


# --------------------------------------------------------------------------- statistics
def corpus(rows: list[dict], m: str) -> float | None:
    n = sum(len(r["rtok"]) for r in rows)
    return sum(r["edits"][m] for r in rows) / n if n else None


def head_to_head(d: dict) -> list[tuple[str, str, int, int, int]]:
    out = []
    ms = d["models"]
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            w = sum(1 for r in d["rows"] if r["err"][a] < r["err"][b])
            l = sum(1 for r in d["rows"] if r["err"][a] > r["err"][b])
            out.append((a, b, w, len(d["rows"]) - w - l, l))
    return out


def histogram(d: dict, m: str) -> list[int]:
    counts = [0] * 6
    for r in d["rows"]:
        e = r["err"][m]
        if e == 0:
            counts[0] += 1
        elif e > 1.0:
            counts[5] += 1
        else:
            counts[next(i for i, hi in enumerate(HIST_EDGES[1:], 1) if e <= hi)] += 1
    return counts


def len_buckets(lang: str) -> tuple[list[int], list[str]]:
    if lang in C.WER_LANGS:
        return [5, 10], ["1–5 詞", "6–10 詞", "11 詞以上"]
    return [4, 8, 15], ["1–4 字", "5–8 字", "9–15 字", "16 字以上"]


def bucketed(d: dict, key, edges: list[float], inclusive: bool) -> list[list[dict]]:
    out: list[list[dict]] = [[] for _ in range(len(edges) + 1)]
    for r in d["rows"]:
        v = key(r)
        i = sum(1 for e in edges if (v > e if inclusive else v >= e))
        out[i].append(r)
    return out


def confusions(d: dict, m: str, top: int = 8) -> list[tuple[str, str, int]]:
    c: collections.Counter = collections.Counter()
    for r in d["rows"]:
        rt, ht = r["rtok"], r["htok"][m]
        for op in Levenshtein.editops(rt, ht):
            if op.tag == "replace":
                c[(rt[op.src_pos], ht[op.dest_pos])] += 1
    return [(a, b, n) for (a, b), n in c.most_common(top)]


# --------------------------------------------------------------------------- HTML
def _pct(x, nd=2) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}"


def _share(n: int, total: int) -> str:
    return f"{n:,}（{100 * n / total:.1f}%）" if total else "–"


def _table(head: list[str], rows: list[str], num_from: int = 1, cls: str = "") -> str:
    th = "".join(f'<th{" class=num" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    return f'<table{f" class={cls}" if cls else ""}><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def incomplete_note(incomplete: list) -> str:
    if not incomplete:
        return ""
    items = "、".join(f"{short(m)} 的{C.DATASETS[l]['label']}（{a:,} / {b:,} 句）" for m, l, a, b in incomplete)
    return (f'<div class="callout partial" role="note"><strong>部分結果尚未跑完。</strong>建置本頁時以下推論還沒完成，所以對應的格子留空，'
            f'沒有用跑到一半的結果計分：{items}。</div>')


def lang_caveat(lang: str) -> str:
    return {
        "hakka": '<p class="meta caveat">客語測試集只有 50 句，全部是同一來源的語音合成，參考答案是華語文字。信賴區間很寬，而且量到的可能是對這個合成聲音的熟悉程度。</p>',
        "hokkien": '<p class="meta caveat">台語的參考答案是台語漢字，多數只有 2 到 6 個字。模型輸出華語用字時，意思接近也算錯，一個字就是 17% 到 50%。</p>',
        "zhtw": '<p class="meta caveat">國語測試句有 1,225 / 1,267 句的文字也出現在示範訓練集。Common Voice 是公開資料，任何一個模型都可能在訓練時看過。</p>',
        "en": '<p class="meta caveat">英語取自 Common Voice，267 句來自 267 位不同的說話人。Breeze-ASR-25 的模型卡明列訓練資料含 Common Voice 英語。</p>',
    }.get(lang, "")


def stats_table(lang: str, d: dict, summary: dict, train: dict | None) -> str:
    res = summary["results"].get("test/common", {})
    tres = summary["results"].get("trainsample/common", {})
    key = "wer" if lang in C.WER_LANGS else "common"
    rows_a, rows_b = [], []
    n = len(d["rows"])
    for m in d["models"]:
        s = res.get(m, {}).get(lang, {})
        k = s.get(key)
        mis = sum(1 for r in d["rows"] if r["mismatch"][m])
        over = [r for r in d["rows"] if r["err"][m] > 1.0]
        kept = [r for r in d["rows"] if not r["mismatch"][m]]
        ts = tres.get(m, {}).get(lang, {}).get(key)
        ci = f' <span class="ci">[{_pct(k["ci95"][0])}, {_pct(k["ci95"][1])}]</span>' if k else ""
        if "n_lang_switch" in s:  # same definition, so the two counts must agree
            assert s["n_lang_switch"] == mis, (m, lang, s["n_lang_switch"], mis)
        head_cell = f'{_pct(corpus(d["rows"], m))}{ci}'
        acc = [head_cell, _pct(s.get("common", {}).get("cer")) if lang in C.WER_LANGS else None,
               _pct(s.get("common_rawref", {}).get("cer")) if lang == "hokkien" else None,
               _pct(s.get("ministry", {}).get("cer")),
               f'{_pct(ts["cer"])} <span class="ci">（{ts["n_utt"]:,} 句）</span>' if ts else "–"]
        outp = [_share(sum(1 for r in d["rows"] if r["edits"][m] == 0), n),
                f'{sum(1 for r in d["rows"] if not r["htok"][m]):,}',
                _share(len(over), n), _share(mis, n), _pct(corpus(kept, m)),
                f'{k["sub"]:,} / {k["del"]:,} / {k["ins"]:,}' if k else "–"]
        th = f'<tr data-model="{m}"><th scope="row">{mlabel(m)}</th>'
        rows_a.append(th + "".join(f'<td class="num">{c}</td>' for c in acc if c is not None) + "</tr>")
        rows_b.append(th + "".join(f'<td class="num">{c}</td>' for c in outp) + "</tr>")
    u = unit(lang)
    head_a = (["模型", f"{u} %（95% 信賴區間）"] + (["CER %"] if lang in C.WER_LANGS else []) +
              (["參考答案保留羅馬字時的 CER %"] if lang == "hokkien" else []) +
              ["數產署後處理規則的 CER %", f"示範訓練集樣本的 {u} %"])
    head_b = ["模型", "完全正確的句數", "空輸出", "錯誤率超過 100% 的句數", "語言切換的句數",
              f"排除語言切換句子後的 {u} %", "錯字 / 漏字 / 多字" if lang not in C.WER_LANGS else "錯詞 / 漏詞 / 多詞"]
    return (_table(head_a, rows_a).replace("<table>", f'<table id="stats-{lang}">', 1) +
            "<h3>輸出的樣貌</h3>" + _table(head_b, rows_b))


def h2h_table(lang: str, d: dict, summary: dict) -> str:
    paired = summary.get("paired", {}).get("test/common", {})
    rows = []
    n = len(d["rows"])
    for a, b, w, t, l in head_to_head(d):
        bar = (f'<span class="h2h" role="img" aria-label="{short(a)} 較好 {w}，相同 {t}，{short(b)} 較好 {l}" title="{short(a)} 較好 {w}，相同 {t}，{short(b)} 較好 {l}">'
               f'<i class="{mcls(a)}" style="width:{100 * w / n:.1f}%"></i><u style="width:{100 * t / n:.1f}%"></u>'
               f'<b class="{mcls(b)}" style="width:{100 * l / n:.1f}%"></b></span>')
        diff = "–"
        if a == SUBJECT or b == SUBJECT:
            other = b if a == SUBJECT else a
            p = paired.get(other, {}).get(lang)
            if p:
                sign = 1 if a == SUBJECT else -1
                lo, hi = sorted((sign * p["ci95"][0], sign * p["ci95"][1]))
                diff = f'{100 * sign * p["diff"]:+.2f} <span class="ci">[{100 * lo:+.2f}, {100 * hi:+.2f}]</span>'
        rows.append(f'<tr><th scope="row">{mlabel(a)}<span class="vs">對 {mlabel(b)}</span></th>'
                    f'<td class="num">{w:,}</td><td class="num">{t:,}</td><td class="num">{l:,}</td><td class="barcell">{bar}</td>'
                    f'<td class="num">{diff}</td></tr>')
    return _table(["A 對 B", "A 錯誤率較低的句數", "相同", "B 較低的句數", "比例", f"A 減 B 的{unit(lang)}（百分點，95% 區間）"], rows)


def hist_table(lang: str, d: dict) -> str:
    n = len(d["rows"])
    rows = []
    for m in d["models"]:
        cells = "".join(
            f'<td class="histcell" title="{c} 句"><span class="hbar" style="--h:{c / n:.4f}"></span>'
            f'<span class="hv">{100 * c / n:.0f}%</span></td>' for c in histogram(d, m))
        rows.append(f'<tr class="{mcls(m)}"><th scope="row">{mlabel(m)}</th>{cells}</tr>')
    return _table(["模型"] + HIST_LABELS, rows, cls="hist")


def bucket_table(lang: str, d: dict, by: str) -> str:
    if by == "dur":
        edges, labels, key, incl = DUR_EDGES, DUR_LABELS, (lambda r: r["dur"]), False
    else:
        edges, labels = len_buckets(lang)
        key, incl = (lambda r: len(r["rtok"])), True
    rows = []
    for lab, rs in zip(labels, bucketed(d, key, edges, incl)):
        if not rs:
            continue
        rows.append(f'<tr><th scope="row">{lab}</th><td class="num">{len(rs):,}</td>' +
                    "".join(f'<td class="num">{_pct(corpus(rs, m), 1)}</td>' for m in d["models"]) + "</tr>")
    return _table(["音檔長度" if by == "dur" else "參考答案長度", "句數"] + [mlabel(m) for m in d["models"]], rows)


def confusion_table(lang: str, d: dict) -> str:
    rows = []
    for m in d["models"]:
        items = "".join(f'<span class="cf">{html.escape(a)}→{html.escape(b)} <span class="meta">×{n}</span></span>' for a, b, n in confusions(d, m))
        rows.append(f'<tr><th scope="row">{mlabel(m)}</th><td class="conf">{items or "–"}</td></tr>')
    return _table(["模型", "最常見的替換（參考答案→模型輸出，次數）"], rows, num_from=9)


def detail_html(data: dict, train: dict, summary: dict) -> str:
    out = []
    for lang, d in data.items():
        label = C.DATASETS[lang]["label"]
        u = unit(lang)
        out.append(f'<h2 id="detail-{lang}">{label}：逐句分析（{len(d["rows"]):,} 句）</h2>' + lang_caveat(lang))
        out.append("<h3>錯誤率</h3>" + stats_table(lang, d, summary, train.get(lang)) +
                   f'<p class="meta">「語言切換」沿用 <code>eval/textnorm.py</code> 的定義：國語、台語、客語的輸出不是空的，卻一個漢字也沒有（實際上多半是流利的英文）。'
                   f'英語則是輸出有一半以上是漢字、假名或韓文。「排除語言切換句子後」是把這些句子拿掉後重算，用來看平均數有多少來自這一類輸出。'
                   f'錯誤率超過 100% 表示輸出比參考答案長很多，通常是模型自己編出了內容。</p>')
        if len(d["models"]) > 1:
            out.append("<h3>兩兩比較：每一句誰的錯誤率低</h3>" + h2h_table(lang, d, summary) +
                       '<p class="meta">比例條由左到右是 A 較好、相同、B 較好。差異欄只列有數產署模型的配對，來源是 <code>summary.json</code> 的成對重抽。</p>')
        out.append(f"<h3>逐句{u}的分布</h3>" + hist_table(lang, d) +
                   '<p class="meta">各模型用同一組區間與同一個高度刻度。百分比四捨五入到整數，每一列加起來可能不是剛好 100%。</p>')
        out.append(f"<h3>依音檔長度分組的 {u} %</h3>" + bucket_table(lang, d, "dur"))
        out.append(f"<h3>依參考答案長度分組的 {u} %</h3>" + bucket_table(lang, d, "len"))
        out.append("<h3>最常見的替換</h3>" + confusion_table(lang, d) +
                   ('<p class="meta">英語以詞為單位。</p>' if lang in C.WER_LANGS else
                    '<p class="meta">以字為單位。次數少的項目只是個別句子，不代表系統性的錯誤。</p>'))
    return "".join(out)


# --------------------------------------------------------------------------- explorer data + downloads
XP_TAGS = ("b", "b", "i", "i", "s", "s")


def write_explorer(data: dict, out: Path, have_audio: bool) -> dict:
    """data/<lang>.json (compact, for explorer.js), data/<lang>.csv and data/<lang>.jsonl (downloads)."""
    (out / "data").mkdir(parents=True, exist_ok=True)
    index = {}
    for lang, d in data.items():
        ms = d["models"]
        sep = " " if lang in C.WER_LANGS else ""
        rows = []
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "duration_s", "reference", "reference_normalised", "n_ref_units"] +
                   [f"{m}:{k}" for m in ms for k in ("hypothesis", "hypothesis_normalised", "edits", "error_rate")])
        jl = []
        for r in d["rows"]:
            rows.append([r["id"], round(r["dur"], 2), r["ref"], sep.join(r["rtok"]), len(r["rtok"]),
                         [[r["edits"][m], diff_html(lang, r["rtok"], r["htok"][m], XP_TAGS), r["hyp"][m].strip()] for m in ms]])
            w.writerow([r["id"], f'{r["dur"]:.3f}', r["ref"], sep.join(r["rtok"]), len(r["rtok"])] +
                       [x for m in ms for x in (r["hyp"][m], sep.join(r["htok"][m]), r["edits"][m], f'{r["err"][m]:.4f}')])
            jl.append(json.dumps({"id": r["id"], "duration": r["dur"], "ref": r["ref"], "ref_norm": sep.join(r["rtok"]),
                                  "n_ref": len(r["rtok"]),
                                  "models": {m: {"hyp": r["hyp"][m], "hyp_norm": sep.join(r["htok"][m]),
                                                 "edits": r["edits"][m], "error": round(r["err"][m], 4)} for m in ms}},
                                 ensure_ascii=False))
        (out / "data" / f"{lang}.json").write_text(json.dumps(
            {"lang": lang, "label": C.DATASETS[lang]["label"], "unit": unit(lang), "models": [short(m) for m in ms], "keys": [mcls(m) for m in ms],
             "audio": f"audio/{lang}/" if have_audio else None, "rows": rows}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")
        (out / "data" / f"{lang}.csv").write_text(buf.getvalue(), encoding="utf-8-sig")
        (out / "data" / f"{lang}.jsonl").write_text("\n".join(jl) + "\n", encoding="utf-8")
        index[lang] = {"label": C.DATASETS[lang]["label"], "n": len(rows), "models": [short(m) for m in ms]}
    (out / "data" / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index
