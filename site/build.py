#!/usr/bin/env python
"""Build the report site into site/dist.

    python site/build.py                 # pages + audio + spectrograms + letter images
    python site/build.py --no-media      # pages only (keeps existing media)

Inputs
  eval/results/summary.json, eval/results/leakage.json, eval/results/hyp/**   (--results)
  extracted demo datasets with test.manifest.jsonl                            (EVAL_DATA_DIR,
      or EVAL_CACHE_DIR/data, exactly as eval/common.py resolves them)
  research/ADI_REPLY_1150020664_redacted.pdf                                  (the agency's reply)
  site/content/*.md                                                           (prose)

External tools: ffmpeg (audio), pdftoppm from poppler (letter page images).
Every benchmark number on the pages is read from summary.json at build time;
per-utterance numbers in the gallery are computed with eval/textnorm.py.
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
sys.path.insert(0, str(REPO / "eval"))
import analysis as A  # noqa: E402
import common as C  # noqa: E402
import gallery as G  # noqa: E402
import charts as V  # noqa: E402
import findings as F  # noqa: E402

REPO_URL = "https://github.com/MIBlue119/taiwan-tongues-asr-audit"
SITE_TITLE = "Taiwan Tongues ASR CE 獨立查核"
SUBJECT = "taiwan-tongues-v1.0"
PAGES = [  # (file stem, nav label, <title>)
    ("index", "研究報告", "數產署 Taiwan Tongues ASR CE 語音辨識專案：程式、模型與實測的獨立查核報告"),
    ("benchmark", "實測數據", "實測數據：四個模型在四種語言示範測試集上的錯誤率"),
    ("listen", "聽聽看", "聽聽看：測試音檔、頻譜圖與各模型的辨識結果"),
    ("explorer", "逐句瀏覽", "逐句瀏覽：每一句測試音檔、每個模型寫了什麼"),
    ("reproduce", "重現步驟", "重現步驟"),
]
# Sections whose source report may not exist yet: placeholder -> report path in the repo.
OPTIONAL_SECTIONS = {
    "training_data": "training-data-inference/TRAINING_DATA.md",
    "script_vs_model": "codex-script-vs-model/CODEX_SCRIPT_VS_MODEL.md",
    "benchmark_reading": "eval/EVAL.md",
}
LETTER_PDF = "research/ADI_REPLY_1150020664_redacted.pdf"
PENDING = ('<div class="callout pending" role="note"><strong>分析進行中。</strong>這一節的實驗在本頁建置時尚未完成，'
           '完成後會更新。目前不對這個問題下任何結論。</div>')

LANG_LABEL = {k: v["label"] for k, v in C.DATASETS.items()}


def short(model: str) -> str:
    return C.MODELS[model]["label"].split("/")[-1]


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.2f}"


def cell(s) -> str:
    if not s:
        return '<td class="num">–</td>'
    return f'<td class="num"><span class="v">{pct(s["cer"])}</span><span class="ci">[{pct(s["ci95"][0])}, {pct(s["ci95"][1])}]</span></td>'


def table(head: list[str], rows: list[str], num_from: int = 1) -> str:
    th = "".join(f'<th scope="col"{" class=num" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


# --------------------------------------------------------------------------- benchmark
def metric_cols(res: dict) -> list[tuple[str, str, str]]:
    """(language, key in summary.json, column label) for the headline table."""
    langs = [l for l in C.LANGS if any(l in res[m] for m in res)]
    cols = [(l, "common", f"{LANG_LABEL[l]} CER") for l in langs if l in C.HAN_LANGS]
    cols += [(l, "wer", f"{LANG_LABEL[l]} WER") for l in langs if l in C.WER_LANGS]
    cols += [(l, "common", f"{LANG_LABEL[l]} CER") for l in langs if l in C.WER_LANGS]
    return cols


def bench_main(summary: dict, key: str = "test/common", table_id: str = "bench-main") -> str:
    res = summary["results"].get(key)
    if not res:
        return PENDING
    cols = metric_cols(res)
    models = [m for m in C.MODEL_KEYS if m in res]
    rows = []
    for m in models:
        tds = "".join(cell(res[m].get(l, {}).get(k)) for l, k, _ in cols)
        rows.append(f'<tr data-model="{m}" class="{A.mcls(m)}"><th scope="row">{A.mlabel(m)}</th>{tds}</tr>')
    n_cells = []
    for l, k, _ in cols:
        s = next((res[m][l][k] for m in models if l in res[m]), None)
        unit = "詞" if k == "wer" else "字"
        n_cells.append(f'<td class="num">{s["n_utt"]:,} 句<span class="ci">{s["ref_chars"]:,} {unit}</span></td>' if s else '<td class="num">–</td>')
    rows.append(f'<tr class="foot"><th scope="row">測試集大小</th>{"".join(n_cells)}</tr>')
    t = table(["模型"] + [c for _, _, c in cols], rows)
    return t.replace("<table>", f'<table id="{table_id}">', 1)


SMALL_N = 100  # test sets under this many utterances get a visible small-sample flag on the chart


def bench_chart(summary: dict, key: str = "test/common") -> str:
    res = summary["results"].get(key)
    if not res:
        return ""
    models = [m for m in C.MODEL_KEYS if m in res]
    out = []
    panels = [(l, "wer" if l in C.WER_LANGS else "common") for l in C.LANGS if any(l in res[m] for m in models)]
    for lang, k in panels:
        have = {m: res[m][lang][k] for m in models if lang in res[m] and k in res[m][lang]}
        xmax, ticks = V.scale(max(s["ci95"][1] for s in have.values()) * 100, 4)
        rows = []
        for m in models:
            s = have.get(m)
            if not s:
                rows.append(V.row(A.mlabel(m), V.grid(ticks, xmax), '<span class="na">–</span>', f"{A.mcls(m)} missing"))
                continue
            v, lo, hi = (100 * s["cer"], 100 * s["ci95"][0], 100 * s["ci95"][1])
            tip = f"{short(m)}：{v:.2f}%（95% 信賴區間 {lo:.2f} 至 {hi:.2f}）"
            inner = V.grid(ticks, xmax) + V.interval(lo, hi, xmax) + V.marker(v, xmax, "diamond" if m == SUBJECT else "dot")
            rows.append(V.row(A.mlabel(m), inner, f'{v:.1f}%',
                              f'{A.mcls(m)}{" subject" if m == SUBJECT else ""}', tip))
        n = next(iter(have.values()))["n_utt"]
        metric = "WER，詞錯誤率" if k == "wer" else "CER，字元錯誤率"
        flag = f'<span class="flag">小樣本</span>' if n < SMALL_N else ""
        out.append(f'<figure class="panel"><figcaption class="panel-head"><span class="pt">{LANG_LABEL[lang]}</span>'
                   f'<span class="pm">{metric}</span><span class="pn">{n:,} 句{flag}</span></figcaption>'
                   f'<div class="plot">{"".join(rows)}{V.axis(ticks, xmax, lambda t: f"{t:g}%")}</div>{A.lang_caveat(lang)}</figure>')
    return ('<div class="chart bench-chart" role="group" aria-label="各模型在各語言測試集的錯誤率與 95% 信賴區間，數值同上表">'
            + "".join(out) + "</div>"
            '<p class="meta chart-note">圓點是錯誤率，橫線是 95% 信賴區間，越靠左越好。各語言的橫軸刻度不同，不能跨圖比長度。'
            '數產署的模型以菱形與強調色標示，其餘模型各有固定顏色，全站一致。圖中數值與上表相同。</p>')


def bench_paired(summary: dict, key: str = "test/common") -> str:
    paired = summary.get("paired", {}).get(key)
    res = summary["results"].get(key)
    if not paired or not res:
        return PENDING
    langs = [l for l in C.LANGS if any((paired[m].get(l) is not None) for m in paired)]
    rows = []
    for m in C.MODEL_KEYS:
        if m not in paired:
            continue
        tds = []
        for l in langs:
            d = paired[m].get(l)
            tds.append('<td class="num">–</td>' if d is None else
                       f'<td class="num"><span class="v">{100 * d["diff"]:+.2f}</span><span class="ci">[{100 * d["ci95"][0]:+.2f}, {100 * d["ci95"][1]:+.2f}]</span></td>')
        rows.append(f'<tr><th scope="row">{A.mlabel(SUBJECT)} <span class="vs">減 {A.mlabel(m)}</span></th>{"".join(tds)}</tr>')
    head = ["比較"] + [f'{LANG_LABEL[l]}（{"WER" if l in C.WER_LANGS else "CER"}）' for l in langs]
    return table(head, rows).replace("<table>", '<table id="bench-paired">', 1)


def bench_bullets(summary: dict, key: str = "test/common") -> str:
    """Headline numbers in the verdict block: one row per language, one column per model."""
    res = summary["results"].get(key)
    if not res or SUBJECT not in res:
        return PENDING
    models = [m for m in C.MODEL_KEYS if m in res]
    rows = []
    for lang in C.LANGS:
        k = "wer" if lang in C.WER_LANGS else "common"
        have = {m: res[m][lang][k] for m in models if lang in res.get(m, {})}
        if not have:
            continue
        metric = "WER" if k == "wer" else "CER"
        tds = "".join(f'<td class="num{" subject" if m == SUBJECT else ""}">{pct(have[m]["cer"]) + "%" if m in have else "–"}</td>' for m in models)
        rows.append(f'<tr><th scope="row"><strong>{LANG_LABEL[lang]}</strong><span class="ci">{metric}，{next(iter(have.values()))["n_utt"]:,} 句</span></th>{tds}</tr>')
    return table(["語言"] + [A.mlabel(m) for m in models], rows).replace("<table>", '<table class="glance">', 1)


def bench_full(summary: dict, leakage: dict | None) -> str:
    if not summary["results"]:
        return PENDING
    split_name = {"test": "test（示範資料集的測試集）", "trainsample": "trainsample（從示範資料集訓練集抽出的樣本）"}
    cfg_name = {"common": "common（本報告的主要解碼設定）", "upstream": "upstream（數產署 evaluate_asr.py 的解碼設定）"}
    out = []
    for key, res in summary["results"].items():
        split, config = key.split("/")
        models = [m for m in C.MODEL_KEYS if m in res]
        langs = [l for l in C.LANGS if any(l in res[m] for m in models)]
        out.append(f'<h2 id="{split}-{config}">{split_name.get(split, split)}，{cfg_name.get(config, config)}</h2>')
        out.append("<h3>主要正規化的 CER 與英語 WER（%）</h3>" + bench_main(summary, key, f"bench-{split}-{config}"))
        for norm, title in (("ministry", "數產署後處理規則，整體 Levenshtein CER（%）"),
                            ("common_rawref", "參考答案不刪羅馬字註記時的 CER（%）")):
            ls = [l for l in langs if any(norm in res[m].get(l, {}) for m in models)]
            if ls:
                rows = [f'<tr><th scope="row">{A.mlabel(m)}</th>' + "".join(cell(res[m].get(l, {}).get(norm)) for l in ls) + "</tr>"
                        for m in models]
                out.append(f"<h3>{title}</h3>" + table(["模型"] + [LANG_LABEL[l] for l in ls], rows))
        rows = [f'<tr><th scope="row">{A.mlabel(m)}</th>' + "".join(
            f'<td class="num">{pct(res[m].get(l, {}).get("ministry_upstream", {}).get("mean_utt_cer_difflib"))}</td>' for l in langs)
            + "</tr>" for m in models]
        out.append("<h3>完全照數產署 <code>cer.py</code> 的算法（difflib 對齊、逐句平均、跳過空輸出，%）</h3>"
                   + table(["模型"] + [LANG_LABEL[l] for l in langs], rows))
        rows = []
        for m in models:
            for l in langs:
                if l in res[m]:
                    s = res[m][l]["wer" if l in C.WER_LANGS else "common"]
                    rows.append(f'<tr><th scope="row">{A.mlabel(m)}</th><td>{LANG_LABEL[l]}{"（詞）" if l in C.WER_LANGS else ""}</td>'
                                + "".join(f'<td class="num">{v}</td>' for v in (
                                    s["sub"], s["del"], s["ins"], f'{s["n_exact"]}/{s["n_utt"]}', s["n_empty_hyp"],
                                    s["n_cer_gt_100"], pct(s["mean_utt_cer"]))) + "</tr>")
        out.append("<h3>錯誤組成</h3>" + table(
            ["模型", "語言", "錯字", "漏字", "多字", "完全正確句數", "空輸出", "錯誤率超過 100% 的句數", "逐句平均錯誤率 %"], rows, 2))
        bo = summary.get("by_origin", {}).get(key)
        if bo:
            origins = [o for o in ("common_voice", "tts_synthetic", "overall") if any(bo[m].get(o) for m in bo)]
            name = {"common_voice": "Common Voice 錄音（國語加台語）", "tts_synthetic": "語音合成（客語）", "overall": "三種語言合計"}
            rows = [f'<tr><th scope="row">{A.mlabel(m)}</th>' + "".join(cell(bo[m].get(o)) for o in origins) + "</tr>"
                    for m in C.MODEL_KEYS if m in bo]
            out.append("<h3>依音檔來源合併的 CER（%，不含英語）</h3>" + table(["模型"] + [name[o] for o in origins], rows))
        if key in summary.get("paired", {}):
            out.append("<h3>成對差異（百分點，負值表示數產署模型錯誤率較低）</h3>"
                       + bench_paired(summary, key).replace('id="bench-paired"', f'id="paired-{split}-{config}"'))
    if leakage:
        rows = []
        for l in C.LANGS:
            if l not in leakage:
                continue
            d = leakage[l]
            rows.append(
                f'<tr><th scope="row">{LANG_LABEL[l]}</th>' + "".join(f'<td class="num">{v}</td>' for v in (
                    f'{d["n_test"]:,}', f'{d["n_train"]:,}', d["test_clips_also_in_train"],
                    f'{d["test_utts_sentence_in_train_normalised"]:,}',
                    f'{d["test_utts_speaker_in_train"]:,}' if "test_utts_speaker_in_train" in d else "不適用")) + "</tr>")
        out.append('<h2 id="leakage">示範資料集內部：測試集與訓練集的重疊</h2>'
                   '<p>下表只比較示範資料集自己的 <code>test.tsv</code> 與 <code>train.tsv</code>，來源是 <code>eval/results/leakage.json</code>。'
                   '它回答的是「如果有人用示範訓練集訓練，測試集還算不算沒看過」，不是「數產署模型實際用了什麼資料」。</p>'
                   + table(["語言", "測試句數", "訓練句數", "同一音檔也在訓練集", "句子文字也在訓練集的測試句", "說話人也在訓練集的測試句"], rows))
    return "".join(out)


# --------------------------------------------------------------------------- weight lineage (section 6)
ADI = "adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0"
LINEAGE_CONTROLS = [  # (file prefix in forensics/results/summary_pairs.csv, relation, blocks shown)
    ("pair__POSCTRL__shaobai-hokkien-v1__breeze-asr-25", "已知父子（A 的模型卡宣告以 B 為基底）", ["decoder"]),
    ("pair__thomas0104-only-char__thomas0104-nan-tw", "同一作者、同一份資料各自訓練", ["encoder", "decoder"]),
    ("pair__NEGCTRL__breeze-asr-26__thomas0104-nan-tw", "不同團隊各自微調", ["encoder", "decoder"]),
    ("pair__NEGCTRL__breeze-asr-25__thomas0104-only-char", "不同團隊各自微調", ["decoder"]),
]
LINEAGE_CANDIDATES = ["breeze-asr-26", "breeze-asr-25", "thomas0104-nan-tw", "thomas0104-only-char",
                      "ouob-ct2-of-formospeech-hakka-large-v2-v1", "xa9-faster-whisper-large-v2-zh-tw"]
BLOCK = {"encoder": "編碼器", "decoder": "解碼器"}


def lineage_blocks() -> dict[str, str]:
    import csv
    rows = list(csv.DictReader(open(REPO / "forensics" / "results" / "summary_pairs.csv", encoding="utf-8")))
    idx = {(r["file"].removesuffix(".summary.json"), r["block"]): r for r in rows}
    p2 = lambda x: f"{100 * float(x):.2f}%"
    name = lambda x: x.split("/")[-1]
    blk = lambda b: f'<span class="nowrap">{BLOCK[b]}</span>'
    ctrl, dots = [], []
    bands: dict[str, list[float]] = {}
    for f, rel, blocks in LINEAGE_CONTROLS:
        for b in blocks:
            r = idx[(f, b)]
            ctrl.append(f'<tr><td>{rel}</td><td>{name(r["a"])}</td><td>{name(r["b"])}</td><td>{blk(b)}</td>'
                        f'<td class="num">{p2(r["d_ab"])}</td><td class="num">{p2(r["d_a_base"])}</td>'
                        f'<td class="num">{float(r["cos_delta_pooled"]):.3f}</td></tr>')
        r = idx[(f, "decoder")]
        v = float(r["cos_delta_pooled"])
        bands.setdefault(rel.split("（")[0], []).append(v)
        dots.append((rel.split("（")[0], f"{name(r['a'])} 對 {name(r['b'])}", v, False))
    cand = []
    for c in LINEAGE_CANDIDATES:
        for b in ("encoder", "decoder"):
            r = idx[(f"pair__adi-pretrained__{c}", b)]
            n_t = r["n_tensors"]
            cand.append(f'<tr><td>{r["b"]}</td><td>{blk(b)}</td><td class="num">{p2(r["d_ab"])}</td>'
                        f'<td class="num">{p2(r["d_b_base"])}</td><td class="num">{float(r["cos_delta_pooled"]):.3f}</td>'
                        f'<td class="num">{r["n_identical_ab"]} / {n_t}</td></tr>')
        r = idx[(f"pair__adi-pretrained__{c}", "decoder")]
        dots.append(("數產署模型", f"對 {name(r['b'])}", float(r["cos_delta_pooled"]), True))
    a = idx[("pair__adi-pretrained__breeze-asr-26", "encoder")], idx[("pair__adi-pretrained__breeze-asr-26", "decoder")]
    xmax, ticks = V.scale(max(v for *_, v, _ in dots) * 1.05, 4)
    # Control bands: the range each known relation spans on the decoder, drawn behind every row.
    band_svg = ""
    legend = []
    for i, (rel, vs) in enumerate(bands.items()):
        lo, hi = min(vs), max(vs)
        x1, x2 = V._x(max(lo, 0), xmax), V._x(max(hi, 0), xmax)
        band_svg += f'<rect class="band b{i}" x="{x1}" y="0" width="{(max(hi, 0) - max(lo, 0)) / xmax * 100:.3f}%" height="{V.ROW_H}"/>'
        band_svg += f'<line class="bandl b{i}" x1="{x1}" x2="{x1}" y1="0" y2="{V.ROW_H}"/><line class="bandl b{i}" x1="{x2}" x2="{x2}" y1="0" y2="{V.ROW_H}"/>'
        rng = f"{lo:.3f}" if lo == hi else f"{lo:.3f}–{hi:.3f}"
        legend.append(f'<span class="lg"><i class="sw band b{i}"></i>{rel}　{rng}</span>')
    drows, last = [], None
    for grp, lab, v, subj in dots:
        if subj != last:
            drows.append(f'<div class="pgroup">{"數產署模型對各候選（強調色）" if subj else "對照組（灰）"}</div>')
            last = subj
        inner = band_svg + V.grid(ticks, xmax) + V.marker(v, xmax, "diamond" if subj else "dot", "mk")
        label = lab if subj else f'{lab}<span class="sub">{grp}</span>'
        drows.append(V.row(label, inner, f"{v:.3f}", "subject m-taiwan-tongues-v1-0" if subj else "control",
                           f"{grp}：{lab}：{v:.3f}" if not subj else f"數產署模型 {lab}：{v:.3f}"))
    chart = ('<figure class="chart lineage-chart" aria-label="解碼器 delta cosine：對照組與數產署模型對各候選，數值同表格">'
             '<figcaption class="chart-title">解碼器的 delta cosine：對照組（灰）與數產署模型對各候選（強調色）</figcaption>'
             f'<div class="legend">{"".join(legend)}</div>'
             f'<div class="plot wide-lab">{"".join(drows)}{V.axis(ticks, xmax, lambda t: f"{t:.1f}")}</div></figure>'
             '<p class="meta chart-note">越靠右，表示兩個模型相對於 large-v2 的變化方向越一致。已知父子關係在 0.74。'
             '數產署模型對六個候選都落在 0.03 以下，和互不相關的對照組在同一區。資料：<code>forensics/results/summary_pairs.csv</code>。</p>')
    head_c = ["關係", "模型 A", "模型 B", "區塊", "A 到 B 的距離", "A 到 large-v2 的距離", "delta cosine"]
    head_k = ["候選", "區塊", "數產署模型到候選的距離", "候選到 large-v2 的距離", "delta cosine", "逐位元相同的張量"]
    return {"lineage_controls": table(head_c, ctrl, 4), "lineage_candidates": table(head_k, cand, 2), "lineage_chart": chart,
            "adi_enc": p2(a[0]["d_a_base"]), "adi_dec": p2(a[1]["d_a_base"])}


# --------------------------------------------------------------------------- code provenance (section 5)
PROV_RESULTS = "research/scripts/similarity_results.txt"


def prov_chart() -> str:
    """Line-level similarity of each file to VoiceStreamAI, parsed from the provenance script's output."""
    src = REPO / PROV_RESULTS
    if not src.exists():
        return ""
    same, other, base = [], [], {}
    sec, cur, sub = None, None, None
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            sec = ("same" if "vs VoiceStreamAI" in line else "other" if line.startswith("## 無同名上游") else
                   "base" if "基準線" in line else None)
            cur = sub = None
            continue
        if line.startswith("# "):
            if sec == "base" and " vs " in line:
                sub = "ufal" if "ufal" in line else None
                continue
            cur = line[2:].strip()
            continue
        if "\tratio=" not in line and "	ratio=" not in line:
            continue
        ratio = float(line.split("ratio=")[1].split()[0])
        if sec == "same" and cur:
            same.append((cur, ratio))
        elif sec == "other" and cur:
            other.append((cur, ratio))
        elif sec == "base" and sub == "ufal" and cur:
            base[cur] = max(base.get(cur, 0.0), ratio)
    if not same:
        return ""
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    rows = ['<div class="pgroup">串流模組 <code>api/stt_streaming/src/</code>：對 VoiceStreamAI 的同名檔</div>']
    for path, r in sorted(same, key=lambda x: -x[1]):
        b = base.get(path)
        inner = V.grid(ticks, 1.0)
        if b is not None:
            inner += f'<line class="basetick" x1="{V._x(b, 1.0)}" x2="{V._x(b, 1.0)}" y1="{V.MID - 7}" y2="{V.MID + 7}"/>'
        inner += f'<line class="stem" x1="0%" x2="{V._x(r, 1.0)}" y1="{V.MID}" y2="{V.MID}"/>' + V.marker(r, 1.0, "dot", "mk")
        rows.append(V.row(f"<code>{html.escape(path)}</code>", inner, f"{r:.3f}", "prov same",
                          f"{path}：ratio {r:.3f}" + (f"；對無關專案 {b:.3f}" if b is not None else "")))
    rows.append('<div class="pgroup">其他檔案：對 VoiceStreamAI 全部歷史檔取最佳匹配</div>')
    for path, r in sorted(other, key=lambda x: -x[1]):
        inner = V.grid(ticks, 1.0) + f'<line class="stem" x1="0%" x2="{V._x(r, 1.0)}" y1="{V.MID}" y2="{V.MID}"/>' + V.marker(r, 1.0, "ring", "mk")
        rows.append(V.row(f"<code>{html.escape(path)}</code>", inner, f"{r:.3f}", "prov other", f"{path}：ratio {r:.3f}"))
    return ('<figure class="chart prov-chart" aria-label="各程式檔對 VoiceStreamAI 的行級相似度 ratio，數值見圖右">'
            '<figcaption class="chart-title">各程式檔對 VoiceStreamAI 的行級相似度（ratio，1.000 為逐行相同）</figcaption>'
            '<div class="legend"><span class="lg"><i class="sw dot"></i>同名檔的 ratio</span>'
            '<span class="lg"><i class="sw ring"></i>沒有同名檔時的最佳匹配</span>'
            '<span class="lg"><i class="sw tick"></i>同一檔案對無關串流專案（ufal/whisper_streaming）的 ratio</span></div>'
            f'<div class="plot wide-lab">{"".join(rows)}{V.axis(ticks, 1.0, lambda t: f"{t:.2f}")}</div></figure>'
            f'<p class="meta chart-note">資料：<code>{PROV_RESULTS}</code>。</p>')


# --------------------------------------------------------------------------- spending (section 9)
SURVEY_URL = "https://taiwan-speech-data.weiren.chatgpt.site/"
ASR_SUBCONTRACT = 30_000_000  # the agency's written reply, research/ADI_REPLY.md
# Wording condensed from the survey's per-agency table (data-check date 2026-12-19).
AGENCY_NOTES = {
    "客委會": ("客委會", "語音資料庫 3 案，田野典藏 1 案",
            "HAT 客語語料可申請商用，三組辨識及媒體資料合計 976 小時。官方 API 另限非營利用途"),
    "教育部": ("教育部及國教院", "台語語料建置、典藏與平台，另有 6 筆華語電視節目音檔及文字採購",
            "教育部報告已蒐集台語 6,136 小時。前期計畫的 TAT_MOE 208 小時可申請。華語電視原音的授權待查"),
    "原語會": ("原民會／原語會", "語言資料庫 4 案，族語 AI 2 案",
            "族語辨識、合成、翻譯可在網站試用。前期計畫的錄音、程式與模型須申請授權"),
    "文化部": ("文化部", "馬祖語語料及語音庫，第 1 至 3 期",
            "已收錄 73 小時口語。限研究與教育的非商業使用"),
}


def spend_blocks() -> dict[str, str]:
    import csv
    rows = list(csv.DictReader(open(SITE / "data" / "speech_contracts.csv", encoding="utf-8-sig")))
    agg: dict[str, list[int]] = {}
    for r in rows:
        a = agg.setdefault(r["機關組別"], [0, 0])
        a[0] += 1
        a[1] += int(r["金額新臺幣元"])
    total = sum(v[1] for v in agg.values())
    order = sorted(agg, key=lambda k: -agg[k][1])
    xmax = max(max(v[1] for v in agg.values()), ASR_SUBCONTRACT)
    bar = lambda amt, cls="": (f'<rect class="bar{cls}" x="0" y="{V.MID - 9}" width="{amt / xmax * 100:.3f}%" height="18" rx="2"/>')
    bars = []
    for k in order:
        n, amt = agg[k]
        bars.append(V.row(f'{AGENCY_NOTES[k][0]}<span class="sub">{n} 案</span>', bar(amt), f"{amt / 1e8:.2f} 億", "spend",
                          f"{AGENCY_NOTES[k][0]}：{n} 案，{amt:,} 元"))
    bars.append('<div class="psep" role="separator"></div>')
    bars.append(V.row('對照：數產署 ASR 服務分包<span class="sub">模型與場域導入，不含語料</span>', bar(ASR_SUBCONTRACT, " hatch"),
                      f"{ASR_SUBCONTRACT / 1e8:.2f} 億", "spend ref", f"數產署 ASR 服務分包：{ASR_SUBCONTRACT:,} 元"))
    chart = ('<figure class="chart spend-chart" aria-label="各機關語音語料主案的合約及決標金額，數值同下表">'
             '<figcaption class="chart-title">2021 至 2026 年語音語料主案的合約及決標金額（新臺幣）</figcaption>'
             f'<div class="plot wide-lab">{"".join(bars)}</div></figure>'
             f'<p class="meta chart-note">資料來源：<a href="{SURVEY_URL}">台灣語音語料調查</a>的逐案表，資料核對日 2026-12-19。'
             '最下面一列是數產署回復所述的 ASR 服務分包金額，合約性質不同，只供對照規模。</p>')
    trs = [f'<tr><th scope="row">{AGENCY_NOTES[k][0]}</th><td class="num">{agg[k][0]}</td><td class="num">{agg[k][1]:,}</td>'
           f'<td>{AGENCY_NOTES[k][1]}</td><td>{AGENCY_NOTES[k][2]}</td></tr>' for k in order]
    trs.append(f'<tr class="foot"><th scope="row">合計</th><td class="num">{len(rows)}</td><td class="num">{total:,}</td><td></td><td></td></tr>')
    tbl = ('<table id="spend-table"><thead><tr><th>機關</th><th class="num">案數</th><th class="num">金額（元）</th><th>主要工作</th>'
           f'<th>目前可以使用的成果</th></tr></thead><tbody>{"".join(trs)}</tbody></table>')
    return {"spend_chart": chart, "spend_table": tbl, "spend_n": str(len(rows)), "spend_total": f"{total:,}"}


# --------------------------------------------------------------------------- gallery
INTERIM = ('<div class="callout interim" id="interim" role="note"><strong>期中結果。</strong>本頁建置時，評測的正式報告（<code>eval/EVAL.md</code>）還沒定稿，'
           '部分推論仍在進行。這裡的數字由評測自己的計分程式 <code>eval/score.py</code> 從已經跑完的辨識輸出算出，'
           '沒跑完的模型與語言不計分。正式報告完成後數字可能微調，判讀也會補上。</div>')


def gallery_blocks(gal: dict) -> dict[str, str]:
    if not gal:
        return {"gallery": PENDING, "gallery_nav": "", "digest": PENDING, "gallery_counts": "", "gallery_strata": ""}
    nav = '<nav class="langnav" aria-label="語言">' + "".join(
        f'<a href="#lang-{l}">{LANG_LABEL[l]}<span>{len(g["cards"])} 段</span></a>' for l, g in gal.items()) + "</nav>"
    parts = []
    for l, g in gal.items():
        note = A.lang_caveat(l)
        if "breeze-asr-25" not in g["models"]:
            note += '<p class="meta caveat">這個語言在建置時沒有 Breeze-ASR-25 的完整結果，所以只列三個模型。</p>'
        parts.append(f'<h2 id="lang-{l}">{LANG_LABEL[l]}</h2>{note}<div class="clips">' + "".join(g["cards"]) + "</div>")
    digest = "".join(f'<details class="digest-lang"{" open" if i == 0 else ""}><summary>{LANG_LABEL[l]}：{len(g["digest"])} 句</summary>'
                     f'{A.lang_caveat(l)}<div class="digest">{"".join(g["digest"])}</div></details>' for i, (l, g) in enumerate(gal.items()))
    counts = "、".join(f"{LANG_LABEL[l]} {len(g['cards'])} 段（測試集共 {g['n']:,} 句）" for l, g in gal.items())
    strata = [s for s in G.DISPLAY_ORDER if any(s in g["counts"] for g in gal.values())]
    rows = [f'<tr><th scope="row">{G.stratum_label(s)}</th>' + "".join(
        f'<td class="num">{g["counts"].get(s, 0)}</td>' for g in gal.values()) + "</tr>" for s in strata]
    rows.append('<tr class="foot"><th scope="row">合計</th>' + "".join(f'<td class="num">{len(g["cards"])}</td>' for g in gal.values()) + "</tr>")
    return {"gallery": "".join(parts), "gallery_nav": nav, "digest": f'<div class="digest-wrap">{digest}</div>', "gallery_counts": counts,
            "gallery_strata": table(["層", *[LANG_LABEL[l] for l in gal]], rows)}


# --------------------------------------------------------------------------- letter
def letter_block(out: Path, media: bool) -> str:
    src = REPO / LETTER_PDF
    if not src.exists():
        return ""
    files = out / "files"
    files.mkdir(parents=True, exist_ok=True)
    dst = files / src.name
    shutil.copyfile(src, dst)
    if media or not (files / "adi-reply-p1.jpg").exists():
        subprocess.run(["pdftoppm", "-r", "120", "-jpeg", "-jpegopt", "quality=80", str(src), str(files / "adi-reply-p")], check=True)
        for p in sorted(files.glob("adi-reply-p-*.jpg")):
            p.rename(files / p.name.replace("adi-reply-p-", "adi-reply-p"))
    alts = ["數位產業署民意信箱案件回復第 1 頁，共 2 頁。內容為第一至第四點，文字摘要見本節表格。",
            "數位產業署民意信箱案件回復第 2 頁，共 2 頁。內容為第五至第八點，個人資料已塗黑，文字摘要見本節表格。"]
    imgs = "".join(
        f'<a class="sheet" href="files/adi-reply-p{i}.jpg"><img src="files/adi-reply-p{i}.jpg" alt="{alts[i - 1]}" loading="lazy" '
        f'decoding="async" width="992" height="1403"><span class="pg" aria-hidden="true">{i} / 2</span></a>'
        for i in (1, 2))
    kb = dst.stat().st_size / 1024
    return (f'<div class="letter-viewer"><p class="dl"><a class="btn" href="files/{src.name}" download>'
            f'<svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16"><path d="M8 2v8m-3.5-3.5L8 10l3.5-3.5M3 13h10" '
            f'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
            f'下載回復函 PDF（2 頁，{kb:,.0f} KB）</a></p>'
            f'<div class="letter">{imgs}</div></div>')


# --------------------------------------------------------------------------- illustrations
def illustration(out: Path, name: str, width: int, height: int, crop: bool = False) -> str:
    """Decorative AI-generated illustration from design/images, labelled as such. Empty if the file is absent."""
    src = REPO / "design" / "images" / f"{name}.webp"
    if not src.exists():
        return ""
    (out / "img").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out / "img" / src.name)
    return (f'<figure class="deco{" crop" if crop else ""}"><img src="img/{src.name}" alt="" width="{width}" height="{height}" '
            f'loading="lazy" decoding="async"><figcaption>AI 生成插圖，僅供裝飾，不是實測資料。</figcaption></figure>')


# --------------------------------------------------------------------------- page assembly
GRADES = {"確定": "g1", "強": "g2", "提示性": "g3", "提示": "g3", "未發現證據": "g4", "無法判定": "g5"}
GRADE_RE = "確定|強|提示性|提示|未發現證據|無法判定"


def chip(word: str) -> str:
    return f'<span class="grade {GRADES[word]}">{word}</span>'


def strip_tags(x: str) -> str:
    return re.sub(r"<[^>]+>", "", x).strip()


def timeline_html(tbl: str) -> str:
    """A 日期 / 事件 / 出處 table rendered as a vertical timeline. Cell contents are kept as they are."""
    rows = re.findall(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>", tbl, re.S)
    items = "".join(f'<li><time>{d}</time><div class="ev">{e}</div><div class="src">{s}</div></li>' for d, e, s in rows)
    return f'<ol class="timeline">{items}</ol>'


def postprocess(body: str, stem: str) -> str:
    # The verdict: five questions as rows with the evidence grade made visible.
    m = re.search(r'<div class="verdict">.*?</div>\s*(?=<ul>)', body, re.S) if stem == "index" else None
    if m:
        v = m.group(0)
        v = v.replace("<table>", '<table class="qa">', 1)
        v = re.sub(rf"<strong>({GRADE_RE})</strong>", lambda x: chip(x.group(1)), v)
        qa = re.search(r'<table class="qa">.*?</table>', v, re.S).group(0)
        v = v.replace(qa, re.sub(rf"：({GRADE_RE})(?=[。，])", lambda x: "：" + chip(x.group(1)), qa))
        v = v.replace("<ul>", '<ul class="answers">', 1)
        body = body.replace(m.group(0), v)
        body = body.replace(v + "<ul>", v + '<ul class="dossier">', 1)
    # Timeline table.
    body = re.sub(r"<table>\s*<thead>\s*<tr>\s*<th>日期</th>\s*<th>事件</th>\s*<th>出處</th>\s*</tr>\s*</thead>.*?</table>",
                  lambda x: timeline_html(x.group(0)), body, flags=re.S)
    # Every remaining table (except the per-utterance ones inside cards) scrolls inside its own frame.
    body = re.sub(r'(<table(?![^>]*class="(?:hyps|qa)")[^>]*>.*?</table>)', r'<div class="tbl">\1</div>', body, flags=re.S)
    # Section numbers: "1. 標題" / "6.3 標題" get their own span for typesetting; the text is unchanged.
    body = re.sub(r'(<h[23][^>]*>)(\d+(?:\.\d+)?\.?)\s', r'\1<span class="no">\2</span> ', body)
    return body


def toc(body: str, skip_first: bool) -> str:
    heads = re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)</h2>', body, re.S)
    if skip_first:
        heads = heads[1:]
    if len(heads) < 3:
        return ""
    items = "".join(f'<li><a href="#{i}">{strip_tags(t)}</a></li>' for i, t in heads)
    return f'<ol>{items}</ol>'


def render(stem: str, blocks: dict[str, str], built: str, interim: bool) -> str:
    title = next(t for s, _, t in PAGES if s == stem)
    text = (SITE / "content" / f"{stem}.md").read_text(encoding="utf-8")
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "attr_list", "md_in_html"])
    body = md.convert(text)

    def sub(m: re.Match) -> str:
        name = m.group(1)
        if name not in blocks:
            raise KeyError(f"{stem}.md uses unknown placeholder {{{{{name}}}}}")
        return blocks[name]

    for _ in range(3):  # sections inserted by a placeholder may carry placeholders of their own
        body = re.sub(r"<p>\{\{([a-z_0-9:]+)\}\}</p>", sub, body)
        body = re.sub(r"\{\{([a-z_0-9:]+)\}\}", sub, body)
    body = postprocess(body, stem)
    contents = toc(body, skip_first=(stem == "index")) if stem in ("index", "benchmark") else ""
    if contents and stem == "index":
        # Inline contents for narrow screens, right after the dossier list.
        body = re.sub(r'(<ul class="dossier">.*?</ul>)', lambda x: x.group(1) + f'<details class="toc-inline"><summary>本頁目錄</summary>{contents}</details>',
                      body, count=1, flags=re.S)
    side = f'<nav class="toc" aria-label="本頁目錄"><p class="toc-h">本頁目錄</p>{contents}</nav>' if contents else ""
    nav = "".join(f'<a href="{s}.html"{" aria-current=page" if s == stem else ""}>{label}</a>' for s, label, _ in PAGES)
    status = ""
    if interim:
        href = "#interim" if 'id="interim"' in body else "index.html#interim"
        status = f'<a class="status" href="{href}">期中結果</a>'
    desc = "數位發展部數位產業署 Taiwan Tongues ASR CE 語音辨識專案的獨立查核：程式來源、模型權重血緣、訓練資料、實測錯誤率與可試聽的辨識結果。"
    return (
        '<!doctype html><html lang="zh-Hant-TW"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        f"<title>{html.escape(title)}</title>\n"
        f'<meta name="description" content="{desc}">'
        f'<meta property="og:title" content="{html.escape(title)}"><meta property="og:description" content="{desc}">'
        '<meta property="og:type" content="article">\n'
        '<meta name="color-scheme" content="light dark">'
        '<meta name="theme-color" content="#faf8f3" media="(prefers-color-scheme: light)">'
        '<meta name="theme-color" content="#161513" media="(prefers-color-scheme: dark)">\n'
        '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 16 16%27%3E%3Crect width=%2716%27 height=%2716%27 rx=%273%27 fill=%27%239a3412%27/%3E%3Cpath d=%27M3 8h2M6 5v6M9 3v10M12 6v4%27 stroke=%27%23fff%27 stroke-width=%271.6%27 stroke-linecap=%27round%27/%3E%3C/svg%3E">\n'
        '<link rel="stylesheet" href="style.css">\n'
        '<script src="site.js" defer></script>\n</head>'
        f'<body class="page-{stem}">\n<a class="skip" href="#main">跳到本文</a>\n'
        f'<header class="masthead"><div class="mh"><a class="brand" href="index.html"><i aria-hidden="true"></i>{SITE_TITLE}</a>{status}'
        f'<nav class="sitenav" aria-label="網站">{nav}</nav></div></header>\n'
        f'<main id="main"><div class="layout{" has-toc" if side else ""}">{side}<article class="prose">{body}</article></div></main>\n'
        f'<footer class="foot"><p>建置時間 {built} · 原始碼與資料表：<a href="{REPO_URL}">GitHub</a> · '
        "本頁由腳本自動產生，實測數字以 <code>eval/results/</code> 為準</p></footer>\n</body></html>\n")


def optional_section(name: str) -> str:
    src = REPO / OPTIONAL_SECTIONS[name]
    sec = SITE / "content" / f"sec_{name}.md"
    if not src.exists() or not sec.exists():
        return PENDING
    out = markdown.markdown(sec.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "attr_list", "md_in_html"])
    # Evidence grades written as **強** etc. become the same chips as in the verdict block.
    return re.sub(rf"<strong>({GRADE_RE})</strong>", lambda x: chip(x.group(1)), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "eval" / "results")
    ap.add_argument("--out", type=Path, default=SITE / "dist")
    ap.add_argument("--no-media", action="store_true", help="do not (re)generate audio, spectrograms and letter images")
    ap.add_argument("--gallery-audio-only", action="store_true",
                    help="ship audio only for the gallery clips instead of every test clip (explorer rows get no play button)")
    a = ap.parse_args()

    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    sp = a.results / "summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"results": {}, "paired": {}, "by_origin": {}}
    lp = a.results / "leakage.json"
    leakage = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else None

    have_data = all(C.manifest_path(l, "test").exists() for l in C.LANGS)
    data, incomplete, train = {}, [], {}
    if have_data:
        data, incomplete = A.load(a.results, "test")
        train, _ = A.load(a.results, "trainsample")
    else:
        print("[warn] dataset manifests not found (set EVAL_DATA_DIR); gallery and explorer left empty", file=sys.stderr)
    gal = G.build(data)
    all_audio = not a.gallery_audio_only
    if not a.no_media:
        G.build_media(data, {l: g["picks"] for l, g in gal.items()}, out, all_audio)
    xp_index = A.write_explorer(data, out, all_audio)
    audio_note = ("每一句都有播放鈕。全部測試音檔都轉成了低位元率的 MP3，按下播放才會下載。" if all_audio else
                  "這一頁沒有附音檔。可以試聽的片段在[聽聽看](listen.html)。")

    interim = not (REPO / "eval" / "EVAL.md").exists() and bool(summary["results"])
    blocks = {
        "bench_main": bench_main(summary),
        "bench_chart": bench_chart(summary),
        "bench_paired": bench_paired(summary),
        "bench_bullets": bench_bullets(summary),
        "bench_full": bench_full(summary, leakage),
        "letter": letter_block(out, not a.no_media),
        "repo": REPO_URL,
        "hero": illustration(out, "hero", 1536, 768),
        "listen_hero": illustration(out, "listening", 1280, 640, crop=True),
        "lineage_art": illustration(out, "lineage", 1280, 640, crop=True),
        "prov_chart": prov_chart(),
        **gallery_blocks(gal),
        "bench_detail": A.detail_html(data, train, summary) if data else PENDING,
        "incomplete_note": INTERIM * interim + A.incomplete_note(incomplete),
        "audio_note": audio_note,
        "xp_lang_options": "".join(f'<option value="{l}">{v["label"]}（{v["n"]:,} 句）</option>' for l, v in xp_index.items()),
        "noscript_downloads": "、".join(f'<a href="data/{l}.csv">{v["label"]} CSV</a>' for l, v in xp_index.items()),
        **spend_blocks(),
        **lineage_blocks(),
        **{f"section:{k}": optional_section(k) for k in OPTIONAL_SECTIONS},
        **F.bench_reading(a.results, data),
        **F.training_data(REPO),
        **F.stream_counts(REPO),
    }
    built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    for stem, _, _ in PAGES:
        (out / f"{stem}.html").write_text(render(stem, blocks, built, interim), encoding="utf-8")
    for f in ("style.css", "explorer.js", "site.js"):
        shutil.copyfile(SITE / "static" / f, out / f)
    (out / "gallery.json").write_text(json.dumps(
        {l: {"n_test": g["n"], "models": g["models"], "seed": f"{C.SEED}-{l}", "picks": g["picks"]} for l, g in gal.items()},
        ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"built {out} ({size / 1e6:.1f} MB, {sum(1 for f in out.rglob('*') if f.is_file())} files)")


if __name__ == "__main__":
    main()
