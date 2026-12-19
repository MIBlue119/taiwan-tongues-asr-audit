"""Numbers for the two interpretive sections (benchmark reading, training data).

Every value that appears in content/sec_benchmark_reading.md and content/sec_training_data.md
comes from here, and every value here is read from a result file in the repository:

  eval/results/summary.json, leakage.json, verification.json, expected_claim.txt,
  eval/results/langswitch_diagnosis.taiwan-tongues-v1.0.zhtw.test.json,
  the test manifests (speaker ids),
  training-data-inference/results/{mia_summary,behaviour_summary,prefix_probe,timestamp_probe,
  weights_summary,label_lengths,extent_calibration}.json,
  research/scripts/similarity_results.txt.

Formatting follows the source reports (percentages with two decimals, AUC with three).
If a file is missing the corresponding placeholders are simply absent and the build fails
loudly on the unknown placeholder, rather than printing a stale number.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import analysis as A
import common as C  # eval/common.py

SUBJECT = A.SUBJECT
BASE = A.BASELINE
CN_DIGIT = "零一二三四五六七八九十"


def p2(x: float) -> str:
    return f"{100 * x:.2f}"


def ci2(c) -> str:
    return f"[{100 * c[0]:.2f}, {100 * c[1]:.2f}]"


def d2(x: float) -> str:
    return f"{100 * x:+.2f}"


def dci2(c) -> str:
    return f"[{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]"


def a3(x: float) -> str:
    return f"{x:.3f}"


def pc1(x: float) -> str:
    """Share as a percentage with at most one decimal and no trailing zero (0.06 -> 6, 0.027 -> 2.7)."""
    s = f"{100 * x:.1f}"
    return s[:-2] if s.endswith(".0") else s


def n(x: int) -> str:
    return f"{x:,}"


def name(m: str) -> str:
    return A.short(m)


def table(head: list[str], rows: list[list[str]], num_from: int = 1, cls: str = "") -> str:
    th = "".join(f'<th scope="col"{" class=num" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(
        (f'<th scope="row">{c}</th>' if i == 0 else f'<td{" class=num" if i >= num_from else ""}>{c}</td>')
        for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<table{f" class={cls!r}" if cls else ""}><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'.replace("'", '"')


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- benchmark reading
LS_VARIANTS = [  # key in langswitch_diagnosis summary -> label (wording from eval/EVAL.md)
    ("rerun_headline", "重跑一次主要設定"),
    ("direct_ct2_manual_prompt", "繞過 faster-whisper，直接呼叫 CTranslate2，手動給定 prompt"),
    ("ct2_float32", "同一個模型檔改用 float32 計算"),
    ("no_timestamps", "prompt 不含時間戳"),
    ("greedy", "greedy 解碼（beam 1）"),
    ("auto_language", "不指定語言，讓模型自己偵測"),
    ("upstream_evaluate_asr", "數產署 <code>evaluate_asr.py</code> 的設定（VAD、temperature 回退）"),
    ("upstream_api_file_asr", "數產署 <code>api/file_asr.py</code> 的設定"),
    ("other:taiwan-tongues-pretrained-v1.0", "<code>pretrained-v1.0</code> 檢查點轉成 CTranslate2"),
    ("hf_checkpoint", "<code>pretrained-v1.0</code> 檢查點用 transformers 解碼（beam 5、語言 zh）"),
    ("other:whisper-large-v2", "whisper-large-v2，主要設定"),
]


def expectations(path: Path) -> dict:
    """Pre-registered expectations, parsed from the evaluator's own file (eval/results/expected_claim.txt)."""
    t = path.read_text(encoding="utf-8")
    when = re.search(r"written (\d{4}-\d\d-\d\d \d\d:\d\d)", t).group(1)
    zh = re.search(r"zhtw.*?expect: all four models between (\d+)% and (\d+)% CER; ministry <= whisper-large-v2", t, re.S)
    hk = re.search(r"hakka.*?expect: ministry model below (\d+)% CER, whisper-large-v2 above (\d+)%", t, re.S)
    return {"when": when, "zh_lo": int(zh.group(1)), "zh_hi": int(zh.group(2)),
            "hak_max": int(hk.group(1)), "hak_base_min": int(hk.group(2))}


def verdict(parts: list[bool]) -> str:
    return "對" if all(parts) else ("錯" if not any(parts) else "一半對")


def rank(res: dict, lang: str, k: str = "common") -> list[str]:
    return sorted((m for m in C.MODEL_KEYS if lang in res.get(m, {})), key=lambda m: res[m][lang][k]["cer"])


def bench_reading(results: Path, data: dict) -> dict[str, str]:
    s = load(results / "summary.json")
    if not s or not s.get("results"):
        return {}
    R, Rup, Rtr = s["results"]["test/common"], s["results"].get("test/upstream", {}), s["results"].get("trainsample/common", {})
    P = s["paired"]["test/common"]
    b = {}
    zs, zb = R[SUBJECT]["zhtw"], R[BASE]["zhtw"]
    pz = P[BASE]["zhtw"]
    b |= {"r_zh_subj": p2(zs["common"]["cer"]), "r_zh_base": p2(zb["common"]["cer"]),
          "r_zh_diff": d2(pz["diff"]), "r_zh_diff_ci": dci2(pz["ci95"]), "r_zh_n": n(zs["common"]["n_utt"])}
    # Same comparison under the ministry's own post-processing and the ministry's own decode settings.
    rows = [["本報告的解碼設定與正規化（主要結果）", p2(zs["common"]["cer"]), p2(zb["common"]["cer"])],
            ["數產署 API 的後處理規則計分", p2(zs["ministry"]["cer"]), p2(zb["ministry"]["cer"])]]
    if Rup:
        rows.append(["數產署 <code>evaluate_asr.py</code> 的解碼設定（VAD、temperature 回退）",
                     p2(Rup[SUBJECT]["zhtw"]["common"]["cer"]), p2(Rup[BASE]["zhtw"]["common"]["cer"])])
    b["r_zh_robust"] = table(["條件（國語 CER，%）", "數產署模型", name(BASE)], rows)
    b["r_zh_same_rank"] = ("三種條件下排名都相同。" if all(float(r[1]) > float(r[2]) for r in rows) or all(float(r[1]) < float(r[2]) for r in rows)
                           else "三種條件下的排名並不一致。")
    # Language switches.
    ls_n, ls_e, ed = zs["n_lang_switch"], zs["lang_switch_edits"], zs["common"]["edits"]
    ex = zs["excl_lang_switch"]
    b |= {"r_ls_n": n(ls_n), "r_ls_edits": n(ls_e), "r_zh_edits": n(ed), "r_ls_excl": p2(ex["cer"]), "r_ls_excl_ci": ci2(ex["ci95"]),
          "r_ls_gap": f"{round(100 * (ex['cer'] - zb['common']['cer'])):d}",
          "r_ls_base_n": n(zb["n_lang_switch"])}
    dp = results / f"langswitch_diagnosis.{SUBJECT}.zhtw.test.json"
    dg = load(dp)
    if dg:
        sw, ct = dg["summary"]["switch"], dg["summary"]["control"]
        nsw, nct = sw["n"], ct["n"]
        rows = []
        for key, label in LS_VARIANTS:
            if key in sw["n_switch_by_variant"]:
                rows.append([label, f'{sw["n_switch_by_variant"][key]} / {nsw}', f'{ct["n_switch_by_variant"].get(key, "–")} / {nct}'])
        b["r_ls_table"] = table(["檢查", "切換句中仍輸出非漢字的句數", "對照句中輸出非漢字的句數"], rows)
        clips = [c for c in dg["clips"] if c["group"] == "switch"]
        b["r_ls_ex_ref"] = html.escape(clips[0]["ref"])
        b["r_ls_ex_hyp"] = html.escape(clips[0]["headline_hyp"])
        b["r_ls_prompt"] = ", ".join(str(i) for i in dg["faster_whisper_prompt_ids"])
        b["r_ls_pzh"] = f'{sw["mean_p_zh"]:.4f}'
        b["r_ls_pen"] = f'{sw["mean_p_en"]:.4f}'
        b["r_ls_auto_zh"] = n(sum(c.get("auto_detected_language") == "zh" for c in clips))
        b["r_ls_nsw"] = n(nsw)
        b["r_ls_nct"] = n(nct)
        v = sw["n_switch_by_variant"]
        b["r_ls_up"] = n(v["upstream_evaluate_asr"])
        b["r_ls_up_saved"] = n(nsw - v["upstream_evaluate_asr"])
        b["r_ls_hf"] = n(v["hf_checkpoint"])
        b["r_ls_whisper"] = n(v["other:whisper-large-v2"])
        b["r_ls_rerun_same"] = n(dg["summary"]["switch"]["n_identical_to_headline"]["rerun_headline"])
        b["r_ls_speakers"] = n(sw["n_speakers"])
        spk = {}
        for c in clips:
            spk[c["speaker"]] = spk.get(c["speaker"], 0) + 1
        top, top_n = max(spk.items(), key=lambda kv: kv[1])
        b["r_ls_top_n"] = n(top_n)
        man = C.manifest_path("zhtw", "test")
        if man.exists():
            tot = sum(1 for line in open(man, encoding="utf-8") if json.loads(line).get("client_id", "").startswith(top))
            b["r_ls_top_tot"] = f"在自己的 {n(tot)} 句測試句裡佔了 {n(top_n)} 句"
        else:
            b["r_ls_top_tot"] = f"佔了 {n(top_n)} 句"
    if Rup:
        b["r_ls_up_full"] = n(Rup[SUBJECT]["zhtw"]["n_lang_switch"])
    # Other models' switches, each in its own language.
    others = []
    for m in C.MODEL_KEYS:
        if m == SUBJECT:
            continue
        best = max(((l, R[m][l]["n_lang_switch"]) for l in C.LANGS if l in R[m]), key=lambda x: x[1])
        if best[1]:
            what = "輸出中文" if best[0] in C.WER_LANGS else "輸出不含漢字"
            others.append(f"{name(m)} 在{C.DATASETS[best[0]]['label']}有 {n(best[1])} 句{what}")
    b["r_ls_others"] = "，".join(others)
    # Hokkien.
    hk = {m: R[m]["hokkien"]["common"]["cer"] for m in C.MODEL_KEYS if "hokkien" in R[m]}
    b["r_hok_min"] = f"{int(100 * min(hk.values()))}"
    b["r_hok_n100"] = n(sum(v > 1 for v in hk.values()))
    best = min(hk, key=hk.get)
    b["r_hok_best"] = name(best)
    b["r_hok_best_v"] = p2(hk[best])
    if data.get("hokkien"):
        rows_ = data["hokkien"]["rows"]
        b["r_hok_avg"] = f'{sum(len(r["rtok"]) for r in rows_) / len(rows_):.1f}'
    # Hakka.
    ha = {m: R[m]["hakka"]["common"]["cer"] for m in C.MODEL_KEYS if "hakka" in R[m]}
    oth = [v for m, v in ha.items() if m != SUBJECT]
    ph = P[BASE]["hakka"]
    b |= {"r_hak_subj": p2(ha[SUBJECT]), "r_hak_lo": f"{int(100 * min(oth))}", "r_hak_hi": f"{int(100 * max(oth))}",
          "r_hak_n": n(R[SUBJECT]["hakka"]["common"]["n_utt"]), "r_hak_diff": d2(ph["diff"]), "r_hak_diff_ci": dci2(ph["ci95"])}
    if Rtr:
        b |= {"r_hak_tr_subj": p2(Rtr[SUBJECT]["hakka"]["common"]["cer"]), "r_hak_tr_base": p2(Rtr[BASE]["hakka"]["common"]["cer"]),
              "r_hak_tr_n": n(Rtr[SUBJECT]["hakka"]["common"]["n_utt"])}
    # English.
    en = {m: R[m]["en"]["wer"]["cer"] for m in C.MODEL_KEYS if "en" in R[m]}
    pe = P[BASE]["en"]
    best_en = min(en, key=en.get)
    b |= {"r_en_subj": p2(en[SUBJECT]), "r_en_base": p2(en[BASE]), "r_en_diff": d2(pe["diff"]), "r_en_diff_ci": dci2(pe["ci95"]),
          "r_en_best": name(best_en), "r_en_best_v": p2(en[best_en]),
          "r_en_b26": p2(en["breeze-asr-26"]), "r_en_b26_ls": n(R["breeze-asr-26"]["en"]["n_lang_switch"])}
    if Rup:
        b |= {"r_en_up_subj": p2(Rup[SUBJECT]["en"]["wer"]["cer"]), "r_en_up_base": p2(Rup[BASE]["en"]["wer"]["cer"]),
              "r_en_up_base_ls": n(Rup[BASE]["en"]["n_lang_switch"])}
    # Breeze-ASR-26: temperature fallback and backend.
    if Rup:
        b |= {"r_b26_zh": p2(R["breeze-asr-26"]["zhtw"]["common"]["cer"]), "r_b26_zh_up": p2(Rup["breeze-asr-26"]["zhtw"]["common"]["cer"]),
              "r_subj_zh_up": p2(Rup[SUBJECT]["zhtw"]["common"]["cer"])}
        same = all(rank(R, l).index(SUBJECT) == rank(Rup, l).index(SUBJECT) for l in C.HAN_LANGS)
        b["r_up_rank"] = ("數產署模型在國語、台語、客語的名次都不變。" if same
                          else "數產署模型在部分語言的名次因此改變，見實測數據頁。")
    ver = load(results / "verification.json")
    if ver:
        ag = ver["agreement_common_vs_hf-matched"]
        runaway = {k: v.get("n_runaway_hf-matched", 0) for k, v in ag.items()}
        b["r_hf_runaway"] = n(sum(runaway.values()))
        b["r_hf_runaway_b26"] = n(sum(v for k, v in runaway.items() if "/breeze-asr-26/" in k))
        b["r_hf_runaway_ct2"] = n(sum(v.get("n_runaway_common", 0) for v in ag.values()))
        z = ag.get("test/breeze-asr-26/zhtw")
        if z:
            b["r_hf_b26_zh"] = f'{100 * z["err_hf-matched"]:.0f}'
            b["r_hf_n"] = n(z["n_compared"])
    # Leakage, as in eval/EVAL.md.
    lk = load(results / "leakage.json")
    if lk:
        rows = []
        for l in C.LANGS:
            d = lk.get(l)
            if not d:
                continue
            sent = f'{n(d["test_utts_sentence_in_train_exact"])} / {n(d["n_test"])}'
            if d["test_utts_sentence_in_train_normalised"] != d["test_utts_sentence_in_train_exact"]:
                sent += f'（正規化後 {n(d["test_utts_sentence_in_train_normalised"])}）'
            if "test_speakers" in d:
                spk = (f'{n(d["test_speakers_also_in_train"])} / {n(d["test_speakers"])} 位，涵蓋 {n(d["test_utts_speaker_in_train"])} 句'
                       if d["test_speakers_also_in_train"] else f'0 / {n(d["test_speakers"])} 位')
            else:
                spk = "沒有說話人欄位，全部是同一套合成語音"
            rows.append([C.DATASETS[l]["label"], f'{n(d["test_clips_also_in_train"])} / {n(d["n_test"])}', sent, spk])
        b["r_leak_table"] = table(["語言", "測試音檔也在訓練集", "測試句文字也在訓練集", "測試句的說話人也在訓練集"], rows)
        z = lk["zhtw"]
        b |= {"leak_zh_sent": n(z["test_utts_sentence_in_train_exact"]), "leak_zh_n": n(z["n_test"]),
              "leak_zh_spk": n(z["test_speakers_also_in_train"]), "leak_zh_spk_n": n(z["test_speakers"])}
    b["r_leak_zh_reading"] = ("如果數產署模型看過這些資料，它的國語分數應該更好。實際上它比沒有微調的 whisper-large-v2 差，所以洩漏解釋不了國語的結果。"
                              if zs["common"]["cer"] > zb["common"]["cer"] else "")
    # Pre-registered expectations.
    ep = results / "expected_claim.txt"
    if ep.exists():
        e = expectations(ep)
        zh_all = [R[m]["zhtw"]["common"]["cer"] for m in C.MODEL_KEYS if "zhtw" in R[m]]
        v_zh = verdict([all(e["zh_lo"] / 100 <= x <= e["zh_hi"] / 100 for x in zh_all), zs["common"]["cer"] <= zb["common"]["cer"]])
        v_hk = verdict([ha[SUBJECT] < e["hak_max"] / 100, ha[BASE] > e["hak_base_min"] / 100])
        rows = [[f'國語：四個模型都在 {e["zh_lo"]}% 到 {e["zh_hi"]}%，數產署模型不比 whisper-large-v2 差',
                 f'{v_zh}。數產署模型 {p2(zs["common"]["cer"])}%，比 whisper-large-v2 高 {100 * pz["diff"]:.2f} 個百分點'],
                [f'客語：數產署模型低於 {e["hak_max"]}%，whisper-large-v2 高於 {e["hak_base_min"]}%',
                 f'{v_hk}。whisper-large-v2 {p2(ha[BASE])}%，數產署模型 {p2(ha[SUBJECT])}%，比預期差']]
        b["r_expect_table"] = table(["事前的預期", "結果"], rows, num_from=9)
        b["r_expect_when"] = e["when"]
    return b


# --------------------------------------------------------------------------- training data (section 7.2)
GRADES = {"確定": "g1", "強": "g2", "提示性": "g3", "提示": "g3", "未發現證據": "g4", "無法判定": "g5"}


def chip(w: str) -> str:
    return f'<span class="grade {GRADES[w]}">{w}</span>'


def lang_name(l: str) -> str:
    return C.DATASETS[l]["label"] if l in C.DATASETS else l


def training_data(repo: Path) -> dict[str, str]:
    r = repo / "training-data-inference" / "results"
    mia, beh, pre, ts, w = (load(r / f) for f in ("mia_summary.json", "behaviour_summary.json", "prefix_probe.json",
                                                  "timestamp_probe.json", "weights_summary.json"))
    if not (mia and beh and pre and ts and w):
        return {}
    b = {}
    key = "cal::ministry-large-v2"

    def auc_row(label, e, k=key, prompt=None):
        a = e[k]
        verdict_ = "沒有證據" if a["ci95"][0] <= 0.5 <= a["ci95"][1] else ("高於 0.5" if a["ci95"][0] > 0.5 else "低於 0.5")
        return [label, f'<code class="tok">&lt;|{prompt or e["prompt"]}|&gt;</code>', f'{n(a["n_train"])} / {n(a["n_test"])}',
                a3(a["auc"]), f'{a3(a["ci95"][0])} 到 {a3(a["ci95"][1])}', verdict_]

    rows = []
    for e in mia["main"]:
        rows.append(auc_row(f'{lang_name(e["lang"])}：訓練集對測試集', e))
    for e in mia["outside"]:
        l = e["lang"].replace("_other", "")
        rows.append(auc_row(f'{lang_name(l)}：訓練集對資料集外（Common Voice 22 的 other）', e))
    fmt = {"hakka_norm": "客語，參考文字去標點", "en_norm": "英語，小寫、去標點"}
    for e in mia["normalised_text"]:
        rows.append(auc_row(f'{fmt.get(e["lang"], e["lang"])}：訓練集對測試集（事後分析）', e))
    pc = [e for e in mia["positive_control"] if e["control"].startswith("train-vs-test design, POSITIVE")][0]
    nc = [e for e in mia["positive_control"] if e["control"].startswith("train-vs-test design, NEGATIVE")][0]
    rows.append(auc_row("正對照：whisper-small 用國語訓練樣本的一半訓練一輪，成員對測試集", pc, "cal::small-ep1-small"))
    rows.append(auc_row("負對照：同一個 whisper-small，沒進訓練的一半對測試集", nc, "cal::small-ep1-small"))
    b["t_mia_table"] = table(["比較", "提示", "N（訓練集 / 對照組）", "AUC", "95% 區間", "判讀"], rows, num_from=3)
    main = {e["lang"] + ("" if e["prompt"] == "zh" else "_" + e["prompt"]): e[key] for e in mia["main"]}
    allauc = [e[key] for grp in ("main", "outside", "normalised_text") for e in mia[grp]]
    b["t_auc_lo"], b["t_auc_hi"] = a3(min(a["auc"] for a in allauc)), a3(max(a["auc"] for a in allauc))
    b["t_all_contain"] = ("每一組的區間都包含 0.5。" if all(a["ci95"][0] <= 0.5 <= a["ci95"][1] for a in allauc)
                          else "並非每一組的區間都包含 0.5，見下表。")
    pa = pc["cal::small-ep1-small"]
    b |= {"t_pc": a3(pa["auc"]), "t_pc_ci": f'{a3(pa["ci95"][0])} 到 {a3(pa["ci95"][1])}',
          "t_nc": a3(nc["cal::small-ep1-small"]["auc"]),
          "t_zh_ci": f'{a3(main["zhtw"]["ci95"][0])} 到 {a3(main["zhtw"]["ci95"][1])}'}
    b["t_pc_above"] = ("整段高於" if pa["ci95"][0] > main["zhtw"]["ci95"][1] else "沒有整段高於")
    # Behaviour.
    hk_tr = beh["demo_hakka_train"]["ministry"]["zh"]
    b |= {"t_hak_tr_cer": f'{hk_tr["cer_mean"]:.2f}', "t_hak_tr_n": n(hk_tr["n"]),
          "t_hak_tr_exact": "沒有一句" if hk_tr["exact_match"] == 0 else f'{round(hk_tr["exact_match"] * hk_tr["n"])} 句',
          "t_hak_te_cer": f'{beh["demo_hakka_test"]["ministry"]["zh"]["cer_mean"]:.2f}',
          "t_hak_te_cer_base": f'{beh["demo_hakka_test"]["large-v2"]["zh"]["cer_mean"]:.2f}'}
    hd = beh["hakkadict_natural"]
    b |= {"t_hd_n": n(hd["ministry"]["n"]), "t_hd_m": pc1(hd["ministry"]["zh"]["exact_match"]), "t_hd_b": pc1(hd["large-v2"]["zh"]["exact_match"])}
    zt = beh["demo_zhtw_test"]
    b |= {"t_zh_n": n(zt["ministry"]["zh"]["n"]),
          "t_zh_punct_m": pc1(zt["ministry"]["zh"]["has_zh_punct"]), "t_zh_punct_b": pc1(zt["large-v2"]["zh"]["has_zh_punct"]),
          "t_zh_digit_m": pc1(zt["ministry"]["zh"]["has_arabic_digit"]), "t_zh_digit_b": pc1(zt["large-v2"]["zh"]["has_arabic_digit"])}
    et = beh["demo_en_test"]
    nen = et["ministry"]["n"]
    b |= {"t_en_n": n(nen), "t_en_zh": n(et["ministry"]["lang_top"].get("zh", 0)),
          "t_en_upper_m": n(round(et["ministry"]["en"]["has_uppercase"] * et["ministry"]["en"]["n"])),
          "t_en_upper_b": n(round(et["large-v2"]["en"]["has_uppercase"] * et["large-v2"]["en"]["n"])),
          "t_en_zhcer_m": a3(et["ministry"]["zh"]["cer_mean"]), "t_en_zhcer_b": a3(et["large-v2"]["zh"]["cer_mean"])}
    pm = pre["ministry"]
    nots = [pm[l]["p_notimestamps"]["mean"] for l in C.LANGS if l in pm]
    t0 = [pm[l]["p_ts_0.00"]["mean"] for l in C.LANGS if l in pm]
    b |= {"t_nots_lo": f"{min(nots):.2f}", "t_nots_hi": f"{max(nots):.2f}", "t_ts0_lo": f"{min(t0):.2f}", "t_ts0_hi": f"{max(t0):.2f}",
          "t_nots_tenths": CN_DIGIT[round(10 * sum(nots) / len(nots))], "t_ts_tenths": CN_DIGIT[10 - round(10 * sum(nots) / len(nots))],
          "t_en_pzh": f'{pm["en"]["p_zh"]["mean"]:.3f}' if "en" in pm else "–"}
    tm = {k: v for k, v in ts["ministry"].items() if k.startswith("concat_zhtw_k")}
    b["t_ts_n"] = n(sum(v["n_clips"] for v in tm.values()))
    b["t_ts_one"] = pc1(min(v["share_exactly_one_segment"] for v in tm.values()))
    pos = w["models"]["ministry"]["positions"]
    rows_total = len(pos["rel_delta_by_row"])
    b |= {"t_pos_total": n(rows_total), "t_pos_changed": n(rows_total - pos["rows_bit_identical"])}
    ll = load(r / "label_lengths.json")
    if ll:
        mx = max(v["max"] for v in ll.values() if isinstance(v, dict) and "max" in v)
        b |= {"t_label_max": n(mx), "t_label_next": n(mx + 1)}
    ctl = w["models"].get("thomas_nan_tw_only_char", {}).get("positions")
    if ctl:
        b["t_pos_ctl"] = n(ctl["last_changed_row"] + 1)
    cal = load(r / "extent_calibration.json")
    if cal:
        ch = [m.get("position_rows_changed") for m in cal["models"].values() if m.get("position_rows_changed") is not None]
        b |= {"t_cal_n": n(len(cal["models"])), "t_cal_pos_max": n(max(ch))}
    return b


def stream_counts(repo: Path) -> dict[str, str]:
    """Count the streaming-module files in research/scripts/similarity_results.txt."""
    p = repo / "research" / "scripts" / "similarity_results.txt"
    if not p.exists():
        return {}
    t = p.read_text(encoding="utf-8")
    named = re.search(r"## api/stt_streaming/src/\*\* vs VoiceStreamAI.*?\n(.*?)\n## ", t, re.S).group(1)
    files = re.findall(r"^# (\S+)\n(.*?)$", named, re.M)
    unnamed = re.search(r"## 無同名上游檔者.*?\n(.*?)\n## ", t, re.S).group(1)
    extra = re.findall(r"^# (api/stt_streaming/\S+)", unnamed, re.M)
    same = sum("ratio=1.000" in line for _, line in files)
    return {"stream_named": n(len(files)), "stream_identical": n(same), "stream_extra": n(len(extra)),
            "stream_total": n(len(files) + len(extra))}
