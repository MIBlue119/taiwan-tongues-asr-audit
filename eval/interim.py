"""Score whatever hypothesis files exist so far and write results/INTERIM.md.

Interim numbers only: a cell is marked partial until its row count reaches the size of the
test split. Uses the same normalisation and scoring code as score.py.
Usage: python interim.py   (run from eval/, inside the eval environment)
"""
import datetime
import glob
import json
import os

import common as C
import score as S

FULL = {"zhtw": 1267, "hokkien": 302, "hakka": 50, "en": 267}
LANG_NAME = {"zhtw": "國語", "hokkien": "台語", "hakka": "客語", "en": "英語"}


def main():
    cells = {}
    for f in sorted(glob.glob("results/hyp/common/test/*.jsonl")):
        model, lang = os.path.basename(f)[:-6].rsplit(".", 1)
        rows = [json.loads(x) for x in open(f, encoding="utf8") if x.strip()]
        if rows:
            cells[(lang, model)] = (rows, S.score_file(rows, lang))
    now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z")
    out = [
        "# 期中結果（評估仍在進行）",
        "",
        f"產生時間：{now}。由 `eval/interim.py` 從 `results/hyp/common/test/` 現有的辨識輸出計算，",
        "正規化與計分程式和正式報告相同。**標示「未完成」的格子只涵蓋已跑完的句子，數字還會變動；",
        "正式結果以 `EVAL.md` 與 `results/summary.md` 為準。**",
        "",
        "指標：國語、台語、客語為 CER（字元錯誤率）；英語為 WER（詞錯誤率），括號內為 CER。",
        "方括號為 bootstrap 95% 信賴區間。「>100%」是單句錯誤率超過 100% 的句數，通常是幻覺輸出。",
        "",
        "| 語言 | 模型 | 已完成／全部 | 錯誤率 | 95% CI | 完全正確 | 空輸出 | >100% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lang in FULL:
        for (l, model), (rows, s) in sorted(cells.items()):
            if l != lang:
                continue
            key = "wer" if lang in C.WER_LANGS else "common"
            r = s[key]
            val = f"{100 * r['cer']:.1f}%"
            if lang in C.WER_LANGS:
                val += f"（CER {100 * s['common']['cer']:.1f}%）"
            done = f"{len(rows)}／{FULL[lang]}" + ("" if len(rows) >= FULL[lang] else " 未完成")
            out.append(
                f"| {LANG_NAME[lang]} | {model} | {done} | {val} | "
                f"[{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}] | {r['n_exact']} | "
                f"{r['n_empty_hyp']} | {r['n_cer_gt_100']} |"
            )
    out += [
        "",
        "## 判讀前請先看",
        "",
        "- 台語參考文字是台語漢字（括號內的羅馬字在正規化時移除）；沒有針對台語漢字訓練的模型會輸出華語文字，CER 因此偏高。",
        "- 客語測試集只有 50 句，全部是 TTS 合成語音，而且參考文字是華語句子。",
        "- 各模型可能都訓練過 Common Voice，排名需搭配資料外洩檢查一起看。",
        "- 所有模型在此設定下都以 `zh` 語言標記解碼（英語為 `en`），細節見 `EVAL.md`。",
        "",
    ]
    open("results/INTERIM.md", "w", encoding="utf8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
