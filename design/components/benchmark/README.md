# 四語辨識實測

開啟 index.html 可直接看圖。只比較示範測試集與 common 解碼設定。分數以比例儲存，輸出才乘 100，插入過多時可大於 1。

| data.json 欄位 | 正式來源 |
|---|---|
| `source, seed, nBoot` | `eval/results/summary.json` 的檔名、seed、n_boot。尚無總表時 source 為 hyp/common/test，使用 `eval/common.py` SEED 與 `eval/score.py` N_BOOT。 |
| `panels[].lang, label, origin, metric` | `eval/common.py` DATASETS 的鍵、label、origin。英語 en 用 WER，其餘用 CER。tts_synthetic 觸發客語小樣本警示。 |
| `panels[].expected` | `eval/results/leakage.json` 各語言的 n_test。用來檢查 n_files，另以 n_utt 顯示實際評分句數。 |
| `cells[].model, label` | `eval/common.py` MODELS 的鍵與 label 最末段。圖中將 taiwan-tongues-v1.0 縮寫成「數產署 v1.0」，表格保留原名。 |
| `cells[].rate, ci95, n` | `summary.json → results["test/common"][model][lang][metricKey]` 的 cer、ci95、n_utt。metricKey 在英語是 wer，其餘是 common。英語的 wer 物件仍用 cer 作鍵名。 |
| `cells[].placeholder` | 缺檔、句數不足或無該指標時為 true，同格 rate、ci95、n 都是 null，不繪製資料點。完整記錄省略此欄。 |

## 更新

在專案根目錄執行以下指令，正式結果優先。

```sh
python -B design/refresh.py benchmark
python -B design/build.py
```

尚無 summary.json 時，可用安裝過 eval 相依套件的 Python，設定 EVAL_DATA_DIR 後加 `--from-hyp`。本次期中快照直接使用 `eval/results/hyp/common/test/{model}.{lang}.jsonl` 的 id、ref、hyp。去除重複 id，與四份 test.manifest.jsonl 核對 id 和參考文字，呼叫專案的 normalize_common 或 english_words 及 score_pairs。重抽 10,000 次，種子 20261219。未使用 INTERIM.md 裡尚未跑完的百分比。結果更新後重新產生 HTML，勿手改點位或把期中值拼進正式表。

請保留各語言獨立刻度、台語漢字限制、客語合成警示與主要設定名稱。若要判讀兩個模型是否有差異，請用站內成對重抽結果。
