# 版本與機關說法

`data.json` 是逐筆對照文獻後手工編輯的摘要。events 依日期排序，事件間距不代表經過時間。date、可選的 end 是 ISO 日期。category 是主題，title 是短標，detail 是查核摘要，source 為文件或短版提交碼，type 為 record（實心圓，版本紀錄）或 reply（空心菱形，回函說法）。

| 事件 | 查核來源 |
|---|---|
| v1.0 上傳 | `codex-lineage/CODEX_LINEAGE.md` §1、`codex-script-vs-model/results/trees.tsv` 的 commit、taipei。 |
| 程式首次上傳、TRAIL、舊資料卡與模型卡、改授權 | `research/PROVENANCE.md` 的 git 歷史、模型卡和資料集卡，逐筆對照 source 中的短碼。 |
| Breeze-ASR-26 公開 | `forensics/LINEAGE.md` §4 及 PROVENANCE.md 的 Breeze 兩版比較表。58 天為兩個日曆日之差。 |
| 下架、重新上架 | `research/ADI_REPLY.md`「下架與重新上架」與 `research/PROVENANCE.md` 國語資料庫變更表。回函說 12/3、12/5，提交紀錄另見 12/4 和 12/5–6。 |
| 回函及分包 | `research/ADI_REPLY.md` 的發文日、字號、ASR 子項、交付項目。 |

更新後執行 `python -B design/build.py`。兩種日期分列，不能用提交時間推定首次開放或停止下載的時間。回函的「至少 500 個場域」屬要求，不能寫成實際完成數。
