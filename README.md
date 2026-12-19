# Taiwan Tongues ASR CE 模型與程式碼稽核

這個 repo 檢驗數位發展部數位產業署開源的語音辨識專案 [`adi-gov-tw/Taiwan-Tongues-ASR-CE`](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE)：它的程式碼有多少來自別人、模型權重是不是沿用別人已公開的模型、公開的訓練腳本跑不跑得出這個模型，以及它在國語、台語、客語、英語上的辨識率和原版 Whisper、聯發科 Breeze ASR 相比如何。

依數產署 115 年 12 月 18 日的書面回復，這個專案是「114 年數位產業跨域軟體基盤系統建置案」中的「語音轉文字（ASR）服務」，分包金額 3,000 萬元，由台灣大哥大系統整合分公司辦理；交付項目是四語辨識模型與至少 500 個場域的導入，不包含語音資料集。

每一項檢驗都有腳本與輸出，任何人都可以重跑。

**報告網站：** <https://taiwan-tongues-asr-audit.pages.dev>（可試聽音檔、看頻譜圖、逐句比較各模型的辨識結果）

> 這是同一作者 [Taiwan-Tongues 與 Common Voice 來源查核](https://github.com/MIBlue119/taiwan-tongues-cv-audit) 的後續。

## 結論

| 問題 | 結果 | 證據強度 |
|---|---|---|
| 模型是不是原封不動的 OpenAI Whisper large-v2？ | 不是。1,259 個權重張量只有 1 個相同（固定的位置編碼），確實訓練過 | 確定 |
| Hugging Face 上兩個模型 repo 是不同模型嗎？ | 不是。`pretrained-v1.0` 與 `v1.0` 是同一組權重的兩種格式，國、台、客、英共用一個模型 | 確定 |
| 模型是否沿用別人已公開的模型（含聯發科 Breeze、陽明交大語音 AI 研究中心、社群的台語／客語／國語模型）？ | 沒有發現證據。兩條獨立比對、Hugging Face 全站 260 個 large-v2 微調模型，相似度全部低於已知無關模型的對照值 | 強（限於公開權重） |
| 程式碼有多少來自別人？ | 約三分之一的 Python 位於改自他人專案的檔案：訓練腳本改自 HuggingFace 官方範例，即時串流模組改自 MIT 授權的 VoiceStreamAI | 確定 |
| 授權標示是否完整？ | 串流模組有 3 個檔案與 VoiceStreamAI 逐行相同，repo 內沒有保留 MIT 聲明與原作者姓名 | 確定 |
| 訓練流程有沒有額外設計？ | 公開腳本沒有。相較官方範例只多了本機 TSV 讀取與多語資料集設定 | 確定 |
| 公開的訓練腳本是否就是訓練這個模型的流程？ | 對不起來。釋出模型的設定（SpecAugment、dropout、存檔格式）與歷來四版公開流程都不符 | 強 |
| 能否從權重推出用了多少訓練資料？ | 不能。只能得到「至少 534 步」這個有條件的下限，無法換算成小時 | 無法判定 |
| 示範語料是否被拿去訓練？ | 沒有發現痕跡。成員推論的 AUC 在四種語言都貼近 0.5（國語 0.490、台語 0.486、客語 0.510、英語 0.500）；台語與客語可判定未實質訓練過這批語料，國語與英語無法排除每句只看過一次的輕度使用 | 台語、客語：強；國語、英語：提示 |

「沒有發現沿用公開模型的證據」不等於「證明原創」：未公開的模型無從比對。涵蓋範圍與沒比到的項目見[研究限制](#研究限制)。

## 辨識率

測試資料是數發部自己釋出的示範語料各語言 `test.tsv` 全量。四個模型使用相同的解碼設定（CTranslate2 float16、beam 5、temperature 0、不使用 VAD）與相同的文字正規化。國語、台語、客語為 CER（字元錯誤率），英語為 WER（詞錯誤率），越低越好；方括號為 bootstrap 95% 信賴區間。

| 模型 | 國語（1,267 句） | 台語（302 句） | 客語（50 句，TTS） | 英語（267 句） |
|---|---|---|---|---|
| OpenAI Whisper large-v2 | **7.71%** [6.87, 8.60] | 126.77% [96.71, 170.25] | 64.86% [60.02, 69.55] | 12.99% [10.02, 16.35] |
| 數發部 Taiwan-Tongues-ASR-CE v1.0 | 18.52% [15.83, 21.46] | 91.57% [85.55, 97.95] | **35.37%** [32.11, 38.59] | 15.00% [12.11, 18.12] |
| 聯發科 Breeze-ASR-26 | 11.74% [10.17, 13.53] | **66.91%** [60.66, 73.72] | 77.06% [69.99, 85.64] | 35.02% [30.39, 39.87] |
| 聯發科 Breeze-ASR-25 | 8.23% [7.11, 9.47] | 130.98% [120.80, 141.96] | 66.62% [62.02, 71.22] | **11.18%** [8.54, 14.23] |

完整表格（兩種正規化、訓練集抽樣對照、兩兩比較、異常輸出統計）見 [`eval/EVAL.md`](eval/EVAL.md) 與 [`eval/results/summary.md`](eval/results/summary.md)；逐句輸出在 `eval/results/hyp/`。

重點與判讀限制：

- **國語：數發部模型比未微調的原版 Whisper 差。** 同一批句子的配對差距是 +10.81 個百分點 [+8.25, +13.61]。改用數發部自己的後處理計分（18.99% 對 7.25%）或數發部自己的解碼設定（16.98% 對 7.65%），排名都不變。
- **國語音檔輸出英文句子。** 1,267 句國語中有 24 句，數發部模型輸出流暢但不相干的英文。已確認這是模型行為而非評估設定造成：解碼提示正確、重跑與改用 float32 或 greedy 解碼都重現、原版 Whisper 在同一批句子是 0 句。排除這 24 句後，數發部模型的 CER 是 12.63%，仍比原版差約 5 個百分點。
- **台語量到的主要是用字，不是聽力。** 參考文字是平均 3.1 個字的台語漢字詞條；模型寫出華語用字時，錯一個字就是 20% 到 50%，多寫幾個字就超過 100%。
- **客語只有 50 句，全部是專案團隊自製的 TTS 合成語音，參考文字是華語句子。** 數發部模型在這批資料上領先約 30 個百分點（1,000 句訓練集抽樣為 34.55% 對 62.17%），但可能是因為訓練時見過同一套合成器。這一格不能代表真人客語的表現。
- **資料重疊。** 測試音檔不在訓練集內，但國語測試句有 1,225／1,267 句的文字也出現在訓練集，387 位說話人有 385 位重疊；台語為 116／302 句、67／67 位說話人。這無法解釋國語的結果，因為數發部模型比未微調的基準還差。
- **Breeze-ASR-26 以台語為目標**，在統一的解碼設定下較吃虧：允許 temperature fallback 時，它的國語 CER 從 11.74% 降到 8.96%。

## 權重比對怎麼讀

把「數發部模型減原版 large-v2」和「候選模型減原版 large-v2」這兩個微調方向拿來算相似度。同一血緣的模型方向相近，各自獨立訓練的模型方向幾乎垂直。

| 配對 | 相似度（全模型合併值） |
|---|---|
| 對照：已知的母子模型（shaobai880824 台語模型 與 其母模型 Breeze-ASR-25） | 0.565 |
| 對照：同作者、同類資料的兩個模型（thomas0104 的兩個台語模型） | 0.397 |
| 對照：彼此無關的模型（Breeze 與 thomas0104 的兩組配對） | 0.054、0.161 |
| 數發部模型 對 Breeze-ASR-26（聯發科與陽明交大語音 AI 研究中心兩個帳號的檔案逐位元相同） | 0.038 |
| 數發部模型 對 Breeze-ASR-25 | 0.013 |
| 數發部模型 對 社群台語模型（thomas0104 兩個） | 0.039、0.040 |
| 數發部模型 對 社群國語模型（XA9 zh-TW） | 0.008 |
| 數發部模型 對 客語模型（FormoSpeech large-v2 的第三方轉檔） | 0.040 |

數發部模型對每個候選的相似度，都低於兩組「已知無關」對照。數值出自 `forensics/results/summary_pairs.csv`，另一條獨立比對（`codex-lineage/`）得到相同的值。

全站篩檢用的是另一個量：只取 28 個探針張量，看解碼器權重矩陣的相似度。260 個 large-v2 微調模型對數發部模型最高 0.036；同一個量在已知衍生模型上是 0.77 以上。

Breeze-ASR-26 公開於 2025-11-28，比數發部模型上傳（2025-10-01）晚 58 天。

## 目錄

| 路徑 | 內容 |
|---|---|
| `research/PROVENANCE.md` | 程式碼逐檔來源比對、git 歷史、模型卡與資料卡的改動、採購脈絡 |
| `research/ADI_REPLY.md` | 數產署書面回復摘要；遮蔽個資後的原件為同目錄的 PDF |
| `forensics/LINEAGE.md` | 權重血緣比對：是否為原版、與候選模型的距離、全站篩檢 |
| `codex-lineage/` | 另一條獨立進行的權重比對（13 個模型兩兩比對、合併擬合、區塊沿用檢查） |
| `codex-script-vs-model/` | 公開訓練腳本與釋出模型的逐項一致性檢查 |
| `codex-training-extent/` | 能否從權重推估訓練量 |
| `training-data-inference/` | 示範語料是否被用於訓練（成員推論）、訓練量估計、輸出慣例反推訓練資料類型 |
| `eval/` | 辨識率評估：腳本、逐句辨識輸出、計分 |
| `site/` | 報告網站的產生器 |
| `design/` | 網站的視覺化元件與插圖 |

各目錄的 `results/` 是原始輸出表，報告中的每個數字都可以從那裡追到。

## 方法

1. **程式碼來源**：把 repo 的每個 Python 檔與候選上游（HuggingFace transformers 範例、VoiceStreamAI 全部歷史版本）做逐行與逐 token 比對，並附上與無關腳本比對的基準值。
2. **權重是否為原版**：逐張量比對 `openai/whisper-large-v2`，以及檔案雜湊。
3. **權重血緣**：對候選模型計算微調方向的相似度，以已知母子模型和已知無關模型校準；另以 HTTP Range 只抓 28 個探針張量，篩檢 Hugging Face 上 512 個候選。
4. **腳本與模型對照**：釋出模型的設定檔、存檔格式、權重變化，對照公開腳本在各版本會產生的結果。
5. **辨識率**：四個模型用相同的解碼設定與相同的文字正規化跑同一批音檔，另以數發部自己的後處理方式再計一次分。
6. **訓練資料**：比較模型對示範語料訓練集與測試集的熟悉程度（成員推論），以原版 Whisper 抵銷句子本身的難度。

## 快速重現

需要一張 12 GB 以上的 NVIDIA GPU 與約 60 GB 磁碟空間。模型與語料都從 Hugging Face 公開 repo 下載，不需要 token。

```bash
# 程式碼來源比對
bash research/scripts/run_all.sh

# 權重血緣
cd forensics
python 00_repo_metadata.py && python 01_enumerate_candidates.py
python 02_remote_fingerprint.py      # 全站探針篩檢，不必下載完整模型
python 03_compare_weights.py && python 04_delta_vs_base.py
python 06_summarise_screen.py && python 07_collect_tables.py

# 辨識率
cd ../eval
pip install -r requirements.txt
bash run_all.sh                      # 下載語料與模型、跑四個模型、計分
python interim.py                    # 只用已跑完的輸出重算表格

# 報告網站
cd ../site
pip install -r requirements.txt
python build.py
```

各目錄的路徑都由環境變數或命令列參數指定，細節見各報告的「重現」一節與 `site/content/reproduce.md`。

## 資料來源

- 受檢模型：[`adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0`](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0)、[`adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0`](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0)
- 測試語料：`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-{zhtw,hokkien,hakka,en}-sample`，CC0-1.0。國、台、英語取自 Mozilla Common Voice 22.0，客語為專案團隊的 TTS 合成語音。
- 對照模型：`openai/whisper-large-v2`、`MediaTek-Research/Breeze-ASR-26`、`MediaTek-Research/Breeze-ASR-25`，以及 `forensics/candidates_screen.txt` 列出的候選。
- 其他機關的語料經費：引自[台灣語音語料觀察](https://taiwan-speech-data.weiren.chatgpt.site/)（資料核對日 2026-12-19）。

## 研究限制

- 權重比對只涵蓋公開權重。未公開、已刪除或私有的模型無法比對。
- `formospeech/whisper-large-v2-taiwanese-hakka-v1` 需申請才能下載，只比了名稱相符的第三方轉檔。
- 52 個只有 LoRA adapter 的 repo、非標準格式或權重放在子目錄的 repo 沒有比到。
- 權重不相似，不代表訓練資料或人員沒有重疊。
- 「找不到上游」的程式碼只能說沒找到，受搜尋範圍限制。
- 實際的訓練資料、時數與設定，官方未公開，本 repo 也無法從權重還原。
- 各報告由不同流程獨立產生，同一個量在不同報告可能採用不同定義（例如模型與原版的相對差異，整體範數為 2.98%，分區塊為 4.5%–4.7%）。引用時請以該報告的定義為準。

這個 repo 的 git 內容不含音檔與模型權重。程式碼授權為 MIT；報告文字與數據可自由引用，請註明出處。
