# Taiwan-Tongues-ASR-CE v1.0 權重血緣鑑識

鑑識日期 2026-12-19。對象是數位發展部數位產業署在 Hugging Face 的兩個 repo：

- `adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0`，commit `44a55e62`，以下稱「adi HF 檔」。
- `adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0`，commit `377a5ad8`，以下稱「adi CT2 檔」。

本文只陳述權重與中繼資料顯示的事實，並標示每項推論的強度。推論強度分四級：確定、強、提示性、無證據。

> **後續更新（2026-12-20）：** 標案與分包關係已有機關書面說明，見 [`../research/ADI_REPLY.md`](../research/ADI_REPLY.md)。

## 總覽

| 問題 | 答案 | 強度 |
|---|---|---|
| 兩個 repo 是不是未修改的 OpenAI whisper-large-v2？ | 不是。1,258 個可訓練張量沒有任何一個與 large-v2 相同，編碼器與解碼器的相對差距都約 4.5%。 | 確定 |
| 「pretrained」是不是另一個較早的基底模型？ | 不是。adi HF 檔與 adi CT2 檔的 1,260 個張量逐位元相同，是同一組權重的兩種格式。 | 確定 |
| repo 裡有幾個模型？ | 一個。README 提到國語、台語、客語、英語的 `models/` 目錄，但兩個 repo 從第一個 commit 起各只有一個權重檔。 | 確定 |
| 是不是由廖元甫教授實驗室公開在 Hugging Face 的 checkpoint 衍生？ | 在可查驗的候選裡沒有找到衍生關係。實驗室唯一有權重的公開 Whisper large checkpoint 是 Breeze-ASR-26，它與 adi 模型的差異方向接近正交（編碼器 delta cosine 0.045，解碼器 0.026），而已知的父子對照組是 0.74。 | 對 Breeze-ASR-26 這個檔案是強的反證。對「實驗室未公開的 checkpoint」沒有證據可以支持或否定。 |
| 是不是由 Hub 上其他 large-v2 微調模型衍生？ | 全站篩檢 260 個有權重的 large-v2 微調模型，沒有任何一個呈現衍生關係。 | 強（限於篩檢涵蓋範圍） |

一句話的結論：adi 模型是從 whisper-large-v2 出發、對全部參數做過相當幅度訓練的單一模型。目前公開的權重證據不支持「它是廖元甫教授實驗室已公開 checkpoint 的衍生品」這個假設，也無法排除訓練時使用了未公開的 checkpoint、資料或人力。

## 關鍵概念

- 相對距離 d(A,B) = ‖A−B‖ / ‖B‖。逐張量計算，區塊數值用「合併」算法：把區塊內所有張量的平方和相加後再開根號。
- delta cosine = cos(A−base, B−base)。base 是 `openai/whisper-large-v2`。兩個各自從 base 獨立微調的模型，差異向量在 15 億維空間裡接近正交，數值接近 0。若 A 是從 B 繼續訓練出來的，A−base 含有 B−base 這個分量，數值明顯為正。
- 參考三角。若 A 衍生自 B，會看到 d(A,B) 小於 d(A,base)。若兩者獨立，d(A,B)² 約等於 d(A,base)² + d(B,base)²。
- 精度對齊。adi 兩個檔案都是 float16。比較前把所有參與比較的模型先轉成 float16 再相減，這樣「同一組權重、不同精度」會得到恰好為 0 的差距。
- 區塊劃分。`encoder` 是 32 層編碼器加最後的 LayerNorm，共 482 個張量。`decoder` 是 32 層解碼器加 LayerNorm，共 770 個。`enc_frontend` 是兩層卷積與固定的正弦位置編碼，共 5 個。`tok_embed` 是 token embedding。`dec_pos_embed` 是解碼器位置 embedding。

## 作法與結果

### 1. 官方 repo 的內容與歷史

資料來源：`results/repo_metadata__adi-gov-tw__*.json`，由 `00_repo_metadata.py` 產生。

- 兩個 repo 各有 10 個 commit。權重在 2025-10-01 由帳號 `suanan` 上傳，之後的 commit 只改 README 與 LICENSE。2026-12-16 授權由 TRAIL v0.1 改為 Apache-2.0。
- 權重檔自上傳後沒有換過。`model.safetensors` 的 sha256 是 `4296fd2e…a300c0`，`model.bin` 是 `69dd94ed…a6ef00`。
- 逐一列出每個 commit 的檔案樹，沒有出現過 `trainer_state.json`、`training_args.bin`、`optimizer.pt`、`scheduler.pt`、`checkpoint-N` 目錄或任何 log。repo 只有 `main` 一個分支，沒有 tag。
- adi CT2 檔的 repo 只有一個 `model.bin`。所以「每個語言一個模型」的說法與 repo 內容不符，實際上是一個多語模型。
- tokenizer 沒有改動。`tokenizer.json`、`vocab.json`、`added_tokens.json`、`special_tokens_map.json`、`tokenizer_config.json`、`normalizer.json` 的 git blob 雜湊都與 `openai/whisper-large-v2` 相同。詞表大小 51,865，mel 80 維。沒有新增 `nan`、`hak` 之類的自訂語言 token，所以「哪些社群模型共用同一組自訂 token」這條線索不存在。
- adi CT2 檔的 `config.json` 與 `Systran/faster-whisper-large-v2` 的 `config.json` 是同一個 blob。
- adi HF 檔的 `config.json`：`_name_or_path` 是 `openai/whisper-large-v2`，`transformers_version` 4.36.2，`torch_dtype` float16，`apply_spec_augment` true，`mask_time_prob` 0.3，`mask_feature_prob` 0.1，`mask_feature_length` 64，`dropout` 0.1。後四個值都不是 transformers 預設值（0.05、0.0、10、0.0）。
- 專案 GitHub 上的 `train_asr.py` 與 `train.sh` 沒有設定這四個值，`train.sh` 也沒有開 SpecAugment。這表示交付的權重不是用公開版腳本的預設參數訓練的。這是提示性的觀察，不指向任何特定來源。

### 2. 兩個 adi 檔案是不是未修改的 whisper-large-v2

資料來源：`results/delta__adi-pretrained__vs__openai-large-v2.csv`、`results/delta__adi-ct2__vs__openai-large-v2.csv`，由 `04_delta_vs_base.py` 產生。逐張量的 delta 範數都在這兩個 CSV 裡。

檔案雜湊：

| 檔案 | 大小（bytes） | sha256 |
|---|---|---|
| adi HF 檔 `model.safetensors` | 3,219,534,264 | `4296fd2ed08fcaa4f72f5fd156b653d3b48bcacc2228169f5f9c7d414da300c0` |
| `openai/whisper-large-v2` `model.safetensors` | 6,173,370,152 | `57a1ba2a82c093cabff2541409ae778c97145378b9ddfa722763cb1cb8f9020b` |
| adi CT2 檔 `model.bin` | 3,086,913,037 | `69dd94eda9f4bbfe56f1d11d5074e7798ad9ba30c8fa336b539dbc94dba6ef00` |
| `Systran/faster-whisper-large-v2` `model.bin` | 3,086,912,962 | `bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a` |

雜湊都不同。雜湊不同本身不能證明權重不同，因為精度與格式不同也會改變雜湊，所以要看下面的逐張量比較。

逐張量比較，base 是轉成 float16 的 `openai/whisper-large-v2`：

| 模型 | 是否為未修改的 large-v2 | 比較的張量數 | 與 large-v2 逐位元相同的張量 | 數值有變的元素比例 |
|---|---|---|---|---|
| adi HF 檔 | 否 | 1,259 / 1,260 | 1（0.08%） | 99.41% |
| adi CT2 檔 | 否 | 1,259 / 1,260 | 1（0.08%） | 99.41% |
| 對照：Systran CT2 large-v2 | 是 | 1,259 / 1,260 | 1,259（100%） | 0% |

- 唯一相同的張量是 `encoder.embed_positions.weight`。它是固定的正弦位置編碼，Whisper 訓練時不更新它。
- 沒有比較的那一個張量是 `proj_out.weight`。adi 檔案把它另外存了一份，large-v2 的 safetensors 沒有存。已確認 adi HF 檔裡它與 `decoder.embed_tokens.weight` 逐位元相同，是權重綁定的重複儲存，不影響結論。

各區塊相對 delta。adi HF 檔與 adi CT2 檔的數字完全一樣，所以只列一次：

| 區塊 | 張量數 | 合併 | 逐張量平均 | 逐張量最大 | 最大值所在 |
|---|---|---|---|---|---|
| encoder | 482 | 4.53% | 4.07% | 24.4% | `encoder.layers.0.self_attn.v_proj.bias` |
| decoder | 770 | 4.63% | 4.51% | 18.7% | `decoder.layers.2.self_attn.v_proj.bias` |
| tok_embed | 1 | 4.71% | 4.71% | 4.71% | `decoder.embed_tokens.weight` |
| dec_pos_embed | 1 | 12.2% | 12.2% | 12.2% | `decoder.embed_positions.weight` |
| enc_frontend | 5 | 0.37% | 6.90% | 11.4% | `encoder.conv2.bias` |
| 全部 | 1,259 | 2.98% | 4.36% | 24.4% | 同 encoder |

`enc_frontend` 的合併值偏低，是因為沒有變動的正弦位置編碼範數很大。四個卷積張量本身的相對 delta 是 5.6% 到 11.4%。

其他觀察：

- 沒有凍結任何部分。編碼器 32 層的逐層相對 delta 在 4.0% 到 5.1% 之間，解碼器 32 層在 4.0% 到 4.9% 之間，卷積前端也有更新。
- 不是合併進去的 LoRA。對 20 個權重矩陣的 delta 做奇異值分解，涵蓋 99% 能量所需的秩在 281 到 1,163 之間，矩陣大小是 1280。秩 64 以下的 LoRA 合併後不會有這種頻譜。資料在 `results/rank__adi-pretrained__vs__openai-large-v2.json`。
- 不是加上隨機雜訊。同一批矩陣 delta 的 stable rank 在 3 到 31 之間。1280×1280 的獨立高斯雜訊 stable rank 約 320。delta 有結構，與梯度訓練相符。
- 與 large-v1、large-v3 的距離都大於 1（合併相對距離 0.83 與 0.87，編碼器 1.35 與 1.45），所以基底確實是 large-v2，不是其他版本。

### 3. adi HF 檔與 adi CT2 檔的關係

資料來源：`results/pair__adi-ct2__adi-pretrained__base-systran-v2.csv`。

1,260 個張量全部逐位元相同，包含兩邊都有的 `proj_out.weight`。兩個檔案是不同格式、不同 sha256 的獨立檔案，所以這不是同一個檔案和自己比。

README 把 adi HF 檔稱為「預訓練模型，可供繼續微調」，把 adi CT2 檔稱為「已完成微調」的推論模型。就權重而言兩者是同一個東西。adi HF 檔不是訓練前的基底，而是成品模型的 transformers 格式。

### 4. 候選祖先與帳號歸屬

候選來源有三個。清單與每個候選被列入的原因在 `candidates_screen.txt`，搜尋紀錄在 `results/hf_search_hits.json` 與 `results/hf_base_model_filter_hits.json`。

1. 75 個帳號或組織的模型列表，加上 59 組關鍵字搜尋，共得到 2,915 個模型，再用名稱過濾出 Whisper large 相關者。
2. Hub 上在 model card 宣告 `base_model: openai/whisper-large-v2` 且關係為 finetune 的全部 296 個模型。
3. 宣告以 Breeze-ASR-25 或 whisper-large（v1）為基底、且建立日期早於 2025-10-02 的模型。

合計 512 個候選。

帳號歸屬。以下是查證得到的結果，證據連結附在每列：

| 帳號 | 擁有者 | 與廖元甫教授實驗室的關係 | 證據 |
|---|---|---|---|
| `yfliao` | Yuan-Fu Liao 本人，為 HF 組織 `NYCU` 與 `Speech-AI-Research-Center` 的成員 | 確認 | https://huggingface.co/yfliao |
| `Speech-AI-Research-Center` | 陽明交大語音 AI 研究中心 SARC，廖教授為主任 | 確認 | https://huggingface.co/Speech-AI-Research-Center 、https://sites.google.com/nycu.edu.tw/sarc |
| `MediaTek-Research/Breeze-ASR-26` | 聯發科研究院與 SARC 合作，論文末位作者為廖教授 | 確認 | https://huggingface.co/MediaTek-Research/Breeze-ASR-26 、https://arxiv.org/abs/2603.19259 |
| `MediaTek-Research/Breeze-ASR-25` | 聯發科研究院，引用文獻作者群屬臺大 | 未見關聯 | https://huggingface.co/MediaTek-Research/Breeze-ASR-25 |
| `formospeech` | 組織頁面寫明由 Hung-Shin Lee 創立，Li-Wei Chen（`txya900619`）支援 | 第三方。廖教授的 FSR-2025 總覽論文把它當外部公開模型引用 | https://huggingface.co/formospeech 、https://aclanthology.org/2025.rocling-main.48 |
| `thomas0104` | Yueh-Che Hsieh，HF 組織為長庚大學 | 未見關聯 | https://huggingface.co/thomas0104 |
| `NUTN-KWS` | 臺南大學知識系統中心 | 無 | https://huggingface.co/NUTN-KWS |
| `ILRDF` | 原住民族語言研究發展基金會 | 無 | https://huggingface.co/ILRDF |
| `Gordon119`、`Evan-Lin`、`EricChang`、`cathyi`、`Splend1dchan` | 依組織成員與 GitHub 路徑判斷屬臺大相關專案 | 未見關聯。此歸屬只是依公開線索的推定 | 各帳號頁面 |

廖教授實驗室在 Hugging Face 上與 Whisper large 相關的公開內容如下：

- `yfliao/whisper-large-v3-turbo`。model card 是 HF 教學範本自動產生的，Common Voice 11、訓練 10 步。架構是 large-v3-turbo，與 adi 模型的形狀不同，不可能是祖先。
- `Speech-AI-Research-Center/Breeze-ASR-26`，2026-04-16 建立。兩個權重分片的 sha256 與 `MediaTek-Research/Breeze-ASR-26` 完全相同，是同一份檔案的副本。
- `MediaTek-Research/Breeze-ASR-26`，2025-11-28 建立，比 adi 權重上傳日 2025-10-01 晚 58 天。

廖教授的 GitHub `yfliao/Formosa_Hakka_Whisper`（2023）放了 FSR-2023 客語模型的 `config.json` 與 `trainer_state.json`，基底同樣是 large-v2，float16，`apply_spec_augment` true，transformers 4.29.2，訓練 2,000 步。repo 裡沒有權重檔，所以無法比對。它的 SpecAugment 與 dropout 參數是預設值，與 adi 的 0.3、0.1、64、0.1 不同。

### 5. 對照組：這些數字在已知關係下是多少

資料來源：`results/summary_pairs.csv` 與各 `pair__*.csv`，由 `03_compare_weights.py` 產生。每一組都比較了 1,259 個共同張量，形狀不合的張量數是 0。

| 關係 | A | B | 區塊 | d(A,B) | d(A,base) | d(B,base) | delta cosine |
|---|---|---|---|---|---|---|---|
| 正對照：已知父子 | `shaobai880824/breeze-asr-25-local-hokkien_v1`，model card 宣告基底為 Breeze-ASR-25 | `MediaTek-Research/Breeze-ASR-25` | decoder | 1.96% | 2.89% | 2.15% | 0.736 |
| 負對照：不同團隊各自微調 | `MediaTek-Research/Breeze-ASR-25` | `thomas0104/whisper-large-v2-nan-tw-only-char` | decoder | 2.26% | 2.15% | 0.72% | 0.004 |
| 負對照：不同團隊各自微調 | `MediaTek-Research/Breeze-ASR-26` | `thomas0104/whisper_large_v2_nan_tw` | encoder | 5.40% | 5.12% | 1.90% | 0.034 |
| 同上 | 同上 | 同上 | decoder | 6.22% | 5.97% | 1.85% | 0.011 |
| 同作者、同資料集的兩個模型 | `thomas0104/whisper-large-v2-nan-tw-only-char` | `thomas0104/whisper_large_v2_nan_tw` | encoder | 2.00% | 0.92% | 1.90% | 0.134 |
| 同上 | 同上 | 同上 | decoder | 1.88% | 0.72% | 1.85% | 0.157 |
| 同一權重的格式轉換 | adi CT2 檔 | adi HF 檔 | 全部 | 0 | 2.98% | 2.98% | 1.000 |
| 同一權重的格式轉換 | Systran CT2 large-v2 | openai large-v2 | 全部 | 0 | 0 | 0 | 不適用 |

讀法：

- 父子關係的 delta cosine 是 0.74，而且 d(A,B) 小於 d(A,base)。
- 彼此無關的微調是 0.00 到 0.03。
- 同一位作者用同一份資料（Common Voice 11 nan-tw）訓練的兩個模型是 0.13 到 0.16。兩者的 d(A,B) 大於 d(A,base)，所以是各自從 large-v2 出發，不是一個接著另一個訓練。這一級顯示「相同資料與做法」會讓數值升高，但升高幅度遠小於父子關係。
- 正對照只用 decoder，是因為 Breeze-ASR-25 的編碼器與 large-v2 的差距只有 0.17%，落在 bfloat16 儲存精度的捨入誤差範圍，等於沒有可比的訊號。
- `tok_embed` 的 delta cosine 在無關模型之間也有 0.06 到 0.26，因為任何中文微調都會更新同一批常用 token。所以判讀時不採用 `tok_embed`，也不採用被它拉高的「全部」合併值。

探針篩檢工具也做了同樣的校準，見第 7 節。

### 6. adi 模型對各候選的完整權重比較

A 都是 adi HF 檔，base 是 `openai/whisper-large-v2`，d(A,base) 在 encoder 是 4.53%、decoder 是 4.63%。

| 候選 B | 區塊 | d(A,B) | d(B,base) | delta cosine（合併） | delta cosine（逐張量中位數） | 逐位元相同張量 |
|---|---|---|---|---|---|---|
| `MediaTek-Research/Breeze-ASR-26`，廖教授實驗室與聯發科 | encoder | 6.65% | 5.12% | 0.045 | 0.079 | 0 / 482 |
| 同上 | decoder | 7.43% | 5.97% | 0.026 | 0.045 | 0 / 770 |
| `MediaTek-Research/Breeze-ASR-25` | encoder | 4.53% | 0.17% | 0.000 | 0.000 | 0 / 482 |
| 同上 | decoder | 5.09% | 2.15% | 0.007 | 0.008 | 0 / 770 |
| `thomas0104/whisper_large_v2_nan_tw` | encoder | 4.86% | 1.90% | 0.029 | 0.048 | 0 / 482 |
| 同上 | decoder | 4.96% | 1.85% | 0.012 | 0.039 | 0 / 770 |
| `thomas0104/whisper-large-v2-nan-tw-only-char` | encoder | 4.61% | 0.92% | 0.016 | 0.029 | 0 / 482 |
| 同上 | decoder | 4.67% | 0.72% | 0.015 | 0.030 | 0 / 770 |
| `ouob/whisper-large-v2-taiwanese-hakka-v1-ct2`，FormoSpeech 客語 large-v2 模型的第三方 CT2 轉檔 | encoder | 7.90% | 6.74% | 0.048 | 0.094 | 0 / 482 |
| 同上 | decoder | 9.22% | 8.12% | 0.021 | 0.070 | 0 / 770 |
| `XA9/faster-whisper-large-v2-zh-TW` | encoder | 4.53% | 0.05% | 0.005 | 0.007 | 0 / 482 |
| 同上 | decoder | 4.63% | 0.06% | 0.005 | 0.007 | 0 / 770 |

判讀：

- 每一個候選的 d(A,B) 都大於或等於 d(A,base)。也就是說，adi 模型離任何候選都不比離原版 large-v2 近。
- 對 Breeze-ASR-26：若兩者獨立，預期 encoder 的 d(A,B) 是 √(4.53² + 5.12²) = 6.84%，實測 6.65%。若 adi 衍生自 Breeze-ASR-26，實測值應明顯小於 4.53%。
- adi 對 Breeze-ASR-26 的 delta cosine（0.045 與 0.026）和無關的負對照 Breeze-ASR-26 對 thomas0104（0.034 與 0.011）同一級，低於「同作者同資料」那一級（0.13 到 0.16），遠低於父子（0.74）。
- adi 對 FormoSpeech 客語模型轉檔的數值（0.048 與 0.021）也在同一級。
- 日期也不支持衍生：Breeze-ASR-26 公開在 adi 權重上傳之後。日期只排除「下載公開檔案後再訓練」，權重比較則同時排除了「取得未公開的同一份權重後再訓練」。

逐張量來看還有一個要留意的現象。偏置與 LayerNorm 這類只有 1,280 個元素的小張量，在無關模型之間也會出現很高的 delta cosine。例如 `decoder.layer_norm.weight` 在 adi 對 Breeze-ASR-26 是 0.96，在 adi 對 FormoSpeech 客語轉檔是 0.93，在無關的負對照 Breeze-ASR-26 對 thomas0104 也有 0.78。這些小張量在任何大量訓練的台灣語料微調裡都朝相近方向移動，所以不能當血緣證據。合併值幾乎不受它們影響，因為它們的參數量很小。只看 512 個二維權重矩陣（每個 164 萬到 655 萬個元素）的逐張量 delta cosine，分級更清楚：

| 配對 | 關係 | 中位數 | 最大值 |
|---|---|---|---|
| shaobai hokkien_v1 對 Breeze-ASR-25 | 已知父子 | 0.662 | 0.939 |
| thomas0104 兩個模型 | 同作者同資料 | 0.141 | 0.436 |
| Breeze-ASR-26 對 thomas0104 nan_tw | 無關 | 0.015 | 0.135 |
| adi 對 Breeze-ASR-26 | 待判定 | 0.025 | 0.163 |
| adi 對 FormoSpeech 客語轉檔 | 待判定 | 0.022 | 0.134 |
| adi 對 thomas0104 nan_tw | 待判定 | 0.015 | 0.121 |
| adi 對 Breeze-ASR-25 | 待判定 | 0.004 | 0.033 |

adi 的四組都落在「無關」那一級。

### 7. 全站探針篩檢

資料來源：`results/screen_fingerprint.csv` 與 `.json`，由 `02_remote_fingerprint.py` 與 `06_summarise_screen.py` 產生。

做法：對每個候選用 HTTP Range 只抓 28 個探針張量，約 419 萬個參數，與 adi HF 檔及 large-v2 的同名張量比較。這樣不必下載 512 個各 3 到 6 GB 的模型。

512 個候選的處理結果：

| 結果 | 數量 | 說明 |
|---|---|---|
| 探針比較成功 | 374 | 見下表 |
| 沒有可直接比較的權重 | 106 | 52 個只有 LoRA adapter，18 個只有 CTranslate2，4 個只有 GGUF 或 GGML，15 個是其他格式或權重在子目錄，17 個 repo 沒有權重檔 |
| 形狀不是 large-v1 或 large-v2 | 26 | small、medium、turbo 等架構，不可能是祖先 |
| 需要授權，回應 401 | 6 | `formospeech/whisper-large-v2-taiwanese-hakka-v1`、`formospeech/whisper-large-v3-formosan-iso-prompt`、`khleeloo/whisper-large-v3-cantonese`、`AIHubSN/Kiriku-Wolof-ASR`、`Sunbird/asr-whisper-large-v2-salt`、`berksahin202/whisper-large-tr` |

探針比較成功的 374 個：

| 類別 | 數量 | 說明 |
|---|---|---|
| 與 adi HF 檔探針完全相同 | 3 | adi 本身，加上 `rhap-llm-audio/Taiwan-Tongues-ASR-CE-pretrained` 與 `yaocl/Taiwan-Tongues-ASR-CE-pretrained-v1.0` 兩個轉載，建立日期都在 2026 年，晚於 adi |
| 與 large-v2 探針完全相同 | 11 | 原版 large-v2 的副本 |
| 與 large-v2 距離大於 0.3 | 100 | 以 large-v1 或其他版本為基底的模型，與 adi 的距離也都大於 0.6 |
| large-v2 的微調模型 | 260 | 下面的統計對象 |

260 個 large-v2 微調模型的結果：

- 沒有任何一個比原版 large-v2 更接近 adi。adi 到 large-v2 的探針距離是 2.127%。260 個模型到 adi 的距離，最小 2.127%，中位數 2.21%。
- 有兩個模型的距離比 large-v2 小了百萬分之一：`WANGTINGTING/whisper-large-v2-zh-TW` 與 `-vol2`。它們本身離 large-v2 只有 0.013% 與 0.023%，等於幾乎沒訓練過的 large-v2，這個差異沒有意義。
- 28 個探針合併的 delta cosine 中位數 0.025，最大 0.197。最大的幾個是越南語與加利西亞語模型。逐探針檢查後發現數值來自 `encoder.conv1`：adi 與這些無關模型的 `encoder.conv1.bias` delta cosine 高達 0.94 到 0.98，`encoder.conv1.weight` 是 0.68 到 0.74。也就是說，只要微調時有更新卷積前端，第一層卷積都朝幾乎相同的方向移動，與語言和訓練者無關。這個方向不能當血緣證據。
- 因此改看兩個 1280×1280 的注意力矩陣探針，它們各有 164 萬個元素，不受上述現象影響：

| 探針 | 模型數 | 最小 | 中位數 | 95 百分位 | 最大 | Breeze-ASR-26 |
|---|---|---|---|---|---|---|
| `encoder.layers.31.self_attn.q_proj.weight` | 244 | −0.010 | 0.015 | 0.042 | 0.062 | 0.036 |
| `decoder.layers.31.encoder_attn.q_proj.weight` | 251 | −0.014 | 0.006 | 0.020 | 0.036 | 0.020 |

- 探針的鑑別力用已知關係校準過。以 Breeze-ASR-25 為目標，對它已宣告的 4 個衍生模型，解碼器探針的 delta cosine 是 0.77、0.96、0.97、1.00。對 9 個無關模型是 −0.004 到 0.016。資料在 `results/screen_posctrl_target-breeze-asr-25.csv`。
- adi 對 260 個模型的解碼器探針最大值是 0.036，與衍生模型的 0.77 以上差了一個數量級。Breeze-ASR-26 的兩個探針值都在分布的 95 百分位附近或以內，不是離群值。

結論：在 Hub 上有宣告基底、權重可讀的 large-v2 微調模型裡，找不到 adi 的祖先，也找不到 adi 的後代（轉載除外）。

### 8. 與訓練程度有關的線索

- 兩個 repo 的任何 commit 都沒有 `trainer_state.json`、`training_args.bin`、optimizer、scheduler、`checkpoint-N` 目錄、global_step、epoch 或 loss 紀錄。訓練步數與資料量無法從 repo 直接讀出。
- 能從權重讀出的只有更新幅度。編碼器與解碼器的合併相對 delta 約 4.5%，各層均勻。同一把尺量到的其他模型：Breeze-ASR-25 解碼器 2.15%、編碼器接近 0；Breeze-ASR-26 編碼器 5.12%、解碼器 5.97%；thomas0104 的兩個 Common Voice 台語模型 0.7% 到 1.9%；FormoSpeech 客語模型轉檔 6.7% 與 8.1%。
- 更新幅度同時取決於學習率、步數、weight decay 與資料，不能單獨換算成資料時數。它只能說明 adi 模型不是只跑幾百步的輕量微調。
- config 留下的訓練設定線索：transformers 4.36.2（2023 年 12 月釋出的版本）、SpecAugment 開啟且 `mask_time_prob` 0.3、`mask_feature_prob` 0.1、`mask_feature_length` 64、`dropout` 0.1、以 float16 存檔。
- 逐張量 delta 範數在 `results/delta__adi-pretrained__vs__openai-large-v2.csv`，欄位有 `norm_base`、`norm_delta`、`rel_delta`、`max_abs_delta`、`frac_elements_changed`。

## 這些數字還可能在量什麼

每一項都有對應的檢查：

| 可能的誤判來源 | 檢查方式 | 結果 |
|---|---|---|
| float16 量化雜訊被當成訓練差異 | 用 Systran 的 float16 CT2 large-v2 對 float32 的 openai large-v2 跑同一支程式 | 1,259 個張量差距恰好為 0。adi 的 4.5% 不是量化造成的 |
| CT2 變數名稱對應錯誤，導致比到不對的張量 | 同上。CT2 把 q、k、v 投影合併存放，需要切片還原 | 對照組全為 0，對應正確 |
| 張量名稱不一致而被默默跳過 | 每次比較都輸出共同張量數、只在一邊出現的張量、形狀不合的張量 | 每組都是 1,259 個共同張量、0 個形狀不合。唯一未比的是 `proj_out.weight` |
| 透過共用快取把模型和自己比 | 檢查兩邊檔案的 sha256 與格式 | adi HF 檔與 adi CT2 檔 sha256 不同、格式不同。與候選比較時距離都不為 0 |
| 綁定的 embedding 被算兩次 | base 沒有 `proj_out.weight`，所以與 base 的比較只算一次 | adi CT2 檔對 adi HF 檔那一組算了兩次，該組差距為 0，不受影響 |
| bfloat16 檔案讀不出來而被歸為「形狀不合」 | 第一輪篩檢把 Breeze-ASR-25 誤判為形狀不合，查出原因後補上 bfloat16 解碼並重跑 | 已修正 |
| 分片的 safetensors 被當成「沒有權重」 | 第一輪篩檢漏掉 103 個分片模型，補上分片支援後重跑 | 已修正 |
| delta cosine 天生偏正 | 用無關語言的微調模型與兩組負對照量基準值 | 二維權重矩陣的基準在 −0.01 到 0.06。`encoder.conv1`、偏置與 LayerNorm 在無關模型之間可達 0.7 以上，已排除在判讀之外，見第 6、7 節 |
| 探針太少而沒有鑑別力 | 以 Breeze-ASR-25 為目標，對它已宣告的衍生模型跑同一組探針 | 解碼器矩陣探針：4 個衍生模型 0.77 到 1.00，9 個無關模型 −0.004 到 0.016 |

## 我們確定嗎

確定的部分：

- adi 模型不是未修改的 large-v2，兩個 repo 是同一組權重，基底是 large-v2。這三點由逐位元比較直接得到，沒有詮釋空間。

有把握但有範圍限制的部分：

- adi 模型不是 Breeze-ASR-26、Breeze-ASR-25、thomas0104 兩個台語模型、FormoSpeech 客語 large-v2 模型（透過第三方轉檔）的衍生品。這些都做了全部權重的比較，數值落在無關模型的範圍。
- Hub 上宣告以 large-v2 為基底、且有完整權重可讀的模型裡，沒有 adi 的祖先。

我的判斷：

- 使用者的假設如果指的是「拿廖教授實驗室已公開在 Hugging Face 的 checkpoint 來交付或再訓練」，權重證據是否定的。實驗室公開且有權重的 Whisper large 模型只有 Breeze-ASR-26，它比 adi 晚公開，而且兩者的差異方向沒有父子關係該有的重疊。
- adi 對 Breeze-ASR-26 的 delta cosine 略高於部分負對照，在探針篩檢的 260 個模型裡位於分布上緣但未超出。我不把它當成血緣證據，理由有三個。第一，全部權重的數值（0.045、0.026）與無關的負對照同級。第二，「同作者同資料」的兩個模型都只到 0.13 到 0.16，adi 對 Breeze-ASR-26 連這一級都沒到。第三，兩個模型都用大量台灣語料把全部參數訓練了 5% 左右，語言相近本身就會帶來小幅正相關。
- 這份鑑識回答不了「誰訓練的」與「用了誰的資料」。兩組人用同一份資料、同一支腳本各跑一次，權重上看起來就是兩個獨立模型。權重相似度低，不能推出人員或資料沒有重疊。
- 交付權重的 config 與公開訓練腳本的預設值不一致，這值得向廠商詢問實際的訓練設定，但它不指向任何特定來源。

## 無法查證的項目

- `formospeech/whisper-large-v2-taiwanese-hakka-v1` 需要人工核准才能下載，沒有直接比對。改用 `ouob/whisper-large-v2-taiwanese-hakka-v1-ct2` 這個第三方 CT2 轉檔，轉檔是否忠實無法確認。而且此模型建立於 2025-12-24，晚於 adi 權重上傳日。
- `formospeech/whisper-large-v3-formosan-iso-prompt` 同樣受限。它是 large-v3 架構，形狀與 adi 不同。
- `yfliao/Formosa_Hakka_Whisper` 的 FSR-2023 客語模型只有設定檔，權重不在 GitHub 上。
- SARC 展示網站上的「華台英通用模型」等模型沒有公開權重。
- 實驗室任何未公開的 checkpoint 都不在比對範圍內。
- 只有 LoRA adapter 的 repo、只有 GGUF、GGML、OpenVINO、MLX、Flax 格式的 repo 沒有比對。adi 的 delta 是滿秩的，所以單靠一個低秩 adapter 無法產生它。
- 權重放在子目錄的 repo 沒有被探針篩檢涵蓋。人工檢查了 `chi-gs12/Hakka_ASR`，它是 large-v3 架構（mel 128 維，詞表 51,866）。
- 篩檢清單來自名稱關鍵字與 model card 的 `base_model` 宣告。沒有宣告基底、名稱又不含關鍵字的模型不會被找到。已刪除或設為私有的 repo 也查不到。
- 帳號歸屬裡標為「推定」與「未見關聯」的項目，依據只有公開頁面，沒有向當事人求證。
- 標案得標紀錄、分包或顧問關係沒有查到公開文件。

## 檔案位置

腳本在 `forensics/`，都以 HF repo id 或本機路徑為參數，快取位置由環境變數 `HF_HOME` 決定。

| 檔案 | 用途 |
|---|---|
| `lineage_lib.py` | 讀取 safetensors、分片 safetensors、PyTorch `.bin`（`weights_only=True`）、CTranslate2 `model.bin`，並統一成 HF 張量名稱 |
| `00_repo_metadata.py` | 匯出 repo 的檔案雜湊、commit 歷史、每個 commit 的檔案樹 |
| `01_enumerate_candidates.py` | 依帳號與關鍵字搜尋 Hub |
| `02_remote_fingerprint.py` | 用 HTTP Range 只抓 28 個探針張量做遠端篩檢，不需下載整個模型 |
| `03_compare_weights.py` | 兩個模型相對於 base 的逐張量距離與 delta cosine |
| `04_delta_vs_base.py` | 單一模型相對於 base 的逐張量 delta 範數與相同比例 |
| `05_delta_rank.py` | delta 的奇異值頻譜，用來分辨 LoRA 合併與全參數微調 |
| `06_summarise_screen.py` | 合併篩檢結果並輸出統計 |
| `07_collect_tables.py` | 把各組比較彙整成 `summary_pairs.csv` 與 `summary_delta_vs_base.csv` |
| `candidates_screen.txt` | 512 個候選與列入原因 |
| `candidates_posctrl_breeze25.txt` | 探針篩檢對照組的候選 |

`results/` 內容：

| 檔案 | 內容 |
|---|---|
| `delta__*.csv` 與 `.summary.json` | 逐張量 delta 範數。訓練量估計請讀 `delta__adi-pretrained__vs__openai-large-v2.csv` |
| `pair__*.csv` 與 `.summary.json` | 每一組模型的逐張量比較 |
| `summary_pairs.csv`、`summary_delta_vs_base.csv` | 各區塊彙整 |
| `screen_fingerprint.json`、`.csv` | 512 個候選的篩檢結果 |
| `screen_posctrl_target-breeze-asr-25.json`、`.csv` | 探針篩檢的正負對照 |
| `rank__adi-pretrained__vs__openai-large-v2.json` | delta 的奇異值統計 |
| `repo_metadata__*.json` | 各 repo 的雜湊與 commit 歷史 |
| `hf_search_hits.json`、`hf_base_model_filter_hits.json` | 搜尋原始結果 |

重現方式：

```bash
export HF_HOME=/path/to/hf-cache
python 00_repo_metadata.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0
python 04_delta_vs_base.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 --out results/delta__adi-pretrained__vs__openai-large-v2.csv
python 04_delta_vs_base.py adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 --out results/delta__adi-ct2__vs__openai-large-v2.csv
python 04_delta_vs_base.py Systran/faster-whisper-large-v2 --out results/delta__systran-ct2-large-v2__vs__openai-large-v2.csv
python 03_compare_weights.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 MediaTek-Research/Breeze-ASR-26 --out results/pair__adi-pretrained__breeze-asr-26.csv
python 02_remote_fingerprint.py --candidates candidates_screen.txt --out results/screen_fingerprint.json
python 06_summarise_screen.py results/screen_fingerprint.json --out results/screen_fingerprint
```

## 陷阱

- 區塊的「合併」值由範數大的張量主導。`enc_frontend` 與「全部」的合併值會被不變的正弦位置編碼壓低，判讀時請看 encoder 與 decoder 兩列。
- delta cosine 只有在兩邊的 delta 都遠大於儲存精度時才有意義。bfloat16 的捨入誤差約 0.1% 到 0.2%，float16 約 0.01%。
- 偏置與 LayerNorm 等小張量的 delta cosine 在無關模型之間也可能超過 0.7。判讀血緣請用合併值或二維權重矩陣的逐張量值，不要挑單一小張量。探針篩檢的 28 個探針裡有 24 個是這類小張量，所以篩檢的 cos_d 只用來排序與挑出候選，不直接與完整比較的數值對照。
- 探針篩檢只看 28 個張量，約 419 萬個參數。它用來找出值得完整比較的候選，表格裡的最終數字都來自完整比較。
- Hugging Face 快取會對相同內容去重。兩個 repo 若指到同一個 blob，代表檔案內容相同，這本身就是結論，不需要再算距離。
- 下載回來的 repo 視為不可信資料。所有腳本都只解析權重，不執行 repo 內的程式碼，執行時使用 `python -I`。
