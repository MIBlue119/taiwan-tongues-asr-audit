# Taiwan-Tongues-ASR-CE 示範語料辨識率評測

評測日期：2026-12-19 至 2026-12-20。所有數字都能用本目錄的程式和 `results/hyp/` 的原始輸出重算。

## 結論

在數位發展部自己公開的四份示範語料 `test.tsv` 上，用同一套解碼設定和同一套文字正規化比較四個模型：

| 語言（來源，N） | 指標 | whisper-large-v2 | Taiwan-Tongues-ASR-CE-v1.0 | Breeze-ASR-26 | Breeze-ASR-25 |
|---|---|---:|---:|---:|---:|
| 國語（Common Voice，1,267） | CER % | 7.71 [6.87, 8.60] | 18.52 [15.83, 21.46] | 11.74 [10.17, 13.53] | 8.23 [7.11, 9.47] |
| 台語（Common Voice，302） | CER % | 126.77 [96.71, 170.25] | 91.57 [85.55, 97.95] | 66.91 [60.66, 73.72] | 130.98 [120.80, 141.96] |
| 客語（合成語音，50） | CER % | 64.86 [60.02, 69.55] | 35.37 [32.11, 38.59] | 77.06 [69.99, 85.64] | 66.62 [62.02, 71.22] |
| 英語（Common Voice，267） | WER % | 12.99 [10.02, 16.35] | 15.00 [12.11, 18.12] | 35.02 [30.39, 39.87] | 11.18 [8.54, 14.23] |
| 英語（同上） | CER % | 7.06 [5.09, 9.31] | 8.59 [6.51, 10.86] | 29.21 [24.62, 34.07] | 6.23 [4.38, 8.40] |

方括號是以句為單位的 bootstrap 95% 信賴區間（10,000 次重抽）。每個數字受什麼限制，寫在下面四點，不要只看表。

1. 國語。數發部模型的 CER 是 18.52%，whisper-large-v2 是 7.71%。配對 bootstrap 的差是 +10.81 個百分點，區間 [+8.25, +13.61]，不含 0。差距有兩個來源。第一，數發部模型在 1,267 句裡有 24 句把國語音檔寫成通順但無關的英文，這 24 句貢獻了 1,927 個編輯中的 639 個。第二，排除這 24 句後它的 CER 仍是 12.63%，比 whisper-large-v2 高約 5 個百分點。這個行為經過查證是模型本身的行為，不是評測程式造成的，見「語言切換輸出的查證」。
2. 台語。四個模型的 CER 都在 66% 以上，其中兩個超過 100%。這個數字量到的主要不是聲學辨識能力。參考答案是台文漢字的詞條，平均 3.1 個字，例如「踮空龜」「徛琴」。模型多半輸出華語用字，一個字不同就是 20% 到 50% 的 CER，多輸出幾個字就超過 100%。Breeze-ASR-26 是台語專用模型，它的模型卡也寫明輸出華語漢字，所以 66.91% 是四者最低，但仍然很高。這一欄只適合看「誰比較會寫台文漢字」，不適合當台語辨識率。
3. 客語。數發部模型 35.37%，其他三個模型 64% 到 77%。這份語料 100% 是專案團隊自己的語音合成模型產生的，N 只有 50 句。參考答案是華語句子，不是客語漢字。所以這一欄量的是「把合成客語語音寫成華語句子」的能力。數發部模型領先約 30 個百分點，區間不含 0，補充樣本（訓練集抽 1,000 句）的結果相同（34.55% 對 62.17%）。但合成語音和數發部模型的訓練資料可能來自同一套合成系統，這個領先能不能推到真人客語，這份資料回答不了。
4. 英語。指標是 WER。給正確的 `<|en|>` 語言標記時，數發部模型 15.00%，whisper-large-v2 12.99%，配對差 +2.01 個百分點，區間 [+0.24, +3.78]。Breeze-ASR-25 最低，11.18%。Breeze-ASR-26 是台語專用模型，35.02%，其中 28 句直接輸出中文。數發部自己的程式對所有音檔一律送 `<|zh|>`。照那個設定跑，數發部模型幾乎不受影響（15.48%），whisper-large-v2 則有 42 句被翻成中文，WER 升到 27.66%。

排名不能當成模型好壞的總評。原因在「注意事項」。

## 跑之前寫下的預期，和實際結果

跑任何辨識之前，我把預期寫在 `results/expected_claim.txt`。對照如下。

| 預期 | 結果 |
|---|---|
| 國語：四個模型都在 5% 到 15%，數發部模型不比 whisper-large-v2 差 | 錯。數發部模型 18.52%，比 whisper-large-v2 高 10.81 個百分點 |
| 台語：whisper-large-v2、Breeze-ASR-25、Breeze-ASR-26 都高於 60% | 對。126.77%、130.98%、66.91% |
| 客語：數發部模型低於 15%，whisper-large-v2 高於 50% | 一半對。whisper-large-v2 64.86%，數發部模型 35.37%，比預期差 |
| 英語（`<|en|>`）：whisper-large-v2 的 WER 在 8% 到 15%，Breeze-ASR-25 接近，數發部模型和 Breeze-ASR-26 持平或較差 | 對。12.99%、11.18%、15.00%、35.02% |
| 英語（`<|zh|>`）：會聽語言標記的模型把英文翻成中文 | 對。whisper-large-v2 42 句，Breeze-ASR-26 217 句，數發部模型 1 句，Breeze-ASR-25 0 句 |

## 資料集

四份語料都在 Hugging Face 的 `adi-gov-tw` 底下。各 repo 沒有 `NOTICE.md`，也沒有 `validated.tsv`，實際結構是 `train.tsv`、`test.tsv`，加上 WebDataset 格式的 `train/*.tar`、`test/*.tar`。每筆資料在 tar 裡是同名的音檔、`.txt`、`.json`。

| 語言 | repo | revision | 來源 | test N | test 時數 | 參考答案的樣子 |
|---|---|---|---|---:|---:|---|
| 國語 | `Taiwan-Tongues-ASR-CE-dataset-zhtw-sample` | `ae716234c7188e2b87431b7c1a8a18036819b334` | Common Voice 22.0 zh-TW | 1,267 | 1.14 | 繁體中文短句，平均 8.2 字 |
| 台語 | `Taiwan-Tongues-ASR-CE-dataset-hokkien-sample` | `bd6f66281acd082d26cd5e40f8d6289e2adf40d1` | Common Voice 22.0 nan-tw | 302 | 0.21 | 台文漢字詞條加括號台羅，例如「道館（tō-kuán）」，平均 3.1 字 |
| 客語 | `Taiwan-Tongues-ASR-CE-dataset-hakka-sample` | `dc02f48233f7067951557f2ac4e192f8b176f247` | 專案團隊自研語音合成 | 50 | 0.12 | 華語句子，平均 26.2 字 |
| 英語 | `Taiwan-Tongues-ASR-CE-dataset-en-sample` | `c4419abb693bc73f376853e1b407dc51e8b60304` | Common Voice 22.0 en | 267 | 0.44 | 英文句子，共 2,487 詞 |

四個測試集都很小，全部跑完，沒有抽樣。

真人錄音和合成語音在這批資料裡是按語言分開的。國語、台語、英語 100% 是 Common Voice，客語 100% 是合成語音，`test.tsv` 的 `synthetic` 欄全部是 `true`。所以「Common Voice 對合成」的比較和「語言」完全重疊，沒有辦法在同一個語言內比較兩種來源。

客語測試集只有 50 句，信賴區間很寬。我另外從每個語言的 `train.tsv` 用固定亂數種子（20261219）各抽 1,000 句當補充樣本，抽到的 ID 存在 `results/sampled_ids/`。各 repo 的 README 寫明數發部模型「並不基於本示範語料集訓練」，所以拿 train 當測試資料和拿 test 沒有本質差別，但這一點只有數發部的說法，我沒有辦法獨立證實。

英語的 `train.tsv` 和 `test.tsv` 有少數列用 CSV 引號包住句子。`download.py` 會還原，還原後和 tar 裡的 `.txt` 完全一致。

## 模型

| 代號 | Hugging Face repo | revision | 格式 |
|---|---|---|---|
| whisper-large-v2 | `openai/whisper-large-v2` | `ae4642769ce2ad8fc292556ccea8e901f1530655` | transformers，本地轉成 CTranslate2 float16 |
| taiwan-tongues-v1.0 | `adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0` | `377a5ad846a925b37caea7e4f3973181b76671d0` | CTranslate2 float16，直接使用 |
| breeze-asr-26 | `MediaTek-Research/Breeze-ASR-26` | `7b992682e7f5ceedd0a41ebec240f01ba469d19e` | transformers，本地轉成 CTranslate2 float16 |
| breeze-asr-25 | `MediaTek-Research/Breeze-ASR-25` | `cffe7ccb404d025296a00758d0a33468bec3a9d0` | transformers，本地轉成 CTranslate2 float16 |

數發部的推論模型 repo 只有一個 `model.bin`，是單一多語模型，不是每個語言一個。上游程式（commit `c4b2c275ab46b2ba85cac9c3a54c1d11849ca4b0`）的 `evaluate_asr.py` 和 `api/file_asr.py` 都載入同一個 `models/` 目錄。

`adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0`（revision `44a55e62fef44a5508ad146ca6120e850a98ecaf`）是「供微調用」的 transformers 檢查點。我把它用同樣的方式轉成 CTranslate2 float16，得到的 `model.bin` 和推論模型 repo 的 `model.bin` 的 SHA-256 完全相同（`69dd94eda9f4bbfe56f1d11d5074e7798ad9ba30c8fa336b539dbc94dba6ef00`）。兩個 repo 是同一組權重的兩種格式，所以它沒有另外一欄。

四個模型的 tokenizer 都是 Whisper large-v2 的 51,865 個 token，`<|zh|>` 是 50260，`<|transcribe|>` 是 50359，沒有 `<|nan|>`、`<|hak|>`、`<|yue|>`。數發部模型的 `tokenizer.json` 和 whisper-large-v2 的逐位元組相同。

### 每個模型在每個語言用的語言標記

| 設定 | 國語 | 台語 | 客語 | 英語 |
|---|---|---|---|---|
| `common`（主要結果），四個模型相同 | `<|zh|>` | `<|zh|>` | `<|zh|>` | `<|en|>` |
| `upstream`（數發部程式的做法），四個模型相同 | `<|zh|>` | `<|zh|>` | `<|zh|>` | `<|zh|>` |
| `hf-card`（Breeze-ASR-25 模型卡的用法） | 不指定，模型自己偵測 | 同左 | 同左 | 同左 |

任務標記一律是 `<|transcribe|>`。

為什麼台語、客語用 `<|zh|>`。Whisper large-v2 的詞表沒有台語和客語的語言標記。數發部自己的程式也只送 `zh`：`evaluate_asr.py` 把 `language="zh"` 寫死，`api/file_asr.py` 只接受 `zh` 和 `id`，其他代碼一律退回 `zh`。英語也一樣會被退回 `zh`。所以 `upstream` 設定對英語送 `<|zh|>`，這是數發部程式實際會做的事。`common` 設定對英語送 `<|en|>`，這是 Whisper 的正確用法。兩種都報。

Breeze-ASR-26 的模型卡沒有提供推論程式碼，也沒有指定語言標記。Breeze-ASR-25 的模型卡用 transformers pipeline，不指定語言。兩者的 `generation_config.json` 和 whisper-large-v2 一樣，都沒有預設語言或任務。所以主要結果裡它們和其他模型用相同的標記，另外用模型卡的 pipeline 跑一個子集當對照，見「後端檢查」。

## 方法

### 解碼

所有模型都轉成 CTranslate2 float16，用 faster-whisper 1.2.1 跑。音檔用同一個函式（`faster_whisper.audio.decode_audio`，PyAV）解成 16 kHz 單聲道。一次解一句，不做批次。

| 設定 | beam | temperature | VAD | 前文條件 | prompt | 用途 |
|---|---:|---|---|---|---|---|
| `common` | 5 | 0，不回退 | 關 | 關 | 無 | 主要結果 |
| `upstream` | 5 | faster-whisper 預設回退（0 到 1.0） | 開 | 開 | 空字串 | 照 `evaluate_asr.py` 的參數 |

兩種設定都保留時間戳標記，這是 faster-whisper 的預設，也是上游的做法。`api/file_asr.py` 和 `evaluate_asr.py` 只差在前文條件一開一關。測試集音檔最長 21.7 秒，補充樣本最長 27.1 秒，都在單一 30 秒視窗內，前文條件不會生效。

`common` 設定不做 temperature 回退。回退機制會在模型輸出重複或低信心時重試，等於幫容易幻覺的模型補救。主要結果不補救，`upstream` 結果有補救，兩者的差就是補救的效果。

`upstream` 設定只跑測試集，沒有跑補充樣本。

### 文字正規化

主要結果用的正規化（`textnorm.normalize_common`），對參考答案和每個模型的輸出做完全相同的處理：

1. 刪掉括號內不含漢字的註記。台語參考答案每一句都帶括號台羅，例如「有應公（iú-ìng-kong | Ū-ìng-kong）」。沒有模型會輸出這種格式。不刪的話分母大半是台羅字母，四個模型的 CER 會擠在 91% 到 102% 之間，分不出差異（`summary.json` 的 `common_rawref`）。
2. Unicode NFKC。
3. OpenCC `s2tw` 簡體轉繁體。選 `s2tw` 不選 `s2twp`，因為 `s2twp` 會改寫詞彙（例如「軟件」變「軟體」），那會改掉模型實際說出的字。`s2tw` 只換字形，數發部的程式也用 `s2tw`。
4. 轉小寫。
5. 刪掉所有標點、符號、空白、控制字元（Unicode 類別 P、S、Z、C）。

`s2tw` 套在已經是繁體的文字上會把一些字併在一起，例如「台」變「臺」、「只」變「隻」、「里」變「裡」。參考答案和輸出都做同樣的轉換，所以這些字寫哪一個都算對。這對所有模型一樣寬鬆。

英語先過 Whisper 的 `EnglishTextNormalizer`（transformers 4.57.6 內建，拼字對照表是 `openai/whisper-large-v2` 的 `normalizer.json`，複製為 `english_spelling.json`）。它會轉小寫、去標點、展開縮寫、把數字寫成阿拉伯數字、把英式拼法改成美式。WER 用空白切詞計算。英語的 CER 是在同一份正規化文字上再套上面的步驟 2 到 5，所以不含空白，和其他語言同一個算法。

第二組數字用數發部自己的後處理（`textnorm.normalize_ministry_*`，照 `evaluate_asr.py` 和 `cer.py` 重寫）：

- 模型輸出：固定詞替換、`s2tw`、`cn2an` 把中文數字轉阿拉伯數字、去標點、NFKC、小寫。
- 計分前兩邊都做 `cer.py` 的 `clean_text`：「她」「它」改「他」、「臺」改「台」、「得」改「的」、阿拉伯數字轉回中文數字、只留漢字和英文字母、小寫。
- 參考答案同樣先刪括號台羅，否則台語沒有意義。

這組數字報兩種算法。「ministry」是用上面的文字算語料層級的 Levenshtein CER。「ministry_upstream」完全照 `cer.py`：用 `difflib.SequenceMatcher` 的 opcode 數錯誤（這不是最小編輯距離），取每句 CER 的平均，輸出是空字串的句子不計分。

### 指標

CER 和 WER 都是語料層級：編輯數總和除以參考長度總和。編輯距離用 rapidfuzz 4.0.1，並用 jiwer 4.0.0 交叉檢查，兩者差異小於 1e-9。信賴區間是以句為單位的百分位 bootstrap，10,000 次，種子 20261219。模型之間的差用配對 bootstrap，兩個模型抽同一批句子。

## 結果

### 測試集，`common` 設定（主要結果）

句數、時數和參考長度：

| 語言 | 來源 | N | 音檔時數 | 參考字元數 (common) | 參考詞數 (WER) |
|---|---|---:|---:|---:|---:|
| 國語 (zhtw) | common_voice | 1267 | 1.14 | 10404 | – |
| 台語 (hokkien) | common_voice | 302 | 0.21 | 949 | – |
| 客語 (hakka) | tts_synthetic | 50 | 0.12 | 1312 | – |
| 英語 (en) | common_voice | 267 | 0.44 | 11327 | 2487 |

英語 WER %，方括號是 95% 信賴區間：

| 模型 | 英語 |
|---|---:|
| openai/whisper-large-v2 | 12.99 [10.02, 16.35] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 15.00 [12.11, 18.12] |
| MediaTek-Research/Breeze-ASR-26 | 35.02 [30.39, 39.87] |
| MediaTek-Research/Breeze-ASR-25 | 11.18 [8.54, 14.23] |

CER %，主要正規化，方括號是 95% 信賴區間：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 7.71 [6.87, 8.60] | 126.77 [96.71, 170.25] | 64.86 [60.02, 69.55] | 7.06 [5.09, 9.31] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 18.52 [15.83, 21.46] | 91.57 [85.55, 97.95] | 35.37 [32.11, 38.59] | 8.59 [6.51, 10.86] |
| MediaTek-Research/Breeze-ASR-26 | 11.74 [10.17, 13.53] | 66.91 [60.66, 73.72] | 77.06 [69.99, 85.64] | 29.21 [24.62, 34.07] |
| MediaTek-Research/Breeze-ASR-25 | 8.23 [7.11, 9.47] | 130.98 [120.80, 141.96] | 66.62 [62.02, 71.22] | 6.23 [4.38, 8.40] |

國語和英語的數字量的是辨識品質，限制它的是短句沒有上下文時的同音字，以及下一節的語言切換輸出。台語的數字被正字法不一致限制。客語的數字被合成語音和參考答案是華語這兩件事限制。

### 測試集，數發部的後處理

CER %，數發部後處理，語料層級 Levenshtein：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 7.25 [6.44, 8.09] | 127.07 [96.74, 171.75] | 64.63 [59.89, 69.22] | 7.52 [5.57, 9.76] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 18.99 [16.32, 21.92] | 92.04 [85.91, 98.48] | 35.44 [32.17, 38.69] | 8.53 [6.51, 10.72] |
| MediaTek-Research/Breeze-ASR-26 | 11.75 [10.18, 13.54] | 66.77 [60.62, 73.50] | 77.44 [70.40, 86.01] | 29.13 [24.69, 33.81] |
| MediaTek-Research/Breeze-ASR-25 | 7.49 [6.42, 8.71] | 129.83 [119.65, 140.97] | 66.31 [61.81, 70.83] | 6.28 [4.42, 8.47] |

CER %，完全照 `cer.py` 的算法（difflib、每句平均、空輸出不計）：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 8.27 | 141.81 | 66.76 | 8.63 |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 19.80 | 98.81 | 36.98 | 9.44 |
| MediaTek-Research/Breeze-ASR-26 | 12.72 | 71.94 | 82.40 | 29.25 |
| MediaTek-Research/Breeze-ASR-25 | 8.19 | 143.70 | 68.85 | 6.90 |

兩種正規化的排名相同。用數發部自己的後處理，數發部模型的國語 CER 是 18.99%，whisper-large-v2 是 7.25%。

### 測試集，`upstream` 設定（VAD 開、temperature 回退）

這是照數發部 `evaluate_asr.py` 的解碼參數跑四個模型。英語一欄四個模型都送 `<|zh|>`。

英語 WER %，方括號是 95% 信賴區間：

| 模型 | 英語 |
|---|---:|
| openai/whisper-large-v2 | 27.66 [22.90, 32.66] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 15.48 [12.75, 18.46] |
| MediaTek-Research/Breeze-ASR-26 | 91.23 [87.28, 95.26] |
| MediaTek-Research/Breeze-ASR-25 | 10.90 [8.39, 13.73] |

CER %，主要正規化，方括號是 95% 信賴區間：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 7.65 [6.81, 8.51] | 104.43 [96.79, 113.09] | 66.16 [61.27, 71.11] | 24.04 [18.99, 29.27] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 16.98 [14.57, 19.58] | 84.40 [79.88, 88.89] | 35.52 [32.21, 38.79] | 9.08 [6.98, 11.40] |
| MediaTek-Research/Breeze-ASR-26 | 8.96 [7.94, 10.05] | 66.28 [60.53, 72.01] | 74.16 [68.75, 79.36] | 88.88 [85.23, 92.27] |
| MediaTek-Research/Breeze-ASR-25 | 7.96 [7.03, 8.92] | 116.65 [107.97, 125.85] | 65.70 [61.36, 69.99] | 6.31 [4.42, 8.49] |

CER %，數發部後處理，語料層級 Levenshtein：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 7.27 [6.47, 8.09] | 104.25 [96.67, 112.91] | 66.08 [61.33, 70.92] | 24.37 [19.28, 29.63] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 17.43 [15.00, 20.00] | 85.03 [80.48, 89.64] | 35.67 [32.37, 39.00] | 9.06 [7.01, 11.35] |
| MediaTek-Research/Breeze-ASR-26 | 8.87 [7.86, 9.94] | 65.71 [60.17, 71.44] | 74.39 [69.00, 79.55] | 89.06 [85.41, 92.48] |
| MediaTek-Research/Breeze-ASR-25 | 7.21 [6.34, 8.11] | 115.71 [107.04, 125.00] | 65.47 [61.21, 69.68] | 6.33 [4.43, 8.52] |

temperature 回退讓 Breeze-ASR-26 的國語 CER 從 11.74% 降到 8.96%，數發部模型從 18.52% 降到 16.98%。國語、台語、客語的排名都不變。

### 依音檔來源

Common Voice 一欄是國語加台語合併計算，合成語音一欄就是客語。合併的數字被字數多的語言主導，參考價值有限，放在這裡是因為有人會問。

| 模型 | common_voice | tts_synthetic | overall |
|---|---:|---:|---:|
| openai/whisper-large-v2 | 17.66 [14.74, 21.64] | 64.86 [60.02, 69.55] | 22.55 [19.50, 26.22] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 24.63 [22.04, 27.44] | 35.37 [32.11, 38.59] | 25.74 [23.33, 28.27] |
| MediaTek-Research/Breeze-ASR-26 | 16.35 [14.75, 18.14] | 77.06 [69.99, 85.64] | 22.64 [20.29, 25.14] |
| MediaTek-Research/Breeze-ASR-25 | 18.49 [16.71, 20.34] | 66.62 [62.02, 71.22] | 23.47 [21.37, 25.67] |

### 錯誤型態和離群句

「錯誤率 >100%」是單句的編輯數超過參考長度，通常是模型多輸出了一串字。英語列以詞計算。

| 模型 | 語言 | sub | del | ins | 完全正確句數 | 空輸出 | 錯誤率>100% 句數 | 平均句錯誤率 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| openai/whisper-large-v2 | 國語 | 744 | 28 | 30 | 879/1267 | 0 | 1 | 8.66 |
| openai/whisper-large-v2 | 台語 | 790 | 20 | 393 | 6/302 | 1 | 53 | 141.18 |
| openai/whisper-large-v2 | 客語 | 716 | 41 | 94 | 0/50 | 0 | 0 | 64.94 |
| openai/whisper-large-v2 | 英語 (詞) | 222 | 38 | 63 | 148/267 | 1 | 4 | 13.22 |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 國語 | 1379 | 31 | 517 | 688/1267 | 0 | 29 | 19.43 |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 台語 | 741 | 12 | 116 | 16/302 | 0 | 36 | 98.13 |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 客語 | 337 | 34 | 93 | 0/50 | 0 | 0 | 35.64 |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 英語 (詞) | 272 | 42 | 59 | 129/267 | 0 | 4 | 15.06 |
| MediaTek-Research/Breeze-ASR-26 | 國語 | 775 | 28 | 418 | 825/1267 | 0 | 15 | 12.73 |
| MediaTek-Research/Breeze-ASR-26 | 台語 | 516 | 23 | 96 | 46/302 | 0 | 31 | 71.88 |
| MediaTek-Research/Breeze-ASR-26 | 客語 | 810 | 70 | 131 | 0/50 | 0 | 2 | 77.20 |
| MediaTek-Research/Breeze-ASR-26 | 英語 (詞) | 356 | 402 | 113 | 90/267 | 0 | 9 | 33.49 |
| MediaTek-Research/Breeze-ASR-25 | 國語 | 715 | 30 | 111 | 891/1267 | 0 | 6 | 8.89 |
| MediaTek-Research/Breeze-ASR-25 | 台語 | 803 | 13 | 427 | 8/302 | 0 | 98 | 145.37 |
| MediaTek-Research/Breeze-ASR-25 | 客語 | 739 | 33 | 102 | 0/50 | 0 | 0 | 66.47 |
| MediaTek-Research/Breeze-ASR-25 | 英語 (詞) | 184 | 42 | 52 | 156/267 | 1 | 3 | 11.47 |

台語有很多句超過 100%，因為參考答案只有 2 到 4 個字，模型多寫幾個字就超過。whisper-large-v2 在台語有一句輸出空字串。空輸出算全錯，沒有被跳過。

### 語言切換輸出

定義。參考答案是漢字，模型輸出經正規化後不是空的，但一個漢字都沒有。英語反過來，輸出有一半以上是漢字、假名或韓文。

語言切換句數，以及排除這些句子後的錯誤率（國語、台語、客語是 CER，英語是 WER）：

| 模型 | 語言 | 語言切換句數 / N | 這些句子貢獻的編輯數 / 全部編輯數 | 全部句子 % | 排除語言切換句 % [95% CI] |
|---|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 國語 | 0 / 1267 | 0 / 802 | 7.71 | 7.71 [6.87, 8.60] |
| openai/whisper-large-v2 | 台語 | 8 / 302 | 42 / 1203 | 126.77 | 125.11 [94.38, 171.24] |
| openai/whisper-large-v2 | 客語 | 0 / 50 | 0 / 851 | 64.86 | 64.86 [60.02, 69.55] |
| openai/whisper-large-v2 | 英語 | 0 / 267 | 0 / 323 | 12.99 | 12.99 [10.02, 16.35] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 國語 | 24 / 1267 | 639 / 1927 | 18.52 | 12.63 [11.48, 13.84] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 台語 | 17 / 302 | 116 / 869 | 91.57 | 82.93 [78.61, 87.22] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 客語 | 0 / 50 | 0 / 464 | 35.37 | 35.37 [32.11, 38.59] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 英語 | 0 / 267 | 0 / 373 | 15.00 | 15.00 [12.11, 18.12] |
| MediaTek-Research/Breeze-ASR-26 | 國語 | 0 / 1267 | 0 / 1221 | 11.74 | 11.74 [10.17, 13.53] |
| MediaTek-Research/Breeze-ASR-26 | 台語 | 3 / 302 | 17 / 635 | 66.91 | 65.61 [59.59, 72.22] |
| MediaTek-Research/Breeze-ASR-26 | 客語 | 0 / 50 | 0 / 1011 | 77.06 | 77.06 [69.99, 85.64] |
| MediaTek-Research/Breeze-ASR-26 | 英語 | 28 / 267 | 252 / 871 | 35.02 | 27.80 [23.52, 32.15] |
| MediaTek-Research/Breeze-ASR-25 | 國語 | 2 / 1267 | 49 / 856 | 8.23 | 7.77 [6.86, 8.76] |
| MediaTek-Research/Breeze-ASR-25 | 台語 | 72 / 302 | 488 / 1243 | 130.98 | 96.67 [89.67, 104.02] |
| MediaTek-Research/Breeze-ASR-25 | 客語 | 0 / 50 | 0 / 874 | 66.62 | 66.62 [62.02, 71.22] |
| MediaTek-Research/Breeze-ASR-25 | 英語 | 0 / 267 | 0 / 278 | 11.18 | 11.18 [8.54, 14.23] |

### 數發部模型和其他模型的配對差

正值表示數發部模型的錯誤率較高。數發部模型減去對照模型，單位是百分點（英語是 WER），方括號是配對 bootstrap 95% 區間：

| 對照模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | +10.81 [+8.25, +13.61] | -35.19 [-78.59, -5.05] | -29.50 [-34.92, -24.02] | +2.01 [+0.24, +3.78] |
| MediaTek-Research/Breeze-ASR-26 | +6.79 [+3.87, +9.86] | +24.66 [+16.81, +32.17] | -41.69 [-50.79, -34.07] | -20.02 [-24.68, -15.65] |
| MediaTek-Research/Breeze-ASR-25 | +10.29 [+7.70, +13.11] | -39.41 [-50.16, -29.17] | -31.25 [-36.45, -26.13] | +3.82 [+1.84, +5.78] |

### 補充樣本：訓練集各抽 1,000 句，`common` 設定

句數、時數和參考長度：

| 語言 | 來源 | N | 音檔時數 | 參考字元數 (common) | 參考詞數 (WER) |
|---|---|---:|---:|---:|---:|
| 國語 (zhtw) | common_voice | 1000 | 0.90 | 8126 | – |
| 台語 (hokkien) | common_voice | 1000 | 0.74 | 3397 | – |
| 客語 (hakka) | tts_synthetic | 1000 | 2.40 | 25948 | – |
| 英語 (en) | common_voice | 1000 | 1.60 | 42105 | 9324 |

英語 WER %，方括號是 95% 信賴區間：

| 模型 | 英語 |
|---|---:|
| openai/whisper-large-v2 | 8.64 [7.58, 9.76] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 11.87 [10.74, 13.02] |
| MediaTek-Research/Breeze-ASR-26 | 35.50 [31.87, 39.67] |
| MediaTek-Research/Breeze-ASR-25 | 7.60 [6.69, 8.57] |

CER %，主要正規化，方括號是 95% 信賴區間：

| 模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 7.37 [6.48, 8.29] | 90.55 [87.38, 94.08] | 62.17 [61.01, 63.39] | 4.55 [3.85, 5.30] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 20.22 [17.38, 23.44] | 91.05 [87.61, 94.69] | 34.55 [33.56, 35.55] | 6.64 [5.88, 7.45] |
| MediaTek-Research/Breeze-ASR-26 | 12.21 [10.37, 14.33] | 67.74 [64.52, 71.22] | 75.50 [73.86, 77.34] | 26.75 [24.21, 29.37] |
| MediaTek-Research/Breeze-ASR-25 | 7.93 [6.90, 9.03] | 118.25 [112.91, 123.81] | 64.14 [62.97, 65.32] | 3.87 [3.31, 4.48] |

語言切換句數，以及排除這些句子後的錯誤率（國語、台語、客語是 CER，英語是 WER）：

| 模型 | 語言 | 語言切換句數 / N | 這些句子貢獻的編輯數 / 全部編輯數 | 全部句子 % | 排除語言切換句 % [95% CI] |
|---|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | 國語 | 0 / 1000 | 0 / 599 | 7.37 | 7.37 [6.48, 8.29] |
| openai/whisper-large-v2 | 台語 | 15 / 1000 | 67 / 3076 | 90.55 | 89.47 [86.43, 92.92] |
| openai/whisper-large-v2 | 客語 | 0 / 1000 | 0 / 16133 | 62.17 | 62.17 [61.01, 63.39] |
| openai/whisper-large-v2 | 英語 | 0 / 1000 | 0 / 806 | 8.64 | 8.64 [7.58, 9.76] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 國語 | 18 / 1000 | 446 / 1643 | 20.22 | 14.98 [13.36, 16.76] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 台語 | 51 / 1000 | 442 / 3093 | 91.05 | 81.87 [79.79, 83.91] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 客語 | 0 / 1000 | 0 / 8964 | 34.55 | 34.55 [33.56, 35.55] |
| adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 | 英語 | 0 / 1000 | 0 / 1107 | 11.87 | 11.87 [10.74, 13.02] |
| MediaTek-Research/Breeze-ASR-26 | 國語 | 0 / 1000 | 0 / 992 | 12.21 | 12.21 [10.37, 14.33] |
| MediaTek-Research/Breeze-ASR-26 | 台語 | 4 / 1000 | 11 / 2301 | 67.74 | 67.59 [64.29, 71.11] |
| MediaTek-Research/Breeze-ASR-26 | 客語 | 0 / 1000 | 0 / 19592 | 75.50 | 75.50 [73.86, 77.34] |
| MediaTek-Research/Breeze-ASR-26 | 英語 | 141 / 1000 | 1380 / 3310 | 35.50 | 24.04 [21.22, 27.32] |
| MediaTek-Research/Breeze-ASR-25 | 國語 | 4 / 1000 | 45 / 644 | 7.93 | 7.39 [6.51, 8.31] |
| MediaTek-Research/Breeze-ASR-25 | 台語 | 183 / 1000 | 1372 / 4017 | 118.25 | 90.43 [87.61, 93.35] |
| MediaTek-Research/Breeze-ASR-25 | 客語 | 0 / 1000 | 0 / 16643 | 64.14 | 64.14 [62.97, 65.32] |
| MediaTek-Research/Breeze-ASR-25 | 英語 | 0 / 1000 | 0 / 709 | 7.60 | 7.60 [6.69, 8.57] |

數發部模型減去對照模型，單位是百分點（英語是 WER），方括號是配對 bootstrap 95% 區間：

| 對照模型 | 國語 | 台語 | 客語 | 英語 |
|---|---:|---:|---:|---:|
| openai/whisper-large-v2 | +12.85 [+10.05, +15.96] | +0.50 [-4.10, +4.78] | -27.63 [-28.74, -26.54] | +3.23 [+2.41, +4.06] |
| MediaTek-Research/Breeze-ASR-26 | +8.01 [+4.73, +11.61] | +23.31 [+19.15, +27.46] | -40.96 [-42.83, -39.30] | -23.63 [-27.80, -19.96] |
| MediaTek-Research/Breeze-ASR-25 | +12.29 [+9.54, +15.40] | -27.20 [-33.00, -21.78] | -29.59 [-30.74, -28.50] | +4.27 [+3.44, +5.10] |

補充樣本和測試集的結論一致。客語的區間從 ±3 個百分點縮到 ±1。台語在補充樣本上，數發部模型和 whisper-large-v2 沒有可測量的差（+0.50，區間 [−4.10, +4.78]）。測試集上的 −35 個百分點來自 whisper-large-v2 少數幾句很長的幻覺，區間是 [−78.59, −5.05]，不穩定。

## 語言切換輸出的查證

數發部模型在國語測試集有 24 句輸出英文。例子：

| 參考答案 | 數發部模型輸出 | whisper-large-v2 輸出 |
|---|---|---|
| 他們衝進來了 | tamil taunting rider | 他們衝進來了 |
| 本局不克派員出席 | banjubikar payuan's oshi | 本局不客派員出席 |
| 原本組織內成員也會改變工作內容 | rubin's origination during the earthquake had been mounted on the railroad | 原本組織內的成員也會改變工作內容 |
| 我無法登入 | what was that then | 我无法登录。 |

有些輸出像是把國語發音用英文拼出來（「本局不克派員」變成 banjubikar payuan）。

`diagnose_langswitch.py` 對這 24 句和 24 句固定種子抽出的對照句做了下面的檢查，結果在 `results/langswitch_diagnosis.taiwan-tongues-v1.0.zhtw.test.json`。

| 檢查 | 24 句切換句中仍輸出非漢字的句數 | 24 句對照句 |
|---|---:|---:|
| 重跑一次主要設定 | 24（24 句輸出逐字相同） | 0 |
| 繞過 faster-whisper，直接呼叫 CTranslate2，手動給 `[50258, 50260, 50359]` | 24 | 0 |
| 同一個 `model.bin` 用 float32 計算 | 24 | 0 |
| prompt 不含時間戳 | 24 | 0 |
| greedy（beam 1） | 24 | 0 |
| 不指定語言，讓模型自己偵測 | 24（24 句都偵測為 zh） | 0 |
| `evaluate_asr.py` 的設定（VAD、temperature 回退） | 16 | 0 |
| `api/file_asr.py` 的設定 | 16 | 0 |
| `pretrained-v1.0` 檢查點轉成 CTranslate2 | 24（輸出和推論模型逐字相同） | 0 |
| `pretrained-v1.0` 檢查點用 transformers `generate`（beam 5、`language="zh"`） | 8 | 0 |
| whisper-large-v2，主要設定 | 0 | 0 |

讀法：

- 送進解碼器的 prompt 是 `<|startoftranscript|><|zh|><|transcribe|>`，token id `[50258, 50260, 50359]`。語言標記和任務標記都正確。
- 模型自己的語言辨識對這 24 句給 `<|zh|>` 的平均機率是 0.9996，給 `<|en|>` 的是 0.0001。模型知道這是中文，解碼器仍然寫出英文。
- 這不是 float16 量化造成的，也不是 faster-whisper 的包裝造成的。
- 數發部自己的解碼設定救回 24 句中的 8 句，靠的是 temperature 回退。整個測試集在 `upstream` 設定下仍有 18 句切換（上一節的表是 `common` 設定的 24 句）。
- 同一組權重用 transformers 解碼只剩 8 句。兩個解碼器的 beam search 實作不同，這些句子的中文假設和英文假設分數很接近，所以結果會隨實作改變。數發部自己發佈和使用的是 CTranslate2 格式，所以主要結果用 CTranslate2。
- 和音檔長度、開頭靜音、音量沒有明顯關係。切換句平均 3.08 秒、開頭靜音 0.64 秒、音量 −21.5 dBFS。對照句是 3.33 秒、0.62 秒、−22.8 dBFS。
- 24 句都標成 zh-TW，沒有落在 locale 空白的 26 句裡。
- 和語者有關。24 句來自 14 位語者，其中一位（`client_id` 開頭 `5d304e74`）在自己的 43 句裡佔了 10 句。

除了整句切換，數發部模型還有句中夾英文的輸出，例如「規則是不是真的」寫成「規則 superstition」。這類句子含漢字，沒有算進 24 句。

其他模型也有同類行為，只是發生在不同語言。Breeze-ASR-25 在台語測試集有 72 句輸出非漢字。Breeze-ASR-26 在英語有 28 句輸出中文。whisper-large-v2 在台語有 8 句。

## 洩漏檢查

`leakage.py` 比對每個語言的 `test.tsv` 和 `train.tsv`，結果在 `results/leakage.json`。

| 語言 | test 音檔也在 train | test 句子文字也在 train | test 語者也在 train |
|---|---:|---:|---:|
| 國語 | 0 / 1,267 | 1,225 / 1,267 | 385 / 387 位語者，涵蓋 1,265 句 |
| 台語 | 0 / 302 | 116 / 302（正規化後 141） | 67 / 67 位語者，涵蓋 302 句 |
| 客語 | 0 / 50 | 1 / 50 | 沒有語者欄位，全部是同一套合成系統 |
| 英語 | 0 / 267 | 73 / 267 | 0 / 267 位語者 |

國語和台語的 train 和 test 不是按語者或句子切開的。同一批人唸同一批句子，只是不同的錄音檔。如果有人用這份 `train.tsv` 微調再用 `test.tsv` 評估，分數會偏樂觀。

這對本評測的影響：

- 數發部的 README 說模型不是用這份示範語料訓練的。我沒有訓練資料清單，無法驗證。
- 國語、台語、英語都來自 Common Voice 22.0。任何用過 Common Voice 的模型都可能看過這些句子或語者。Breeze-ASR-25 的模型卡寫明訓練資料包含 Common Voice 17 英語，中文部分全部是合成語音。Breeze-ASR-26 的模型卡寫訓練資料是約一萬小時的合成台語。Whisper 的訓練資料沒有公開清單。
- 如果數發部模型看過這些資料，它的國語分數應該更好才對。它實際上比沒有微調的 whisper-large-v2 差，所以洩漏不是國語結果的解釋。

## 後端檢查

transformers 的參考執行只跑每個語言測試集的前 50 句（依 ID 排序）。原本要跑整個測試集，但這台機器的 GPU 和其他工作共用，transformers float32 每句要 2 到 10 秒，所以縮成子集。

主要結果只用一個後端（CTranslate2 float16 加 faster-whisper）。下面的對照是要確認轉檔沒有把模型弄壞，並且看 Breeze-ASR-25 照模型卡的方式跑會不會不同。

### 相同語言標記、beam 5：CTranslate2 float16（`common`）對 transformers float32（`hf-matched`）

| 模型 | 語言 | 句數 | 正規化後輸出相同 | 錯誤率 % CTranslate2 | 錯誤率 % transformers | 失控輸出句數 CTranslate2 / transformers | 排除失控句後 % CTranslate2 / transformers | 語言切換句數 CTranslate2 / transformers |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| whisper-large-v2 | 國語（CER） | 50 | 45 | 6.85 | 5.84 | 0 / 0 | 6.85 / 5.84 | 0 / 0 |
| whisper-large-v2 | 台語（CER） | 50 | 24 | 101.84 | 111.66 | 0 / 0 | 101.84 / 111.66 | 2 / 2 |
| whisper-large-v2 | 客語（CER） | 50 | 11 | 64.86 | 64.41 | 0 / 0 | 64.86 / 64.41 | 0 / 0 |
| whisper-large-v2 | 英語（WER） | 50 | 43 | 7.42 | 102.09 | 0 / 1 | 7.45 / 5.77 | 0 / 0 |
| breeze-asr-26 | 國語（CER） | 50 | 39 | 7.11 | 294.16 | 0 / 5 | 7.51 / 9.25 | 0 / 0 |
| breeze-asr-26 | 台語（CER） | 50 | 32 | 74.85 | 530.06 | 0 / 5 | 72.00 / 74.67 | 0 / 0 |
| breeze-asr-26 | 客語（CER） | 50 | 11 | 77.06 | 142.00 | 0 / 5 | 72.66 / 74.19 | 0 / 0 |
| breeze-asr-26 | 英語（WER） | 50 | 29 | 28.54 | 64.04 | 0 / 2 | 27.18 / 24.76 | 4 / 5 |
| breeze-asr-25 | 國語（CER） | 50 | 49 | 5.08 | 5.33 | 0 / 0 | 5.08 / 5.33 | 0 / 0 |
| breeze-asr-25 | 台語（CER） | 50 | 24 | 124.54 | 269.33 | 0 / 1 | 124.84 / 134.78 | 11 / 12 |
| breeze-asr-25 | 客語（CER） | 50 | 20 | 66.62 | 67.07 | 0 / 0 | 66.62 / 67.07 | 0 / 0 |
| breeze-asr-25 | 英語（WER） | 50 | 49 | 6.50 | 6.73 | 0 / 0 | 6.50 / 6.73 | 0 / 0 |
| taiwan-tongues-pretrained-v1.0 | 國語（CER） | 50 | 40 | 9.39 | 11.42 | 0 / 0 | 9.39 / 11.42 | 0 / 0 |
| taiwan-tongues-pretrained-v1.0 | 台語（CER） | 50 | 28 | 95.09 | 90.80 | 0 / 0 | 95.09 / 90.80 | 2 / 1 |
| taiwan-tongues-pretrained-v1.0 | 客語（CER） | 50 | 32 | 35.37 | 35.59 | 0 / 0 | 35.37 / 35.59 | 0 / 0 |
| taiwan-tongues-pretrained-v1.0 | 英語（WER） | 50 | 46 | 11.14 | 9.51 | 0 / 0 | 11.14 / 9.51 | 0 / 0 |

### Breeze-ASR-25 模型卡的 pipeline（`hf-card`，不指定語言）對 `common`

| 模型 | 語言 | 句數 | 正規化後輸出相同 | 錯誤率 % CTranslate2 | 錯誤率 % transformers | 失控輸出句數 CTranslate2 / transformers | 排除失控句後 % CTranslate2 / transformers | 語言切換句數 CTranslate2 / transformers |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| breeze-asr-25 | 國語（CER） | 50 | 49 | 5.08 | 5.33 | 0 / 0 | 5.08 / 5.33 | 0 / 0 |
| breeze-asr-25 | 台語（CER） | 50 | 24 | 124.54 | 269.33 | 0 / 1 | 124.84 / 134.78 | 11 / 12 |
| breeze-asr-25 | 客語（CER） | 50 | 20 | 66.62 | 67.07 | 0 / 0 | 66.62 / 67.07 | 0 / 0 |
| breeze-asr-25 | 英語（WER） | 50 | 49 | 6.50 | 6.73 | 0 / 0 | 6.50 / 6.73 | 0 / 0 |

「失控輸出」指輸出長度超過參考答案 3 倍再加 10 個單位，實際上都是同一段文字重複到長度上限。

讀法：

- 沒有失控輸出的格子，兩個後端的錯誤率差距在 50 句的抽樣誤差之內。Breeze-ASR-25 的國語和英語各有 49 句輸出相同。數發部的權重用 transformers 跑，國語 11.42% 對 9.39%，英語 9.51% 對 11.14%，方向不一致。
- 台語和客語輸出相同的句數少（11 到 32 句）。這兩個語言的輸出本來就不穩定，兩個解碼器在分數接近的假設之間選了不同的答案，錯誤率則接近。
- transformers 的 pipeline 在 19 個「模型、語言、句子」組合上產生失控的重複輸出，faster-whisper 在同樣的句子上沒有。其中 17 個是 Breeze-ASR-26。例如「抽出半天的時間」，faster-whisper 輸出一次，transformers 重複到 303 個字。排除這些句子後兩邊接近。我沒有查出是兩個解碼器的哪一段邏輯造成這個差別。
- 所以後端的選擇對 Breeze-ASR-26 影響很大。主要結果用的 CTranslate2 路徑對它比較有利。如果照 transformers 的方式跑，它的國語 CER 在這 50 句上是 294%。
- Breeze-ASR-25 模型卡的 pipeline 不指定語言。transformers 4.57.6 的語音辨識 pipeline 預設 beam 5，所以 `hf-card` 和 `hf-matched` 的差別只剩語言標記。200 句裡有 198 句兩者輸出逐字相同，表格的數字也因此相同。Breeze-ASR-25 照模型卡的用法跑，結論不變。

## pstack 檢查清單

把 pstack 的 benchmark-checklist 七個問題套到這次評測。每一項的證據都是實際執行的輸出。

事前：預期寫在 `results/expected_claim.txt`，時間早於第一筆辨識輸出。機器在評測期間很忙，load average 8 到 28，GPU 利用率 100%，有另一個工作同時使用 GPU 和硬碟。這只影響速度，不影響輸出，見第 5 項。

1. 為什麼不是兩倍好？每個數字的限制因素寫在「結論」的四點。國語是同音字和語言切換輸出，台語是正字法，客語是合成語音加華語參考答案，英語是語言標記和口音。
2. 每一邊都照作者建議的方式跑了嗎？數發部模型另外用它自己的解碼參數（`upstream`）和它自己的後處理計分，排名不變。Breeze-ASR-25 另外用模型卡的 pipeline 跑子集，見「後端檢查」。Breeze-ASR-26 的模型卡沒有推論程式碼，而且它是台語專用模型，在國語、客語、英語上是在設計用途之外。whisper-large-v2 對台語、客語沒有對應的語言標記。
3. 有沒有超過合理範圍的數字？CER 超過 100% 看起來不合理，但成立：參考答案平均 3 個字，模型多寫字就會超過。這些句子的數量列在「錯誤型態和離群句」。
4. 有沒有出錯？`verify.py` 檢查 68 個輸出檔，其中 48 個是 faster-whisper 的完整檔，20 個是 transformers 的子集檔。48 個完整檔的筆數都等於 manifest 的筆數，缺漏 0，多出 0，參考答案不一致 0，音檔長度為 0 的 0。空輸出有計數，算全錯，沒有被跳過。48 個完整檔合計 42 句，最多的是 `upstream` 設定下 whisper-large-v2 台語的 15 句。評測中途 GPU 記憶體不足讓三個程序中斷，重跑時從已完成的句子接續，`score.py` 會拒絕筆數不足的檔案。
5. 能重現嗎？`common` 設定是決定性的。四個模型各語言前 100 句（客語 50 句）重跑一次，1,400 句的輸出逐字相同。抽樣誤差用 bootstrap 區間表示。測試集和補充樣本的結論一致。
6. 這重要嗎？國語是這個模型最主要的用途，差距最大也最穩定。客語 N=50 而且是合成語音，台語的指標有正字法問題，這兩欄不適合拿來下結論。
7. 事情真的發生了嗎？測試集音檔最長 21.7 秒，補充樣本最長 27.1 秒，沒有被 30 秒視窗截斷。每筆輸出都記錄了解碼後的音檔長度，測試集合計 1.92 小時。解碼器的 prompt 實際印出來是 `[50258, 50260, 50359]`。語言切換的 24 句用直接呼叫 CTranslate2 的方式重現。四個模型的 `model.bin` SHA-256 各不相同，沒有載錯模型。

## 範例

固定種子隨機抽出，未挑選。文字是正規化之前的原始輸出。

### 國語 (zhtw)

| id | ref | whisper-large-v2 | taiwan-tongues-v1.0 | breeze-asr-26 | breeze-asr-25 |
|---|---|---|---|---|---|
| common_voice_zh-TW_31250036 | 經過成岩作用 | 經過成言作用 | 經過成員作用 | 經過長眼作用 | 經過常言作用 |
| common_voice_zh-TW_19281346 | 很快就有數百位夥伴加入協作 | 很快就有數百位夥伴加入協作 | 很快就有數百萬夥伴加入協助 | 很快就有數百位夥伴加入協作 很快就有數百位夥伴加入協作 | 很快就有數百位夥伴加入協作 |
| common_voice_zh-TW_31280281 | 急急忙忙地下車的人 | 急急忙忙地下車的人。 | 急急忙忙的下車的人 | 急急忙忙地下車的人 | 急急忙忙的下車的人 |
| common_voice_zh-TW_26082956 | 讓使用者信任 | 讓使用者信任 | 讓使用者信任 | 讓使用者信任 | 讓使用者信任 |
| common_voice_zh-TW_25000639 | 不會啦 | 不會了 | 不會啦 | 不會啦 | 不會啦 |
| common_voice_zh-TW_18935741 | 土地所在地 | 土地所在地 | 土地所在地 | 土地所在地 | 土地所在地 |
| common_voice_zh-TW_26846248 | 傳統與現代之間 | 傳統與現代之間 | 傳統與現代之間 | 傳統與現代之間 | 傳統與現代之間 |
| common_voice_zh-TW_17478346 | 順帶一提 | 分代一體 | 分代議題 | 分代一體 | 分代一體 |
| common_voice_zh-TW_17581488 | 一切又充滿了希望 | 一切又充满了希望 | 一切又充滿了希望 | 一切又充滿了希望 | 一切又充滿了希望 |
| common_voice_zh-TW_17760583 | 老天保佑 | 老天保佑 | 老天保佑 | 老天保佑 | 老天保佑 |

### 台語 (hokkien)

| id | ref | whisper-large-v2 | taiwan-tongues-v1.0 | breeze-asr-26 | breeze-asr-25 |
|---|---|---|---|---|---|
| common_voice_nan-tw_42722930 | 地契（tē-khè） | 对 K | 隊企 | 對客 | 對 k |
| common_voice_nan-tw_38071706 | 頭眩目暗（thâu-hîn-ba̍k-àm） | 淘寒不安 | 桃園八案 | 頭暈目眩 | 頭銜不按 |
| common_voice_nan-tw_38248828 | 行列（hâng-lia̍t） | 唐別 | 行列 | 旁邊 | 旁邊 |
| common_voice_nan-tw_38182625 | 阮會曉唸（guán \| gún ē-hiáu liām） | 阮的孝典 | 穩穩的考量 | 我們會唸 | 溫 is how damn |
| common_voice_nan-tw_38067335 | 石牌仔（Tsio̍h-pâi-á） | 9 白亚 | 九白啊 | 石牌 | 酒白呀 |
| common_voice_nan-tw_40402724 | 義大利麵（Gī-tāi-lī-mī \| Ì-tà-lī-à-mī \| Í-tāi-lī-mī） | 意大利麵 | he died remaining | 二代味 | 義大利麵 |
| common_voice_nan-tw_32183811 | 九降風 （káu-kàng-hong \| káu-kàng-huang） | 搞更好 | 鋼鋼索 | 高降風 | 搞更好 |
| common_voice_nan-tw_32298591 | 下晝時仔 （ē-tàu-sî-á） | 欸 到席啦 | 到時啦 | 下次見 | A 到 c 啊 |
| common_voice_nan-tw_32348371 | 誓約（sè-iok） | 3、2、1 | 稅用 | 世友 | say yo |
| common_voice_nan-tw_38074472 | 留話（lâu-uē） | 導位 | 老歸 | 老話 | 島位 |

### 客語 (hakka)

| id | ref | whisper-large-v2 | taiwan-tongues-v1.0 | breeze-asr-26 | breeze-asr-25 |
|---|---|---|---|---|---|
| tts_4200 | 你覺得這次的家庭旅遊怎麼樣？有沒有什麼想改進的地方？ | 不知道這次的家庭理由如何,有什麼需要改進的地方嗎? | 你覺得這次的家庭理由如何有什麼想要改進的地方嗎 | 不知道阿爸的家庭內容 又是怎麼回事 | 不知道這次的家庭理由如何有什麼需要改進的地方嗎 |
| tts_2617 | 我當時就是因為太晚決定，結果熱門票都賣完了，只能改天再來，挺可惜的。 | 我的勇士就是為了拍萬家瓶結果這門票就賣槍槍的真勁高逆的很大獸哦 | 我的用時就是因為太慢決定結果熱門票都賣光光真的過日了好可惜喔 | 我以為手下仁義百萬結陣 結果我的門票都沒簽一簽 真是可憐 真是痛快 | 我的勇士出海營被拍滿幾天結果捏門票都賣槍槍的真勤工業的很打爽喔 |
| tts_4272 | 你知道急救包裡應該放什麼嗎？像是繃帶、酒精棉球還有止痛藥都很重要。 | 不知截圖報第幾次應該要表達什麼相信共產黨就這面球和自通藥都很重要 | 不知道那些藥包裡面應該要放什麼像是蝴蝶蝶酒精眼球還有止痛藥都很重要 | 不知急救包在背 因何而被埋沒 傷害強大呢 至今年去 還有止痛藥 都當剩藥 | 不知吉祥堡裡面應該要表什麼模雙盒共帶內酒精棉球還有止痛藥都很重要 |
| tts_4752 | 你可以告訴我怎麼透過電話預約看診嗎？我第一次嘗試有點不清楚。 | 不可以跟我說讓我用天花諸葛看什麼我替白吃得有點不清楚 | 你可以告訴我怎麼用電話注文看訊沒有我第一次試到有些不清楚 | 不准告訴我 妳被楊天發指控了什麼 我聽得一頭霧水 | 不可以讓我說讓我用天花主文看什麼我替白吃都遇到不清楚 |
| tts_3864 | 長輩的話語總是充滿了善意和關愛，讓我感到溫暖。 | 斯泰尼的花園還充滿了生意和關愛本來知道少難 | 時代人的話語總是充滿了善意和國愛讓我感覺溫暖 | 死胎年給法年 總是充滿了善意和關愛 本來遲多受暖 | 斯坦尼的翻譯總是充滿了生意和關愛本來吃到小暖 |
| tts_3644 | 媽媽煮飯的時候，我在旁邊幫忙洗菜，一邊洗一邊跟媽媽聊天，問她小時候最喜歡吃什麼菜。 | 媽媽煮飯的時間我的孫子聽書學菜經常跟老媽媽打招呼問他小時候最愛吃什麼菜 | 媽媽煮飯的時候我的孫子幫忙洗菜越吃越擔心媽媽打嘴鼓問她小時候很喜歡吃什麼菜 | 媽媽住房間時間 我去巡頭 聽說西菜 聽說金樓媽媽打摘菇 我去西街市間 聽好聲馬給踹 | 媽媽煮飯的時間我的孫子聽書學菜經常跟老媽媽打招呼問他學的時間請好什麼的菜 |
| tts_2561 | 我昨天去那個熱門景點買票，排隊的人超多，還好我早點出門才不用等太久。 | 我初本日天家的日文經典買票百日經營簽到好得我早日識出門人不是電梯球 | 我昨天去那個熱門景點買票排隊的人很多幸好我早一點出門才不用等太久 | 我初本日去過那一間店買票 百日經營程度 後來我早日出門 人不是很少 | 我初本日提供了日本景點買票百日經營程度讓我早日識出我們不是電梯球 |
| tts_3958 | 你覺得誰會接到捧花呢？大家都在猜呢，氣氛超有趣！ | 不感覺 萬人會接觸到本範圍大家都在這裏 氣氛很神奇 | 你敢說誰會接到這本花呢大家都知道的糖果氣氛很生氣 | 不敢說萬人會接到捧花腦 大家都在家團圓 氣氛很紳士 | 不感覺萬人會接到捧飯囉大家都在這台內氣氛很神奇 |
| tts_1554 | 那天我在公園遇到一位老人，聊了很多。 | 今日呢啲工嘢讀到去嘅六年假,講嘅當多! | 那天我在公園遇見一個老人家說了很多 | 今日我在宮廟 遇到一位老人家 說我同道 | 今天我的工業讀到 here 的老年家讓我懂得 |
| tts_4369 | 輸入密碼的時候，記得用手稍微遮一下，雖然是老生常談，但真的可以避免被偷看。 | 雖然沒什麼實踐他的用途相當窄雖然是路線接双桿不過真的做得平面本人條款 | 輸入密碼的時候記得用手小握一下雖然是老生常常說不過真的可以避免被人偷看 | 事業面目的實際 既得永續效果在下 雖然黑路線接縱港 不過仍然阻擋平面本應條款 | 屬於美麥的食材其的用途稍可窄下雖然是肉身雖然是肉身不過真的做得平面本能條款 |

### 英語 (en)

| id | ref | whisper-large-v2 | taiwan-tongues-v1.0 | breeze-asr-26 | breeze-asr-25 |
|---|---|---|---|---|---|
| common_voice_en_37916017 | He was the eldest brother of Katharine, Duchess of Kent. | He was the eldest brother of Catherine, Duchess of Kent. | he was the eldest brother of katherine douglas of kent | He was the eldest brother of Catherine, Duchess of Kent. | He was the eldest brother of Catherine, Duchess of Kent. |
| common_voice_en_665631 | There was nothing to hold him back except himself. | There was nothing to hold him back, except himself. | there was nothing to hurt him bad except himself | And there was nothing to hold him back...except...himself | There was nothing to hold him back except himself. |
| common_voice_en_36411036 | The idol was only valid until there were four remaining contestants. | The idol was only valid until there were 4 remaining contestants. | the idol was only valid until there were four remaining contestants | And the idle was only valid 直到有四個參賽者 直到有四個參賽者 直到有四個參賽者 | The idol was only valid until there were four remaining contestants. |
| common_voice_en_193520 | That's not Carson Sphinx. | That's not Carson Spinks. | that's not carson's banks | That... That... | That's not Carson Spinks. |
| common_voice_en_19706560 | Although she had flowers and applause, Mavis said she was not content. | Although she had flowers and applause, maybe said she was not content. | although she had flowers and applause mavis said she was not content | although she had flowers and applause | Although she had flowers and applause, maybe said she was not content. |
| common_voice_en_20888935 | She married her business partner, Steve Lane. | She married her business partner Steven Li. | she married her business partner steven lee | She Married 她的BUSINESS PARTNER STEPHEN LIEB | She married her business partner Stephen Lee. |
| common_voice_en_38867974 | The station is owned by New River Community Church. | This station is owned by New River Community Church. | the station is owned by new river community church | This station is owned by New River Community Church | This station is owned by New River Community Church. |
| common_voice_en_43199993 | In this phase, the party was based in Eastern Norway. | In this phase, the party was based in eastern Norway. | in this phase the party was based in eastern norway | In this phase the party was based in eastern Norway. | In this phase, the party was based in eastern Norway. |
| common_voice_en_40913725 | Abbas was considered a leading light of the Urdu short story. | Abbas was considered a leading writer of the religious story. | abbas was considered a leading writer of the religious history | A vase Was Considered A Leading Light Of A Religious Story | Abbas was considered a leading writer of the religious story. |
| common_voice_en_592975 | It was a tent like many at the oasis. | It was a tent like many at the Oasis. | it was a tent like many at the oasis | It was a tent ， like many at the OASIS. | It was a tent like many at the oasis. |

## 注意事項

1. 不要把排名當成模型好壞的總評。測試資料是短句朗讀和合成語音，和數發部設定的客服、金融場景不同。
2. 台語一欄量的是正字法。參考答案是台文漢字，模型輸出華語用字。whisper-large-v2 和 Breeze-ASR-25 常把台語翻成華語句子或輸出無關的字，這是實際行為，不是程式錯誤，但它讓 CER 遠高於聲學辨識的真實錯誤率。Breeze-ASR-26 的模型卡也說，輸出華語漢字的系統對台文答案不可能到 0%。
3. 客語一欄是 50 句合成語音，參考答案是華語。數發部模型的領先可能有一部分來自它看過同一套合成系統的聲音。
4. Breeze-ASR-26 是台語專用模型，Breeze-ASR-25 是國語和中英夾雜模型。它們在其他語言的數字只是照要求列出。
5. `common` 設定不做 temperature 回退，對容易幻覺的模型不利。`upstream` 設定的結果一併列出。
6. 洩漏無法排除，見「洩漏檢查」。
7. 同一組權重在 CTranslate2 和 transformers 的輸出不完全相同，語言切換句數差很多（24 對 8）。用數發部模型時，解碼器的選擇會影響結果。
8. 沒有做的事：沒有用長音檔測試，沒有測串流模式，沒有測數發部 API 裡的標點和重複清理後處理。

## 沒有完成或縮小範圍的項目

- transformers 參考執行從整個測試集縮成每語言前 50 句。Breeze-ASR-26 沒有跑 `hf-card`，因為它的模型卡沒有推論程式碼。
- `upstream` 設定沒有跑補充樣本。
- `pretrained-v1.0` 檢查點沒有獨立一欄，因為它轉檔後和推論模型逐位元組相同。它只用在語言切換查證和後端檢查。

## 環境

- GPU：NVIDIA GeForce RTX 3090 24 GB，驅動 580.126.09，和其他工作共用。CPU：Intel Core i9-10900K。Ubuntu 22.04.5，Python 3.11.16。
- faster-whisper 1.2.1，CTranslate2 4.9.4，transformers 4.57.6，torch 2.16.0，tokenizers 0.22.2，PyAV 18.1.1，jiwer 4.0.0，rapidfuzz 4.0.1，opencc-python-reimplemented 0.1.7，cn2an 0.5.24，nvidia-cublas-cu12 12.9.3.13，nvidia-cudnn-cu12 9.29.0.40。完整清單在 `requirements.txt`。
- 執行時間：第一筆辨識從 2026-12-19 21:47 開始，最後一筆在 2026-12-20 01:14 結束，共 3 小時 27 分。這段時間 GPU 和另一個工作共用，我自己同時跑兩個程序，中間因為 GPU 記憶體不足重啟過一次。faster-whisper 的部分（四個模型，每個模型 7,772 句次）大約 3 小時，其餘是 transformers 參考執行、重跑檢查和語言切換查證。每個模型在 GPU 上佔 3.3 GB 到 3.6 GB。

## 重現步驟

```bash
cd eval
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
PYTHON=.venv/bin/python ./run_all.sh
```

`run_all.sh` 依序做：下載語料和模型（固定 revision）、把 transformers 檢查點轉成 CTranslate2 float16、洩漏檢查、辨識、計分。每一步都能中斷後接續。需要約 40 GB 磁碟空間和一張 8 GB 以上的 GPU。

路徑用環境變數設定，預設都在 `./cache` 底下：`EVAL_CACHE_DIR`、`EVAL_DATA_DIR`、`EVAL_CT2_DIR`、`EVAL_RESULTS_DIR`、`HF_HOME`。可以用 `MODELS`、`LANGS`、`SPLITS`、`CONFIGS` 只跑一部分。

不重跑辨識、只重算分數：

```bash
python score.py     # 讀 results/hyp/，寫 results/summary.json 和 results/summary.md
python verify.py    # 寫 results/verification.json
```

其他程式：

- `run_hf_reference.py`：transformers 參考執行。
- `diagnose_langswitch.py`：語言切換輸出的查證。
- `leakage.py`：train 和 test 的重疊。

## 檔案

- `results/hyp/<設定>/<split>/<模型>.<語言>.jsonl`：每句的 `id`、`ref`、`hyp`、音檔長度、使用的語言標記。
- `results/summary.json`、`results/summary.md`：所有表格，由 `score.py` 產生。本文件的表格從 `summary.md` 複製。
- `results/verification.json`：`verify.py` 的檢查結果。
- `results/leakage.json`、`results/langswitch_diagnosis.*.json`、`results/expected_claim.txt`、`results/sampled_ids/`。
- `results/INTERIM.md` 是評測進行中由 `interim.py` 產生的期中數字。以本文件和 `summary.md` 為準。
