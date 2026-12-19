# Taiwan-Tongues-ASR-CE 來源稽核報告

稽核日期：2026-12-19。稽核對象：GitHub `adi-gov-tw/Taiwan-Tongues-ASR-CE` 的 `main` 分支 commit `c4b2c27`，以及 Hugging Face `adi-gov-tw` 組織下的 2 個模型 repo 與 4 個資料集 repo。

本報告只做文件與程式碼來源比對。模型權重比對與 CER 實測由其他稽核者負責，本報告不下結論。

throughput checkpoint: n/a, read-only investigation

> **後續更新（2026-12-20）：** 本報告撰寫時，3,000 萬元這個數字查無公開出處。數位產業署 115 年 12 月 18 日的書面回復（產服字第 1150020664 號，摘要見 [`ADI_REPLY.md`](ADI_REPLY.md)）已說明：母案得標廠商為台智雲，契約變更後金額為 113,773,000 元，其中「語音轉文字（ASR）服務」分包 30,000,000 元，由台灣大哥大系統整合分公司辦理。下文凡提到「3,000 萬查無來源」「前提有誤」之處，請以此為準。另，摘要第 2 點所稱串流模組「12 個檔案」是指在 VoiceStreamAI 有同名上游檔的 12 個；該目錄另有 2 個無同名上游的檔案，元件總表共列 14 個。

## Overview

1. 訓練腳本 `train_asr.py` 是 HuggingFace transformers 官方範例 `run_speech_recognition_seq2seq.py` 的修改版。上游檔案 99% 的 token 依原順序出現在本專案檔案裡。原始的 HuggingFace Apache-2.0 版權標頭有保留。
2. 即時串流模組 `api/stt_streaming/src/` 衍生自 MIT 授權的開源專案 VoiceStreamAI（alesaccoia/VoiceStreamAI）。12 個檔案中有 3 個與上游逐行相同，另有 2 個相似度約 0.89。repo 內找不到 VoiceStreamAI 的 MIT 授權聲明或著作權人姓名。
3. 其餘 API 程式（檔案轉錄、認證、標點、去重複、評測）在 GitHub 程式碼搜尋與相似度比對中找不到公開上游，我判定為廠商自行撰寫的整合程式與原創程式。它們的功能是把 faster-whisper、zhpr、OpenCC、cn2an 這些開源套件接成一個服務。
4. git 紀錄顯示，程式碼的 31 個非合併 commit 中有 22 個來自 `taiwanmobile.com` 網域的同一位作者。`LICENSE` 的著作權人是「Taiwan Mobile Co., Ltd.」。
5. 資料集的說明文字確實改過。2025 年 10 月的資料卡寫「專案所使用的預訓練資料」，2026 年 12 月改成「示範語料」，並加註「該模型之訓練另有資料集，並不基於本示範語料集訓練」。實際訓練資料的來源、時數、組成至今沒有公開。
6. 目前上架的資料集中，國語、英語、台語三個 repo 的每一筆都標示來自 Mozilla Common Voice 22.0。只有客語是 TTS 合成語音，共 5,588 筆，約 13.4 小時，全部是同一個合成聲音來源。
7. 採購紀錄與「3,000 萬、台灣大哥大得標」的說法不一致。公開決標公告的得標廠商是台灣智慧雲端服務股份有限公司，決標金額 3 億 6,627 萬 3,000 元，標的是整個「數位產業跨域軟體基盤系統建置案」。ASR 只是其中一項成果。我找不到 3,000 萬這個數字的任何來源。

我的判斷：程式碼部分的事實很清楚，屬於「開源範例加上整合程式」，沒有發現演算法層面的新作品。模型怎麼訓練、用了什麼資料，文件紀錄不足以回答，只能靠權重比對與實測。

## Key concepts

| 名詞 | 意義 |
|---|---|
| 推論模型 | `Taiwan-Tongues-ASR-CE-v1.0`，CTranslate2 格式，給 faster-whisper 載入 |
| 可微調模型 | `Taiwan-Tongues-ASR-CE-pretrained-v1.0`，transformers 的 safetensors 檢查點 |
| 示範語料 | 4 個 `-sample` 資料集 repo。官方現在說它們沒有用於訓練 |
| TRAIL v0.1 | 本專案 2025-10-03 起採用的自訂授權，2026-12-16 改為 Apache-2.0 |
| 上游 | 本專案程式碼所衍生的既有開源檔案 |
| 整合程式 | 把既有套件串接成服務的程式，不含新的模型或演算法 |

### 相似度數字怎麼讀

`research/scripts/similarity.py` 輸出三種數字。

- `ratio`：以去除頭尾空白的非空行為單位，計算 `difflib.SequenceMatcher` 的比值。兩個檔案完全相同時是 1.0。
- `up_in_tgt`：上游檔案中長度 8 字元以上的行，有多少比例逐字出現在本專案檔案。這個數字回答「上游被保留了多少」。
- `token_ratio`：先把程式碼切成識別字與符號，再比對。換行與縮排不影響它。

什麼限制了這些數字。`train_asr.py` 的行級 `ratio` 只有 0.69，原因有兩個。第一，檔案被 black 重新排版過，一行拆成多行，行級比對會把排版差異算成不同。改用 token 比對後是 0.875。第二，本專案加了約 1,200 個 token 的新程式，包含本地 TSV 載入與多語混訓。上游保留率 `up_tokens_matched` 是 0.989，表示上游幾乎沒有被刪改。

這些數字還可能量到什麼。HuggingFace 的每個範例腳本共用同一套樣板，包含參數 dataclass、logging 設定、Trainer 呼叫。兩個無關的腳本也會因此相似。所以我量了基準線：

| 比對對象 | token_ratio | 行級 ratio | 說明 |
|---|---:|---:|---|
| HF `run_speech_recognition_seq2seq.py` v4.31.0 | 0.875 | 0.689 | 推定的上游 |
| 同上，對本專案 2025-10-02 初版 | 0.941 | 0.742 | 交付當時的版本 |
| HF `run_speech_recognition_ctc.py` v4.31.0 | 0.476 | 0.349 | 同 repo 的姊妹範例，共用樣板 |
| HF `run_summarization.py` v4.31.0 | 0.432 | 0.323 | 同 repo 的無關任務範例 |
| yeyupiaoling/Whisper-Finetune `finetune.py` | 0.086 | 0.013 | 第三方 Whisper 微調腳本 |

樣板造成的相似度上限約 0.48。0.875 與 0.941 遠高於這條線，所以結論不是樣板造成的假象。串流模組的基準線用另一個無關的 Whisper 串流專案 ufal/whisper_streaming，各檔 `ratio` 都在 0.04 以下。

三個限制要一起看。

- 每個比對只跑一次。比對是決定性的，重跑結果相同，沒有抽樣誤差。
- VoiceStreamAI 的數字是「上游全部 git 歷史中同名檔案的最佳匹配」。從多個版本取最大值會讓數字偏高一點。逐行相同的 3 個檔案不受影響。
- 13 行的介面檔相同，單獨看證據力弱，因為介面檔本來就短。它們的英文 docstring 逐字相同，加上目錄結構、類別名稱、`main.py` 第 129 行殘留的字串 `VoiceStreamAI Server`，合起來才構成強證據。

完整輸出在 `research/scripts/similarity_results.txt`。重跑方式：`bash research/scripts/run_all.sh <repo 路徑> <工作目錄>`。

## How it works

### 元件來源總表

分類代號：a 是開源上游原樣或小幅修改。b 是整合程式。c 是原創。

| 元件 | 推定來源 | 證據 | 授權標頭 | 分類 |
|---|---|---|---|---|
| `train_asr.py` | HF transformers `run_speech_recognition_seq2seq.py`，版本約 v4.29 至 v4.31。另含 HF community-events 串流腳本的 `load_maybe_streaming_dataset` 函式名與 docstring | token_ratio 0.875，上游保留率 0.989。初版 0.941 與 0.994。`check_min_version("4.31.0.dev0")` 在第 56 行 | 保留 HF Apache-2.0 標頭，第 3 至 15 行 | a |
| `train_asr.py` 新增部分 | 本地 Common Voice 格式 TSV 載入、`ds:lang` 多語混訓、transformers 5.x 相容修補 | commit `0429c1e`，2026-06-15 | 無新增標頭 | b |
| `stt_streaming/src/buffering_strategy/buffering_strategy_factory.py`、`buffering_strategy_interface.py`、`vad/vad_interface.py` | VoiceStreamAI，2024 年 1 月至 5 月的版本 | ratio 1.000，逐行相同 | 上游為 MIT。本 repo 無 MIT 聲明 | a |
| `stt_streaming/src/vad/pyannote_vad.py`、`audio_utils.py` | VoiceStreamAI | ratio 0.885 與 0.889 | 同上 | a |
| `stt_streaming/src/client.py`、`buffering_strategies.py`、`vad/vad_factory.py`、`asr/asr_interface.py` | VoiceStreamAI，加上中文 log 與錯誤處理 | ratio 0.51 至 0.76。上游保留率 0.62 至 1.00 | 同上 | a |
| `stt_streaming/src/main.py`、`asr/asr_factory.py` | VoiceStreamAI 的骨架，大幅改寫 | ratio 0.32 與 0.33。上游保留率 0.64 與 0.50。第 129 行保留 `VoiceStreamAI Server` 字樣 | 同上 | a 與 b 混合 |
| `stt_streaming/src/asr/faster_whisper_asr.py` | 類別名與介面來自 VoiceStreamAI，內容重寫 | ratio 0.10 | 無 | b |
| `stt_streaming/src/utils.py` | 語言代碼表來自 VoiceStreamAI 的 `faster_whisper_asr.py`。字幕格式轉換與幻覺字串過濾表找不到上游 | 對上游該檔的保留率 0.81 | 無 | a 與 c 混合 |
| `stt_streaming/src/vad/simple_vad.py` | 找不到上游 | 最佳匹配 0.29，來自共同的介面檔 | 無 | c，35 行 |
| `api/streaming_asr.py` | 找不到上游。FastAPI WebSocket 包裝 | 對 VoiceStreamAI 全部歷史最佳匹配 0.045 | 無 | b |
| `api/file_asr.py` | 找不到上游。任務式轉錄 API，呼叫 faster-whisper | 最佳匹配 0.034。GitHub 搜尋 `remove_special_characters_by_dataset_name` 只有本 repo | 無 | b |
| `api/auth_api.py`、`auth_shared.py`、`app.py`、`config.py` | 找不到上游。SQLite 帳號與 JWT | 最佳匹配 0.05 至 0.08 | 無 | b |
| `api/punctuation.py` | 包裝 PyPI 套件 zhpr 與模型 `p208p2002/zh-wiki-punctuation-restore` | 檔頭 docstring 自述來源 | 無 | b |
| `api/repetition.py` | 找不到上游。合併重複片語 | commit `ad47588`，2026-12-18，回應 issue #25 | 無 | c，111 行 |
| `api/build.py`、安裝與啟動腳本 | 找不到上游 | 最佳匹配 0.025 | 無 | b |
| `cer.py` | 找不到上游 | GitHub 搜尋 `HOMOPHONE_MAPPING arabic_to_chinese_number` 沒有其他結果 | 無 | c |
| `evaluate_asr.py` | 找不到上游。第 51 行的 CJK 分字正規表示式與 k2-fsa/icefall 的 `tokenize_by_CJK_char` 相同，多了 `%` 與數字 | GitHub 搜尋結果 | 無 | b |
| `CODE_OF_CONDUCT.md` | huggingface/transformers 的同名檔 | ratio 1.000。第 64 行的聯絡信箱仍是 `feedback@huggingface.co` | 不適用 | a |
| `CONTRIBUTING.md` | 開頭句與 HF transformers 的 CONTRIBUTING 相同，其餘是中文。推測是翻譯改寫 | 開頭句「Everyone is welcome to contribute, and we value everybody's contribution」 | 不適用 | 推測為 a |
| `LICENSE` | Apache-2.0 官方全文 | 第 190 行「Copyright 2025 Taiwan Mobile Co., Ltd.」 | 不適用 | a |

「找不到上游」的意思是我查過的來源裡沒有。GitHub 程式碼搜尋不涵蓋所有 repo，也查不到私有程式碼。

pyannote、OpenCC、cn2an、faster-whisper、CTranslate2 都是以套件方式 import，repo 內沒有複製它們的原始碼。

### 相依套件

訓練環境，`requirements.txt`：

| 套件 | 用途 |
|---|---|
| torch、transformers 5.x、accelerate | Whisper 微調 |
| datasets、evaluate、jiwer | 載入資料、計算 CER |
| librosa、soundfile | 音檔讀取 |
| faster-whisper | 評測時用 CTranslate2 推論 |
| cn2an、opencc-python-reimplemented | 中文數字轉換、簡繁轉換 |
| pandas、numpy、protobuf | 資料處理 |
| flask-socketio、webrtcvad、websockets | 列在訓練需求裡，訓練腳本沒有用到。PR #23 提議移除 webrtcvad |

API 環境，`api/requirements.txt`：

| 套件 | 用途 |
|---|---|
| fastapi、uvicorn、pydantic、python-multipart | HTTP 與 WebSocket 服務 |
| faster-whisper、torch | 推論 |
| transformers 4.x、zhpr、pytorch-lightning | 標點還原。zhpr 把 transformers 限制在 5 以下 |
| librosa、soundfile、webrtcvad | 音訊處理 |
| opencc-python-reimplemented、cn2an | 輸出正規化 |
| websockets、requests、python-dotenv、tqdm | 網路與設定 |
| PyJWT、passlib | 登入與密碼雜湊 |
| pytest、httpx | 測試 |

pyannote-audio 不在需求檔裡，`api/build.py` 把它當選用套件處理。

### git 歷史

非合併 commit 共 31 個。

| 作者顯示名稱 | email 網域 | commit 數 | 時間範圍 |
|---|---|---:|---|
| Archer Hsieh 謝亞樵 | taiwanmobile.com | 22 | 2025-12-30 至 2026-12-18 |
| Ho-An Su、asandy1023 | gmail.com | 8 | 2025-10-02 至 2026-12-16 |
| opso-adi | gmail.com | 1 | 2025-10-01，GitHub 自動產生的 Initial commit |

`CITATION.cff` 的作者欄寫 Archer Hsieh，所屬單位「Taiwan Mobile Co., Ltd」，`date-released` 是 2025-07-14。

Ho-An Su 這個帳號的雇主，git 紀錄沒有說明。他負責初次上傳與授權變更，Hugging Face 上對應的帳號負責所有模型與資料上傳。我不推測他屬於哪個單位。

初次上傳 commit `506bc68`（2025-10-02）一次放入 60 個檔案、8,807 行。更早的開發歷史沒有公開，所以 git 無法回答誰寫了哪一行。

重要變更：

| 日期 | commit | 內容 |
|---|---|---|
| 2025-10-02 | `506bc68` | 初次上傳。含 `api/auth.db`、`results.sarif`、`asr_core.py`。README 引用區塊寫 `license: "MIT"`、`repository-code: "https://github.com/your-repo/asr-project"` |
| 2025-10-03 | `8c08892` | `LICENSE` 換成 TRAIL v0.1 |
| 2026-06-08 | `f8f1377` | 停止追蹤 `api/auth.db`。檔案仍在 git 歷史裡 |
| 2026-06-08 | `41ab663` | 移除文件裡的預設管理員帳密與 `HF_TOKEN` 設定 |
| 2026-06-08 | `38909d1` | README 加入印尼語，新增「預訓練模型與開源語料下載」段落 |
| 2026-06-15 | `0429c1e` | 多語混訓。修正「迴圈內覆寫導致只用到最後一個資料集」的錯誤 |
| 2026-09-15 | `2e7e299`、`03fa39f` | 移除印尼語樣本與文件 |
| 2026-12-04 | `db8ab04` | 「開源語料」改為「示範語料」，加入 CC0 與來源說明 |
| 2026-12-16 | `ca21271` | TRAIL v0.1 改為 Apache-2.0 |
| 2026-12-18 | `ad47588` | 修正長音檔重複迴圈 |

`41ab663` 刪掉的內容，引自 `api/README.md` 的 diff：

```
-### 預設管理員帳號
-- 使用者名稱：`admin`
-- 密碼：`admin@0935`
-- 角色：`admin`
-- 過期時間：`2099-12-31`
```

同一個 commit 刪掉 `api/.env.example` 的 `HF_TOKEN=YOUR_HF_TOKEN`。那是佔位字串，不是真的 token。我沒有在歷史裡找到真實的 token。

`38909d1` 加入、`db8ab04` 改掉的句子：

```
-本專案使用的預訓練模型與開源語料皆釋出於 Hugging Face：
+本專案的預訓練模型與示範語料皆釋出於 Hugging Face：

-- **開源語料**：涵蓋 **國語、英語、台語、客語語** 五個語種，可作為訓練、微調與評估之用。
+- **示範語料**：涵蓋 **國語、英語、台語、客語** 四個語種，屬示範性質，用以說明語料格式、資料整理方式及操作流程，
+  方便使用者熟悉本專案之使用方式；實際應用時，請以使用者自身領域之資料進行訓練或微調。資料來源為 Mozilla Common Voice 22.0
+  與專案團隊自研語音合成模型產生，統一以 **CC0-1.0** 釋出，來源與時數詳見各語料 repo 之 `NOTICE.md`。
```

GitHub README 的舊文字說語料「可作為訓練」用，沒有直接說模型是用它訓練的。說得最直接的是 Hugging Face 的舊資料卡與舊模型卡，見下一節。

`ca21271` 的 commit 訊息：

```
chore: relicense from TRAIL v0.1 to Apache License 2.0
- Replace LICENSE with the official Apache License 2.0 text
  (Copyright 2025 Taiwan Mobile Co., Ltd.)
```

`db8ab04`、`ca21271` 的訊息帶有 `Co-Authored-By: Claude`，PR #24 的說明帶有「Generated with Claude Code」。這表示這幾次文件變更用了 AI 工具協助，不涉及模型來源。

### GitHub issue 與 PR

共 26 筆，其中 4 個 issue。

- Issue #8，2026-01。使用者依 README 設定 `language="nan"`，faster-whisper 回報「'nan' is not a valid language code」。維護者 2026-03-04 回覆：「目前專案中與 faster_whisper尚未定義專屬的台語語言代號」，建議把 language 設為 None。
- Issue #11，2026-01。使用者指出台語語音的輸出是華語文字，不是台語漢字或羅馬字。維護者回覆仍在規劃。
- Issue #25，2026-12-17。使用者用一段 587 秒的合成國語門診對話測試，`api/file_asr.py` 的預設設定跑 3 次，CER 是 42.5%、54.1%、54.2%，每次都有重複迴圈。改用 `without_timestamps=True` 後是 11.4%。維護者在回覆中寫：「We suspect part of the cause is that the fine-tuning data consists mostly of short utterances」。維護者自己的測試在修正後是 25.5%。這些都是單一音檔的數字。
- PR #19，尚未合併。指出 `cer.py` 用 `difflib.SequenceMatcher` 對齊，不是最小編輯距離，長文本的錯誤數會被高估。我確認 `cer.py` 第 149 行確實用 `SequenceMatcher`，第 113 行只保留 `一-龥` 與英文字母。這代表用本專案自己的 `cer.py` 算出的 CER 與標準定義不同。
- 沒有任何 issue 或 PR 討論模型由誰訓練，或訓練資料是什麼。

### 模型卡

兩個模型 repo 都在 2025-10-01 建立。

| 日期 | 模型卡變更 |
|---|---|
| 2025-10-03 | 建立。內文：「本模型為 Taiwan-Tongues-ASR-CE 專案所使用的 Automatic Speech Recognition (ASR) 模型，配合對應的語料庫進行預訓練與微調。」授權 `other`，語言只列 en 與 zh。沒有寫基底模型 |
| 2026-07-11 | 改寫。首次寫出 `base_model: openai/whisper-large-v2`，語言改列 zh、nan、hak、en。刪除「配合對應的語料庫進行預訓練與微調」這句 |
| 2026-12-16 | 授權改為 apache-2.0 |

模型卡從頭到尾沒有訓練資料時數、資料來源、CER 或任何評測數字。

可微調模型的設定檔提供的文件證據：

- `config.json` 的 `_name_or_path` 是 `openai/whisper-large-v2`，`transformers_version` 是 `4.36.2`，`torch_dtype` 是 `float16`。
- `apply_spec_augment` 是 true，`mask_time_prob` 是 0.3，`mask_feature_prob` 是 0.1。這些不是 whisper-large-v2 的預設值，表示有人用 SpecAugment 設定跑過訓練流程。
- `vocab_size` 是 51865，tokenizer 的語言 token 與原版 Whisper 相同，沒有新增 `nan` 或 `hak`。
- `model.safetensors` 大小 3,219,534,264 位元組，符合 large 架構的半精度權重。

`_name_or_path` 只記錄最後一次載入時的路徑字串，任何人都能改。它與「基底是 whisper-large-v2」的說法一致，不能證明中間沒有經過其他檢查點。設定檔裡沒有任何人名、實驗室名稱或論文。

### 資料集卡與資料組成

4 個資料集 repo 都在 2025-10-01 建立，當時名稱沒有 `-sample`。

資料卡文字的變化，以國語為例：

| 日期 | commit | 文字 |
|---|---|---|
| 2025-10-03 | `d1af4532` | 「本資料集為 Taiwan-Tongues-ASR-CE 專案所使用的預訓練資料」。另一處寫「專案收集與處理的語音語料」。授權 `other`。沒有提到 Common Voice |
| 2026-12-03 | `48583f38` | commit 標題「Remove zh-CN samples and update data source description」。改為「原始音檔取自於Mozilla Common Voice，並由專案團隊進行資料彙整」 |
| 2026-12-04 上午 | `e61243d5` 至 `0c85e3b9` | 改為 CC0-1.0，加入逐筆來源欄位與 `NOTICE.md` |
| 2026-12-04 | `05e14f38` | 加入 `tts2026` 設定，標題「Add 2026 speech-synthesis data」 |
| 2026-12-04 | `768210de` | 下架全部內容，只留 `說明.md` |
| 2026-12-05 至 12-06 | `4f156087` 之後 | 重新上架。現行文字：「該模型之訓練另有資料集，並不基於本示範語料集訓練」 |

數產署放在 repo 裡的 `說明(2026-12-04 2200).md` 寫：「示範語料並未用於專案模型訓練，而是提供開發者測試與參考。」同一份文件說明客語是自行訓練的 TTS 合成資料，國語、台語、英語取自 Common Voice 22.0。

目前 `main` 的組成，由我下載 `train.tsv` 與 `test.tsv` 逐列統計：

| 語言 | 筆數，train 加 test | `source` 欄位 | 不重複 `client_id` | 時數 |
|---|---:|---|---:|---|
| 國語 | 82,140 加 1,267 | 100% Common Voice zh-TW | 訓練集 1,766 | 74.9 小時，出自已刪除的 NOTICE |
| 英語 | 31,528 加 267 | 100% Common Voice en | 訓練集 17,662 | 50.7 小時，出自已刪除的 NOTICE |
| 台語 | 28,310 加 302 | 100% Common Voice nan-tw | 訓練集 273 | 21.1 小時，出自已刪除的 NOTICE |
| 客語 | 5,538 加 50 | 100%「語音合成模型產生」 | 不適用 | 13.43 小時，由 `duration_seconds` 欄位加總 |

時數的可信度不同。客語的 13.43 小時是我從 TSV 算的，與 NOTICE 的 13.5 小時差 0.07 小時。另外三種語言的時數我沒有下載音檔驗證，數字來自 2026-12-04 的 `NOTICE.md`（commit `aced2a7d`），那個檔案在重新上架後已經不存在。

同一份 NOTICE 把客語來源寫成「台灣大哥大 TTS G1 語音合成」。現行客語資料卡改寫為「專案團隊運用自研客語語音合成模型」，並說該 TTS 模型的訓練語料包含取得授權的客家委員會「臺灣客語語音資料庫」。

`0c85e3b9` 版的 NOTICE 曾列出含 2026 年合成語料的總表：真人錄音 146.6 小時加語音合成 226.0 小時，合計 372.6 小時。`tts2026` 設定在重新上架後沒有出現。目前公開的是真人錄音約 146.6 小時（NOTICE 的數字）加客語合成 13.4 小時。

## Where things live

| 項目 | 位置 |
|---|---|
| 相似度腳本與輸出 | `research/scripts/similarity.py`、`run_all.sh`、`similarity_results.txt` |
| GitHub repo | https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE |
| repo 說明文字，含「由台灣大哥大執行與維護」 | GitHub API `repos/adi-gov-tw/Taiwan-Tongues-ASR-CE` 的 `description` 欄位 |
| 資料用語變更 | PR #16，commit `db8ab04` |
| 授權變更 | PR #24，commit `ca21271` |
| 模型 | https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 、https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 |
| 模型卡歷史 | https://huggingface.co/api/models/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/commits/main |
| 資料集 | https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample ，另有 `hokkien`、`hakka`、`en` |
| 數產署三份說明 | 各資料集 repo 根目錄的 `說明.md`、`說明(2026-12-04 2200).md`、`說明(2026-12-05 2030).md` |
| 採購紀錄 | https://pcc-api.openfun.app/api/tender?unit_id=A.29.1&job_number=ADI-114211501 |
| HF 訓練範例 | https://github.com/huggingface/transformers/blob/v4.31.0/examples/pytorch/speech-recognition/run_speech_recognition_seq2seq.py |
| VoiceStreamAI | https://github.com/alesaccoia/VoiceStreamAI ，MIT，Copyright (c) 2024 Alessandro Saccoia |

### 採購與公開脈絡

我親自查核的事實，來源是政府電子採購網資料的鏡像 pcc-api：

| 項目 | 內容 |
|---|---|
| 標案名稱 | 數位產業跨域軟體基盤系統建置案 |
| 案號 | ADI-114211501 |
| 機關 | 數位發展部數位產業署 |
| 招標方式 | 經公開評選或公開徵求之限制性招標 |
| 預算金額與決標金額 | 366,273,000 元 |
| 得標廠商 | 台灣智慧雲端服務股份有限公司 |
| 未得標廠商 | 財團法人資訊工業策進會，評選序位 2 |
| 決標日期 | 113/12/31，公告日 2025-01-09 |
| 履約期間 | 114/01/01 至 114/12/31 |
| 後續擴充 | 114 至 116 年，上限 10 億 9,881 萬 9,000 元 |

GitHub repo 的說明欄寫：「本專案為數位發展部數位產業署『114年數位產業跨域軟體基盤系統建置案』之實證成果之一 ... 由台灣大哥大執行與維護。」這是把 ASR 專案連到上面那筆標案的唯一一手依據。

由協作代理查得、我沒有逐一複核的資訊：

- 媒體報導。iThome 2026-12-04 與 12-05 兩篇（https://www.ithome.com.tw/news/181028 、https://www.ithome.com.tw/news/181049）報導爭議源自 Threads 貼文，並指出實際訓練語料的來源、規模、組成沒有揭露。自由財經 2026-12-04（https://ec.ltn.com.tw/article/breakingnews/5663407）提到台灣大哥大是執行維護單位，沒有金額。
- 旁證，與本模型是否同源沒有來源確認。iThome 2024-11-20（https://www.ithome.com.tw/news/166112）報導台灣大哥大展示四語混用的 ASR 開源模型，「ASR產業聯盟協同計畫主持人陳又碩」稱蒐集 1.8 萬小時語音。中央社 2026-03-12（https://www.cna.com.tw/news/afe/202603120299.aspx）報導台灣大哥大與長問科技發表 myVoca。
- 第三方稽核 repo https://github.com/MIBlue119/taiwan-tongues-cv-audit 聲稱舊版國語資料集含 35,497 筆 zh-CN 樣本。這與數產署 12-05 說明「已移除標記為 zh-CN 的語音樣本」方向一致，筆數我沒有驗證。
- 113 年同名標案由資策會得標，2.81 億元。115 年由台智雲得標，5.275 億元。
- 「Taiwan Tongues」另有一個同名的民間計畫，IMA 資訊經理人協會的「Taiwan Tongues 台灣通用語料庫」（https://tt.ima.org.tw/）。它與本 ASR 專案的關係沒有文件說明。
- 沒有查到立法院質詢紀錄、數發部官網新聞稿、PTT 或 Dcard 討論。Threads 原始貼文搜尋引擎抓不到。

### MediaTek Breeze ASR 25 與 26

兩個 repo id 都已用 Hugging Face API 確認存在。

| 項目 | Breeze ASR 25 | Breeze ASR 26 |
|---|---|---|
| HF id | `MediaTek-Research/Breeze-ASR-25` | `MediaTek-Research/Breeze-ASR-26` |
| 建立日期 | 2025-06-06 | 2025-11-28 |
| 基底 | openai/whisper-large-v2 | openai/whisper-large-v2 |
| 語言 | 國語、英語、中英混用 | 台語語音，輸出華語漢字 |
| 訓練資料 | ODC Synth 合成國語 10,000 小時、CommonVoice17 英語 1,738 小時、NTUML2021 11 小時 | 約 10,000 小時合成台語語音 |
| 授權 | Apache-2.0 | Apache-2.0 |
| 自述成績 | CommonVoice16-zh-TW 7.97，CSZS-zh-en 13.01，ML-lecture-2021-long 4.98。模型卡標為 WER | 30 段行政院公共服務廣播的平均 CER 30.13% |
| 論文 | arXiv:2506.11130 | arXiv:2603.19259 |
| 開發者 | MediaTek Research | 模型卡寫 Speech AI Research Center@NYCU 與 MediaTek Research 共同完成 |

兩個 Breeze 模型的卡片都列出訓練資料表與評測表。Taiwan-Tongues-ASR-CE 的模型卡兩者都沒有。三個模型的基底都是 whisper-large-v2，所以架構與 tokenizer 相同不能當作彼此有關的證據。

## Gotchas

### 前提有誤的地方

- 「台灣大哥大得標 3,000 萬」。公開採購紀錄的得標廠商是台智雲，金額是 3.66 億元的整包計畫。台灣大哥大的角色來自 repo 說明欄的「執行與維護」、commit 作者的 email 網域、`LICENSE` 的著作權人。它與台智雲之間的契約關係，以及 ASR 子項的金額，公開資料都沒有。3,000 萬這個數字我找不到出處，發布時應標為未經證實。
- 「README 現在說資料來自 Common Voice 加 TTS」。GitHub README 第 82 行確實這樣寫，並請讀者看各語料 repo 的 `NOTICE.md`。但 Hugging Face 上 4 個 repo 目前都沒有 `NOTICE.md`。國語、英語、台語三個 repo 的資料 100% 來自 Common Voice，沒有 TTS。只有客語是 TTS。README 的描述對應的是 2026-12-04 當天短暫存在、後來撤下的版本。
- 「資料一開始被稱為訓練資料」。屬實，但出處要引對。最直接的文字在 Hugging Face 舊資料卡「專案所使用的預訓練資料」與舊模型卡「配合對應的語料庫進行預訓練與微調」。GitHub README 的舊文字比較含糊。

### 文件之間的矛盾

- README 第 190 行建議 `--language` 用 `nan`、`hak`。模型的 tokenizer 沒有這兩個語言 token，issue #8 已證實推論時會報錯。訓練時是否同樣報錯我沒有實測。
- README 說印尼語支援已移除。`api/file_asr.py` 第 379 行與 `api/streaming_asr.py` 第 365 行仍是 `SUPPORTED_LANGUAGES = ("zh", "id")`。API 只接受 zh 與 id，其他值一律當成 zh。台語、客語、英語的請求都以 `language="zh"` 解碼。
- 模型卡的「模型檔案結構」段落在可微調模型的卡片上仍列出 `model.bin` 與 `vocabulary.json`，實際檔案是 `model.safetensors` 與 `vocab.json`。卡片還提到 `run.sh`，repo 裡現在的檔名是 `train.sh`。
- 資料卡範例程式碼的 repo 名稱是 `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`，少了 `-sample`。
- `CITATION.cff` 的 `repository-code` 仍是 `https://github.com/your-repo/asr-project`。

### 授權標示

- VoiceStreamAI 是 MIT 授權。MIT 條文要求在軟體的副本或重要部分中保留著作權聲明與授權聲明。我在本 repo 找不到「Alessandro Saccoia」或 MIT 授權文字。這是事實陳述，是否構成違反由法律專業判斷。
- `train_asr.py` 的 HuggingFace 標頭有保留，沒有加註「已修改」。Apache-2.0 第 4(b) 條要求修改過的檔案帶有顯著的修改聲明。
- `CODE_OF_CONDUCT.md` 照抄 HuggingFace 的版本，檢舉信箱是 HuggingFace 的。向這個信箱檢舉，本專案的維護者收不到。

### 殘留在 git 歷史的東西

- `api/auth.db` 在 `506bc68` 被提交，`f8f1377` 才停止追蹤。當時文件記載的預設管理員密碼是 `admin@0935`。照舊文件部署而沒有改密碼的服務有風險。
- `results.sarif` 是 gitleaks 的掃描輸出，`start_app.log` 是 Windows 的啟動紀錄，兩者仍在 repo 裡。我檢視過，沒有看到真實密鑰或內部主機名稱。
- `evaluate_asr.py` 第 57 至 68 行的 `replace_words` 把「零八零零零九五九八」換成「080009598」，把「百分之十五」換成「15%」。這些是針對特定測試集內容寫死的替換。它們會影響用這支腳本算出的 CER，方向是讓數字變好。同樣的表也在 `api/file_asr.py` 第 291 行。

### 文件紀錄回答不了的問題

- 模型實際用什麼資料訓練、多少小時。官方只說「另有資料集」。唯一的線索是維護者在 issue #25 說微調資料以短句為主。
- 模型由誰訓練。repo、模型卡、設定檔裡沒有任何人名、實驗室或論文。我沒有找到指向陽明交大廖元甫教授實驗室或 formospeech 的文件證據。這個問題要看權重比對的結果。
- 台灣大哥大與得標廠商台智雲的分工與金額。
- 2025-10-02 之前的開發歷史。
- 模型的 CER。官方沒有公布任何數字。

### 證據強弱

最強的三項：

1. 3 個串流模組檔案與 VoiceStreamAI 逐行相同，加上殘留的 `VoiceStreamAI Server` 字串。任何人都能用 `run_all.sh` 重現。
2. Hugging Face 的 commit 歷史保留了舊資料卡「專案所使用的預訓練資料」的原文，以及現行「並不基於本示範語料集訓練」的原文。兩者都能用 commit id 取回。
3. 決標公告的得標廠商與金額。

最弱的三項：

1. `_name_or_path` 欄位。它是可以任意編輯的字串。
2. 「找不到上游」的判定。搜尋範圍有限，不能排除來自私有或未被索引的程式碼。
3. 國語、英語、台語的時數。來源是已被刪除的 NOTICE，我沒有從音檔驗算。
