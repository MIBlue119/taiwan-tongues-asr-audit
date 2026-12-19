# Taiwan Tongues ASR CE v1.0 是用公開程式訓練的嗎？

**整體判定｜有強證據顯示，釋出版與歷來任一版公開預設流程的直接產物不符。** 若把命題限縮為「由乾淨的 Whisper large-v2 起跑，只用該版隨附資料與啟動參數，直接交付原始輸出」，可以**確證排除**。若問團隊內部是否用過同源的 Python 程式、未提交版本，或先另行訓練再匯出，則**無法判定**。找不到能唯一指認這支程式的特徵。

最有鑑別力的證據分屬三個環節。

1. **訓練資料。** 首版的六個 WAV 都是空檔。後續範例的標註也短到用不到解碼器第 448 個位置，釋出版該列卻大幅改變。即使另存半精度、刪除訓練紀錄，也無法解釋這個差距。見第 4、5 節。
2. **模型設定。** 每一版都會把 Whisper 的 SpecAugment 開關寫成參數值。啟動器一律讓它取預設的 `false`，釋出版卻是 `true`。另有 dropout、時間遮罩機率、頻率遮罩機率與頻率遮罩長度四個非預設值，沒有對應的直接參數。見第 2 節。
3. **交付檔案。** 釋出的分詞器沒有啟動器指定的中文前綴，權重是 FP16，並重複存了輸出投影。這些差異支持檔案經不同儲存步驟或挑選，但不能還原訓練器。見第 2、3 節。

公開文件本身把這個檢查點列為**讓使用者繼續微調的輸入**。把 v1.0 放進 `model_for_finetune/` 後跑教學，得到的是後續模型。公開資料沒有列出產生 v1.0 的確切指令、資料清單或訓練紀錄。依據為 A 的 `README.md:69–75,127–136`、D 的 `README.md:53–63,79–82,173–191`、HF 的 `README.md:18–24,30–32,48–80` 及 [歷次檔案樹](results/trees.tsv) 第 2–11 行。

## 1　對象、證據等級與時序

本次由 **OpenAI Codex（GPT-6）** 執行，GPT-6.3 Astra 另行檢查位置嵌入和 AdamW 推論。模型比對與實驗在 CPU 上進行。報告採台灣時間。版本代號和行號指向下列固定快照，短雜湊可在 [history.tsv](results/history.tsv) 或 [cache.tsv](results/cache.tsv) 查到完整值。

| 代號 | 儲存庫與修訂版 | 本機來源 |
|---|---|---|
| V2 | [openai/whisper-large-v2 @ ae46427](https://huggingface.co/openai/whisper-large-v2/tree/ae4642769ce2ad8fc292556ccea8e901f1530655) | `cache.tsv:10`，表內標 B |
| HF | [adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 @ 44a55e6](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/tree/44a55e62fef44a5508ad146ca6120e850a98ecaf) | `cache.tsv:7`，表內標 P，主要待驗物 |
| CT | [adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0 @ 377a5ad](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/tree/377a5ad846a925b37caea7e4f3973181b76671d0) | `cache.tsv:8`，表內標 C，CTranslate2 推論版 |
| Git | [adi-gov-tw/Taiwan-Tongues-ASR-CE @ c4b2c27](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/tree/c4b2c275ab46b2ba85cac9c3a54c1d11849ca4b0) | `$SCRATCH/upstream`，本機 HEAD |

模型檔相對於 `$AUDIT_WORK/hf/hub/models--組織--名稱/snapshots/完整雜湊/`。下文表格中的 A、B、C、D 專指 **Git 程式版本**。單寫 A 至 D 後接行號，指各版的 `train_asr.py`。D 包含 HEAD。其他相對路徑從本報告所在目錄起算，表格行號含標題行。

**判讀方式。** 一致表示該條件能產生這項觀察，不一致表示在指定條件下有衝突，無法判定表示沒有足夠資訊區分。等級分為確證（直接核對或條件式排除）、強（多項直接對照支持，仍有版本或匯出差異）、提示（多種流程都可能如此）、無法判定。表中一致項的等級衡量其鑑別力，常見預設值即使完全相同也只列提示。各欄位彼此相關，不加總票數。

### 提交時間與可用版本

Git 不是淺層複本。對全部 47 個可達提交的八個訓練相關檔案逐一核對 blob，得到空集合及四組程式。另逐檔查 `git log --follow`，避免多路徑追蹤遺漏。見 [git_log.txt](results/git_log.txt) 第 1–24 行、[history.tsv](results/history.tsv) 第 2–48 行和 [anchors.tsv](results/anchors.tsv) 各版原始行號。

| 台灣日期 | 版本或事件 | 與公開訓練流程的關係 | 來源 |
|---|---|---|---|
| 2025-10-01 11:30 | Git `a3653a4` | 只有 LICENSE，尚無訓練程式或 requirements | `history.tsv:2`，`git ls-tree a3653a4` |
| 10-01 15:55 → 16:35 | CT 建庫 `c4ee836` → 權重 `d7f1af1` | `model.bin` 已提交 | `trees.tsv:12–13` |
| 10-01 17:07 → **17:11:34** | HF 建庫 `68b0b2f` → 權重 [75bad7d](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/commit/75bad7da394f5a44c127e6e40528e43205f3f142) | `model.safetensors` 與設定、分詞檔已提交。10-03 才新增 README | `trees.tsv:2–5` |
| 10-02 16:00，10-16 合併 | **A** [506bc68](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/tree/506bc6800ac0516ed799a2d241abf2f1e4714fd7) → `59438ad` | 首次有程式，晚於 HF 權重約 23 小時。啟動器為 `run.sh`，模型路徑為 `$path/model_multilang`，未在檔內定義 path | `history.tsv:3,8`，A `run.sh:1–40` |
| 2026-05-10 18:40 | **B** [0c28344](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/tree/0c283444f5a22cabd21c1891b3c04793f75106ef) | 換成 `train.sh/.bat`、`setup_train_env.sh/.bat`、`model_for_finetune`、`eval_strategy`，新增關閉快取 | `history.tsv:20`，B `train.sh:37–71`、`train.bat:41–75`，B 561–564 |
| 05-10 22:49，06-04 合併 | **C** [294334c](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/tree/294334cacee43358c8c0a4f5cb4d0a114508cd98) → `0d403b7` | 改要求 5.x，加入 dtype 與 Trainer 介面分支，仍共用一種語言 | `history.tsv:24–25`，C 508–575、733–750，C `train.sh:37–69`、`train.bat:41–73` |
| 06-15，06-24 合併 | **D** [0429c1e](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/tree/0429c1e25f6682699e1aba402d43b8c425515ffe) → `03daa92` | 新增 `ds:lang`、合併多資料集，嘗試逐筆切換前綴 | `history.tsv:38–39`，D 427–506、689–700 |
| 09-15 至 12-18 | `2e7e299`、`2f401dc` 至 **HEAD** `c4b2c27` | 移除印尼語範例，六個現行訓練檔的 blob 與 D 相同 | `history.tsv:38–48`，`wav.tsv:20–34`，D `train.sh:37–72`、`train.bat:41–78` |

**時間能確證的是提交先後。** 兩份權重從首次上傳到快取所對應的最新修訂，LFS SHA-256 各自未變。一般 JSON 在歷次樹中只有路徑和大小，不能據此保證歷史內容逐位元組相同。提交日期無法確定初次公開日期、內部程式撰寫日或訓練日。CT 較早上傳也不能用來判定轉檔方向。來源為 `../forensics/results/repo_metadata__adi-gov-tw__Taiwan-Tongues-ASR-CE-pretrained-v1.0.json:2–5,119–135,659–808`、同目錄 `repo_metadata__adi-gov-tw__Taiwan-Tongues-ASR-CE-v1.0.json:2–5,502–555`、`../forensics/00_repo_metadata.py:19–32`、`../codex-lineage/results/weight_hashes.tsv:6–7,9`。

## 2　設定與分詞器逐項比對

比較基準是假定啟動器的本機路徑放入原版 V2，輸出目錄起初為空，採一般單機 Trainer，不另改 JSON 或重新匯出。即使某版無法直接執行，仍分開檢查其設定邏輯。**[keys.tsv](results/keys.tsv) 列出全部頂層鍵、來源行號、原值、四組函式庫對照和各版預期值、判定及等級**。`∅` 表示缺鍵，跟 JSON `null` 分開。長容器以元素數與排序後完整內容的 SHA-256 表示，涵蓋所有巢狀鍵值。另以 [hashes.tsv](results/hashes.tsv) 核對原檔位元組。主設定共有 15 個鍵與 V2 的值或有無不同，生成設定只差版本，前處理只少一個鍵。詳見 `keys.tsv:2–79`。

A 欄推估 4.36.2，以本機 4.35.2 和 4.37.2 交叉檢查。B 欄採可辨識其參數的 4.44.0。C、D 欄採符合版本範圍的 5.15.0。後三欄是指定版本的代表結果，沒有把一版的格式推廣至整個範圍。縮小架構的儲存測試只還原原始維度欄位，A 另依原始碼調整路徑、版本、`use_cache`。見 `scripts/save_probe.py:9–30`、`scripts/audit.py:106–155`。以下「全」涵蓋 A、B、C、D。

| HF 觀察 | 從 V2 依公開程式會得到什麼 | 判定與等級 | 依據 |
|---|---|---|---|
| WhisperForConditionalGeneration，兩側各 32 層、20 頭，維度 1,280，FFN 5,120，80 個 Mel 頻帶，位置 1,500／448，詞表 51,865 | 沿用 V2，沒有改架構。儲存時也會填入模型類別 | 全一致／提示 | V2 `config.json:5–25,42–49,143`，HF 同檔 6–27、37–50，D 534–555、585–592，T37 `modeling_utils.py:2328–2334` |
| `apply_spec_augment=true` | Whisper 分支無條件以引數覆寫，未傳時為 false。即使輸入檔原本為 true 也會被關掉。直接呼叫 Python 可傳 `--apply_spec_augment` | **全不一致／確證** | HF `config.json:5`，A 139–144、507–516，B 144–149、516–525，C 144–149、519–528，D 144–149、545–554，四版啟動器見第 1 節 |
| `dropout=0.1`，attention 與 activation dropout 都是 0 | V2 三者都是 0。標準引數沒有對應的 dropout 欄位，程式也沒改這個值 | 主值全不一致／確證，另外兩項全一致／提示 | V2 `config.json:3,8,20`，HF 3、9、22，A 62–145、496–516，D 67–149、332–343、534–554 |
| `mask_time_prob=0.3`、`mask_feature_prob=0.1`、`mask_feature_length=64` | V2 原檔沒列這些鍵。載入預設分別為 **0.05、0、10**。開啟 SpecAugment 不會一併改數字 | **全不一致／強** | HF `config.json:31–36`，`keys.tsv:27–32`，T35／T37／T5 `models/whisper/configuration_whisper.py:227–233／228–234／156–162`，各版 update 同上 |
| `mask_time_length=10`、`mask_time_min_masks=2`、`mask_feature_min_masks=0`，另有分類投影 256、median filter 7、weighted layer sum false | 載入類別預設後重新儲存便會出現。層丟棄率、啟用函數、初始化、縮放、起訖 ID 也都相容 | 全一致／提示 | `keys.tsv:3–16,19–26,28,30–31,36–41,47–48`，`results/save_4.37.2/config.json:3–50` |
| 主設定 `forced_decoder_ids=null`，`suppress_tokens` 缺鍵，`begin_suppress_tokens=[220,50257]` | V2 原先有英文、轉錄、無時間戳三對強制 ID 和 88 個抑制 ID。全版把前兩個欄位設為 None，保留起始抑制。4.x 存差異時會省略一般預設為 None 的 suppress，保留 forced 的 null。5.15 實測兩者皆寫 null | 邏輯全一致／提示。缺鍵格式 A、B 一致，C、D 不一致／提示 | V2 `config.json:9–12,26–39,50–139`，HF 10–13、28、45–50，A 125–144、507–516，D 130–149、545–554，`keys.tsv:8,24,42`，T37 `configuration_utils.py:837–864,1069–1070` |
| `use_cache=true` | A 沒寫回 config，訓練期間區域變數可暫時為 false。B 起在 gradient checkpointing 下明寫 `model.config.use_cache=False`，所有啟動器均開啟該選項 | A 一致／強，**B、C、D 不一致／確證** | HF `config.json:48`，A 539–563，B 561–564，C 573–576，D 599–602，T37 `models/whisper/modeling_whisper.py:1353,1400–1405`，`mini_diff.tsv:45` |
| `_name_or_path="openai/whisper-large-v2"` | A 會帶入展開後的本機路徑，若 path 未設即 `/model_multilang`。B 代表版寫 `model_for_finetune`。5.15 內部有路徑但存差異時刪除此鍵 | 啟動器全不一致／強。直接傳 Hub ID 給舊版 Python 可一致 | HF、V2 `config.json:2`，A `run.sh:7`，B、C `train.sh:38`，D `train.sh:41`，T37 `modeling_utils.py:3574`，T5 `modeling_utils.py:4279`、`configuration_utils.py:1058–1059` |
| 主設定 `max_length=448`，`num_hidden_layers=32` | 4.x 對照保留兩鍵，5.15 對照省略兩鍵。5.15 還明列 `tie_word_embeddings=true`。啟動器的 225 用於評估生成 | A、B 一致，C、D 格式不一致／提示 | `keys.tsv:33,38,43,58`，A 735–740，D 813–819，T37 `training_args_seq2seq.py:58–68` |
| 兩個設定檔均寫 `4.36.2`，V2 分別為 `4.27.0.dev0` 與 `4.31.0.dev0` | 模型與生成設定存檔都會填入當時函式庫版本。舊環境重存、沿用檔案或手改都能留下此字串 | A 一致／提示，B 不一致／強，C、D 不一致／確證，限依要求直接存檔 | HF、V2 `config.json:47／141`、`generation_config.json:315`，T37 `configuration_utils.py:901,941`、`generation/configuration_utils.py:883,911`，第 3 節 |
| **生成設定**除版本外 16 鍵全同，含 `forced_decoder_ids=[[1,null],[2,50359]]`、88 個抑制 ID、起始抑制、23 組 alignment heads、99 語言、兩任務 | 載入獨立的 generation_config。改主設定或分詞器前綴不會直接清掉這份表。保留 `max_length=448`、`return_timestamps=false`、50363、50361、初始時間索引 50、各起訖 ID | 全一致／提示。第一格 null 沒有指定 zh | HF、V2 `generation_config.json:2–315`，`keys.tsv:49–65`，T37 `modeling_utils.py:2364,3880–3887`，`results/save_*/model_generation_config.json:2–315` |
| 前處理 12 鍵同 V2，少了 `mel_filters` | 4.x 實測重存後和 HF 逐位元組相等。5.15 對照還有 dither 和 processor_class 差異。16 kHz、30 秒、FFT 400、hop 160、3,000 幀相同 | A、B 一致，C、D 格式不一致／提示 | HF `preprocessor_config.json:1–14`，V2 同檔 1–6、16247–16256，T37 `feature_extraction_utils.py:585–593`，`keys.tsv:66–79` |
| HF 的 `tokenizer_config.json`、`special_tokens_map.json`、`added_tokens.json`、`normalizer.json`、`vocab.json` 和 `tokenizer.json` 都與 V2 位元組相同 | 4.x 對照前五檔可完全一樣。5.15 產生較少獨立檔案，分詞設定含 language、task、predict_timestamps。離線模式也可能增加 local 欄位 | 詞表全一致／提示。前五檔的儲存形式 A、B 一致，C、D 不一致／提示 | `hashes.tsv:3,7,9–12,14,17,19–22`，`keys.tsv:80–114`，`envs-env-t37.log:10–18`、`env-t5.log:7–11` |
| **HF 的快版分詞器範本只含 轉錄開始、無時間戳、文字、結尾** | 所有啟動器先指定 zh、transcribe、無時間戳，再儲存 tokenizer。快版把語言和任務寫入 `tokenizer.json` 的 post_processor。即使逐筆切換成功，正常仍有語言與任務 | **全不一致／強**，可由重新複製原版分詞檔解釋 | HF `tokenizer.json:14486–14536`，A 96–97、560–563、683–685，B 575–577、697–699，C 597–599、719–721，D 101–102、621–625、751–759，T37 `models/whisper/tokenization_whisper_fast.py:482–498`，`mini_diff.tsv:100–102` |
| 主設定、生成與前處理 JSON 皆排序、縮排兩格、末尾換行 | 一般序列化即可重現。V2 也如此 | 全一致／提示，不能精確識別版本 | `hashes.tsv:4–5,8,15–16,18`，T37 `configuration_utils.py:941`、`generation/configuration_utils.py:911` |

**哪裡最像首版？** 單獨用 V2 的設定重做三個 4.x 版本的讀取與更新，保留 use_cache=true，和 HF 主設定恰好都有 44 鍵、其中 36 個值相同。把上表所列的路徑、五個訓練設定、精度、版本共八個值改成 HF 的值，就能重建相同的 JSON 位元組。這是格式對照，沒有重建訓練。尤其 `forced_decoder_ids=null` 配合缺少 `suppress_tokens`，在快取的三個 thomas0104 檢查點和一個 Breeze 衍生模型也看得到，不能專屬歸因於這支程式。見 [format.tsv](results/format.tsv) 第 2–7 行、[controls.tsv](results/controls.tsv) 第 29–30、74–75、83–84、92–93、101–102 行，`scripts/audit.py:188–206`。

**自訂設定能解釋哪些差異？** 直接用 Python 的 `--config_name` 可載入事先改過的設定，或從本機已微調的模型繼承 dropout 與各項遮罩參數，仍須另外開啟 SpecAugment。單純換成 JSON 引數檔也要經過相同的 dataclass 解析。程式依開關與時間遮罩機率決定是否把注意力遮罩交給模型，前處理檔內的 `return_attention_mask=false` 不會阻止呼叫時另傳 true。設定檔只證明發布時的值，不能證明訓練期間真的啟用過。見 A 72–77、327–338、496–516、591–595，D 77–82、332–343、534–554、653–681，T37 `models/whisper/modeling_whisper.py:1537–1557`、`hf_argparser.py:331–347,379–402`。

## 3　套件能否執行，輸出目錄是否相符

### 4.36.2 相容性

**直接查核與推論的界線。** 本機沒有找到可執行的 4.36.2 環境。另透過網頁查核 Hugging Face 官方 [v4.36.2 TrainingArguments](https://github.com/huggingface/transformers/blob/v4.36.2/src/transformers/training_args.py#L640-L850) 的 `evaluation_strategy` 與 `save_safetensors=True`、[Seq2SeqTrainer](https://github.com/huggingface/transformers/blob/v4.36.2/src/transformers/trainer_seq2seq.py#L40-L65) 的 `tokenizer`、[PretrainedConfig](https://github.com/huggingface/transformers/blob/v4.36.2/src/transformers/configuration_utils.py#L280-L330) 的抑制預設值。[4.40.2 文件](https://huggingface.co/docs/transformers/v4.40.2/en/main_classes/trainer#transformers.TrainingArguments) 仍用舊名，[4.41.0 原始碼](https://github.com/huggingface/transformers/blob/v4.41.0/src/transformers/training_args.py#L740-L850) 已有 `eval_strategy`。Whisper 預設值另參照 [4.36.1 WhisperConfig](https://huggingface.co/docs/transformers/v4.36.1/en/model_doc/whisper#transformers.WhisperConfig) 與 [Trainer](https://huggingface.co/docs/transformers/v4.36.1/en/main_classes/trainer#transformers.Seq2SeqTrainingArguments)。其餘涉及 **4.36.2 具體執行行為** 的描述，均為相鄰版本原始碼與實測支持的推論，沒有聲稱跑過該版。

| 版本 | requirements、安裝與程式差異 | 以 4.36.2 執行的判定 | 來源 |
|---|---|---|---|
| A | `transformers>=4.31.0`，datasets ≥1.18，沒有鎖定版本。舊 Windows 安裝檔逐項安裝，未鎖定 4.36.2。使用 `evaluation_strategy`、`group_by_length`、`overwrite_output_dir`、舊認證引數、`tokenizer=feature_extractor`，沒有 dtype | **介面一致／強**。合適的舊版相依套件、可讀語料、模型路徑、CER 及適合 fp16 的硬體下可能執行。原附資料無法完成／確證 | A `requirements.txt:1–10`、`setup_venv.bat:36–65`、`run.sh:6–40`，A 44–56、446–469、496–545、662、697–707，`flags_envs.txt:1–2`，`wav.tsv:2–7` |
| B | 仍為 ≥4.31.0，另限 numpy <2、datasets <4，加 jiwer。兩種安裝器都讀 requirements。已改 `eval_strategy`，模型載入仍無 dtype，Trainer 仍傳 tokenizer | **依賴範圍一致／提示，原指令不一致／確證**。4.36.2 無此旗標。改回舊名後單看 Python 介面有機會執行 | B `requirements.txt:1–8`、`setup_train_env.sh:63–73`、`.bat:50–62`、`train.sh:53`、`train.bat:57`，B 452–476、505–554、711–720，`flags_envs.txt:3–4`、`flags_flux.txt:3–4` |
| C、D | **`transformers>=5,<6`**，仍限 datasets <4。啟動器用 `eval_strategy`、`sortish_sampler=True`，拿掉 group_by_length、overwrite_output_dir 和顯式 use_auth_token。改用 `token=`、`dtype=`，依簽章選 processing_class 或 tokenizer | **不一致／確證**。指定環境排除 4.36.2，舊解析器也不接受評估旗標。即使只修旗標，dtype 仍高度可能造成 TypeError／強 | C、D `requirements.txt:1–8`、`setup_train_env.sh:11–16,77–94`、`.bat:6–20,82–102`，C 508–565、733–750，D 534–592、770–786，`flags_envs.txt:5–10`、`flags_env-t5.txt:5–10` |

所有版本的 `check_min_version("4.31.0.dev0")` 僅設下限，未檢查後面用到的每個 API。4.37.2 和 5.15.0 都認得 sortish_sampler。T37 的 argparse 會拒絕剩餘參數。對現有設定物件傳入 `dtype`，4.35.2、4.37.2、4.44.0 實測都傳至 Whisper 建構函式而失敗，同環境傳 `torch_dtype` 成功，5.15.0 兩者皆接受。認證參數與 Trainer 分支本身沒有同樣的排除力，預設也不要求登入。依據為 A 45–56、B 至 D 45–61，T37 `hf_argparser.py:331–347`、`modeling_utils.py:2868–2902,3574–3594`、`models/whisper/modeling_whisper.py:1662–1669`、`trainer_seq2seq.py:42–52`，T5 `trainer_seq2seq.py:56–68`，T37／T5 `training_args_seq2seq.py:58／55`，`envs-env-t35.log:17–19`、`envs-env-t37.log:21–23`、`env-t44.log:25–27`、`env-t5.log:13–17`。另見 Datasets 2.15 的 `load.py:1884–1885,2087–2093`，舊認證引數在該版可用但已棄用。

### 完整訓練目錄與發布目錄

各版儲存順序相同。先寫 feature extractor、tokenizer、config，再由輸出目錄建 processor。交給 Trainer 儲存的是 feature extractor。訓練後另存模型、指標、狀態，評估後再存評估指標。模型卡帶入 `finetuned_from`、ASR 任務、`csv` 與資料集組合。啟動器沒開 `push_to_hub`，走本機 `create_model_card`。見 A 681–707、717–771，B 695–720、731–785，C 717–750、760–814，D 751–786、795–850。

| 發布端觀察 | 一般成功執行至結尾時的預期 | 判定與等級 | 來源 |
|---|---|---|---|
| HF 有單一 `model.safetensors` | 4.36.2、4.44.0 預設安全格式，5.15 同樣用 safetensors。4.31.0 預設寫 `pytorch_model.bin` 的版本，4.x 關閉安全格式也可能寫 bin。FP32 large-v2 還可能分片 | 全一致／提示，單看副檔名辨識力低 | `trees.tsv:3`，T31 `training_args.py:781–784`，T37 `modeling_utils.py:2206`、`training_args.py:833–838`、`trainer.py:2947–2966`、`utils/__init__.py:208–215`，T44 `training_args.py:973–977`，T5 `modeling_utils.py:3502–3505` |
| HF 有 1,260 個 F16 張量，`torch_dtype=float16`。V2 為 1,259 個 F32 張量 | A、B 一般以 FP32 參數搭配混合精度。C、D 只有 bf16 才走 bfloat16，fp16 明確載為 FP32。一般 AMP 不會自動把儲存參數轉成 FP16。5.15 寫的是 `dtype` | **全不一致／強**，限直接輸出。另轉 FP16 可解釋。實際計算精度無法判定 | `headers.tsv:2–9`，HF `config.json:46`，A 539–545，B 548–554，C 551–566，D 577–592，T37 `modeling_utils.py:2328–2334,3528–3542`，T5 同檔 3392–3408 |
| HF 的 `proj_out.weight`、`model.decoder.embed_tokens.weight` 分占兩段，各 51,865 × 1,280，雜湊相等 | 共用參數的標準安全存檔一般會去重。四版函式庫測試與小模型實跑都沒另存 proj_out。複製張量或其他轉存方式能留下兩份 | **全不一致／強**。能辨別標準存檔路徑，無法指認訓練程式 | `headers.tsv:2–3,6–7`，T37 `models/whisper/modeling_whisper.py:1662–1669`、`modeling_utils.py:2407–2434`，T5 Whisper 同檔 965，`mini_files.tsv:6–7,18–19`，四份 `*.model.log` 末行 |
| HF 有分詞器六檔及前處理，沒有 `merges.txt` | 4.x 對照會多寫 merges，5.15 對照僅有合併式 tokenizer 與設定等檔案。HF 的 `tokenizer.json` 本身仍有 BPE 合併表 | 全套清單不一致／提示，檔案挑選即可解釋 | `trees.tsv:3–11`、`hashes.tsv:6,10,20`，T37 `tokenization_utils_fast.py:638–685`，`envs-env-t37.log:10–18`、`env-t5.log:7–11` |
| HF 歷次樹均無 `training_args.bin`、`trainer_state.json`、`train_results.json`、`eval_results.json`、`all_results.json` | 全版一般根目錄會有這五檔 | 原樣目錄全不一致／確證。是否用 Trainer 無法判定 | `trees.tsv:2–11`，T37 `trainer.py:227–231,2958–2966`、`trainer_pt_utils.py:995–1042`，T5 `trainer.py:3852–3889`、`trainer_pt_utils.py:928–976`，`mini_files.tsv:1–28` |
| HF 沒有 checkpoint 目錄、最佳化器、排程或亂數狀態 | 預期 `checkpoint-1000/`、`checkpoint-2000/` 內有模型、狀態、optimizer.pt、scheduler.pt、rng_state 等。根目錄本就不一定有 optimizer。Trainer 推送時也可略過整個 checkpoint | 完整本機目錄全不一致／提示。對訓練來源無法判定 | A `run.sh:14–26`，B、C `train.sh:45–57`，D `train.sh:48–60`，T37 `trainer.py:2357–2406,2460,3759`，T5 同檔 3079–3133、4119，`mini_files.tsv:4–13` |
| HF 與 CT 建庫時已有 `.gitattributes`，首次權重提交標題皆為 `upload`，沒有 README，之後才有自訂卡與授權檔 | 本機完整輸出通常留下自動產生的卡，內含資料組合及訓練超參數。HF 卡第 41、89–92 行反而列出 CT 的檔名 | 原始卡全不一致／提示。上傳工具與操作者流程無法判定 | `trees.tsv:2–11,12–21`，HF `README.md:18–24,36–44,82–104`，`mini_README.md:1–20,34–52` |
| CT 有 `model.bin` 和 `vocabulary.json` | 公開程式不做 CT2 轉換。對齊後兩格式全部 1,259 個共同張量相等，CT 的四組設定、詞表、tokenizer、前處理也對得上 | 作為同模型另行轉檔一致／強，作為直接輸出全不一致／確證 | CT `README.md:20–26`、`config.json:2–290`，`ct.tsv:2–8`，`../codex-lineage/CODEX_LINEAGE.md:29–31`，各版儲存段落同上 |

**快取限制。** 兩庫各只看到一個 `refs/main` 和一個快照，單靠快取會漏掉 HF 的 LICENSE 與兩庫的 `.gitattributes`。上表取先前保存的 Hub API 各十次 main 檔案樹補足。對照組只作正面例證，thomas0104 的 `only-char` 和 `nan_tw` 都看得到狀態與三份指標，權重格式各異。Breeze 25 的快取較精簡，兩個 Breeze 26 快取僅 Speech-AI-Research-Center 那份有 training_args.bin。無法由此估計某套軟體的使用機率。見 `cache.tsv:2–4,7–8,15–17`、`trees.tsv:2–21`。

## 4　多語、文字處理與時間戳

| 可觀察現象 | 程式會做什麼 | 判定與等級 | 來源 |
|---|---|---|---|
| HF 卡標示 zh、nan、hak、en，只有一套權重 | A、B、C 只有全域 `--language=zh`。可事先將四語放進同一份 TSV，或分階段續訓。若用 `ds1+ds2`，迴圈反覆指定 train、eval，**各只留最後一份**。同一資料集內的 train 和 validated 則會串接 | 單一前綴支援多語的可能性一致／提示。A–C 的原指令無法實現跨資料夾混訓／確證。原始語料組合無法判定 | HF `README.md:3–8,18–24`，A 415–469、560–563，B 451–477、575–577，C 454–480、595–599，D 489–491 |
| D 新增 `ds:lang`，比權重上傳晚八個多月 | D 把 lang 加到各筆資料後串接，未指定時回退全域語言。預設只選中、英。逐筆切換有 `isinstance(batch, dict)` 條件。實測 Datasets 2.15.0、3.6.0 及小實驗的 4.4.2 都給 LazyRow，該條件為假。英文列雖有 en，實際仍取得 50260（zh） | D 的程式意圖和實測行為不一致／確證，限所測環境。釋出版曾否逐筆切換無法判定 | D 427–467、476–506、621–625、689–710，`lazy_env-t35.txt:1–4`、`lazy_env-aux.txt:1–4`、`mini.log:770–780`，Datasets 3.6 `formatting/formatting.py:264,373,453` |
| HF 無 nan、hak 專屬語言 ID | A 與 HEAD 的 README、HF 卡都把 nan、hak 列為可傳值。直接呼叫 `set_prefix_tokens(language="nan")` 或傳 hak，四版快版分詞器均報 ValueError。全域傳入會在開始設定時失敗，逐筆分支若沒執行則可能被略過 | **文件範例不一致／確證**，限實測版本。4.36.2 同樣報錯屬強推論。語言標籤不能證明模型有專屬 token | A `README.md:132–136`，D `README.md:186–191`，HF `README.md:74–80`、`generation_config.json:114–214`，T37／T5 `models/whisper/tokenization_whisper_fast.py:482–520`／`tokenization_whisper.py:617–635`，四份分詞測試紀錄見第 6 節 |
| API 對四個標示語種都能走 zh | A 的檔案與串流路徑直接指定 zh。HEAD 的兩個解析器接受 zh、id，en、nan、hak 和未指定都回退 zh，故不能概括成所有輸入均固定 zh | 與全域 zh 一致／提示。推論政策不識別訓練標籤 | A `api/file_asr.py:282,459`、`api/stt_streaming/src/asr/faster_whisper_asr.py:160–171`、`asr_core.py:161`。HEAD `api/file_asr.py:379–386,483–485,651–655`、`api/streaming_asr.py:365–372,420`、`api/stt_streaming/src/asr/faster_whisper_asr.py:160–170` |
| 實測兩句英文都是小寫，均無原句句末標點 | 全版 `do_lower_case=True`，對文字呼叫 `.lower()` 後交給 tokenizer。沒有顯式去標點、數字轉換、繁簡轉換或呼叫 Whisper normalizer。評估與 API 的文字清理不等於訓練標籤處理 | 小寫全一致／提示。是否另有正規化無法判定 | A 247–249、622–628，B 252–254、636–642，C 252–254、658–664，D 252–254、684–700、736–747，`decode.tsv:3–6` |
| 1,501 個時間戳詞元的嵌入列全變，中位 L2 位移 0.04258 | 全版設 `predict_timestamps=False`，一般純文字標註有 50363，移除的是開頭 50258。此設定不會掃除文字中刻意嵌入的時間戳。共用輸出投影下，即使從未當過正解，softmax 競爭仍會更新該列 | **與無時間戳標註全一致／提示**。有無時間戳監督無法判定 | A 305–315、561–563，D 310–322、621–625、692–700，T37 分詞器 502–534、Whisper 模型 1662–1669、1771–1779，`weights.txt:5`，`../codex-training-extent/results/token_stats.tsv:18,138`、`control.tsv:2` |

**CPU 解碼抽查。** 用 CT 原始推論檔，faster-whisper 1.2.1、CTranslate2 4.9.4、CPU int8、beam 1、溫度 0、無時間戳、無 VAD。依快取四個 sample 資料集的 `refs/main`，各取 `test/test-000000.tar` 前兩筆，以 zh 解碼，英文另跑 en。共八段、十次解碼。英文首句在兩個前綴下都把 Joe Keaton 解成 `joel keton`，第二句均為 `she'd be alright`（忽略開頭空格）。兩句國語與參考文字相同。台語第一句「我沒咧驚」輸出「我沒有兒子」，客語兩句也有多處差異。這只顯示該設定下的輸出，不能拿來估計整體準確率、判定訓練語言或資料是否入訓。[逐筆原文、輸出、快照與音檔雜湊](results/decode.tsv) 第 1–12 行，`scripts/decode.py:6–28`。先前另用不含時間戳正解的合成輸入做一步更新，同樣使所有時間戳列改變，提供了具體反例，見 `../codex-training-extent/CODEX_TRAINING_EXTENT.md:185–189`。

## 5　權重能排除什麼

重新從兩份 safetensors 逐張量掃描，以 V2 為分母，排除 HF 重複的投影一次，保留固定位置表。1,543,304,960 個對應元素中，1,534,233,294 個不同。全模型相對 L2 位移為 **2.9821%**，每座標位移均方根為 **0.0009752**。程式與結果見 `scripts/weights.py:7–56`、[weight_scan.tsv](results/weight_scan.tsv) 第 2–1260 行、[weight_groups.tsv](results/weight_groups.tsv) 第 2–77 行、`weights.txt:1–5`。單靠移動的範圍，不能證明每一步都開放所有參數。

| 權重觀察 | 各版公開配方的意涵 | 判定與等級 | 來源 |
|---|---|---|---|
| 編碼器、解碼器各 32 層和兩個卷積均有改變。共同張量只有固定編碼器位置表完全沒動 | 都傳 `--freeze_feature_encoder=False`，未指定 `freeze_encoder` 時為 false。Whisper 本身凍結編碼器位置表 | 全一致／提示。與從 V2 全程凍結整個編碼器且無其他改動不一致／確證 | A 117–124、552–557、`run.sh:31–34`，B、C `train.sh:62–65`，D 122–129、606–619、`train.sh:65–68`，T37／T5 Whisper 模型 1108–1109／570，`weight_groups.tsv:39–43`、`weights.txt:2–3` |
| 解碼器位置 0–447 每列都變。第 447 列即使容許最佳純量縮放，殘差 0.03507，約為一次 FP16 捨入保守界 0.000249 的 141 倍 | 只有隨附語料時，任何一筆標籤的保守上界都不超過 40 個位置。沒有梯度或先前動量可更新末列 | **從 V2 只用各版範例全不一致／確證，限下述假設**。換長標註或已有此變化的起點就無法排除 | `corpus.tsv:2–41`、`weights.txt:4`、`../codex-training-extent/results/last_position.tsv:1–2`、`positions_control.tsv:2–449` |
| 位移 2.9821%，最大座標 0.01758575 | 在相近微調對照中偏大。單看 AdamW 算式，2,000 步、峰值 10⁻⁵ 並未小到無法達到 | **全無法判定**。偏大僅為提示，無法反推步數、批次或學習率 | `scale.tsv:2–4`、`adam.tsv:2`、`../codex-training-extent/results/adam_bounds.tsv:5–7` |
| 全為 FP16，去重後有 87.39% 的值無法以 BF16 精確表達 | 不支持整份最終參數直接由 BF16 無其他數值運算轉成 FP16。FP32 主參數配 FP16 或 BF16 自動混合精度，再另存 FP16，均可能產生此現象 | 直接 BF16 轉檔不一致／強。訓練算術精度全無法判定 | `headers.tsv:6–9`、`scripts/weights.py:23–25,31–48`、`weights.txt:1`，D 577–592 |

### 為什麼隨附範例可以排除

A 六個 WAV 均為 0 位元組，無法正常解碼。B、C 六個檔案其實是同一個一秒 WAV，標註仍為 `text_01`、`text_02`。D 的預設兩個資料夾才有中、英文短句，train 與 validated 重複。這些是 Git 隨附範例，與 HF 的四份 demo 是不同材料。`wav.tsv:2–34`、`corpus.tsv:2–41`、D `README.md:53–57,79–82`。

對這些具體字串，Whisper 的位元組 BPE 文字長度不超過小寫後 UTF-8 位元組數，最長 36。加上起始、語言、任務、無時間戳、結尾，再扣掉 collator 移除的起始，最多 40。實測 D 的訓練列只有 10–14 個位置。標準右移不增加序列長度，位置嵌入只取實際長度，評估生成沒有反向傳播。**位置表與輸出詞表不同**，第 447 個位置不會因 softmax 而更新。此處假定由 V2 原始位置表開始，無其他階段、無重設、無額外損失或外來動量，AdamW 權重衰減為零。換成自己的長逐字稿、提示串接或續訓皆超出排除範圍。225 是評估生成上限，也無法據此推算音訊秒數。依據為 D 310–322、684–720、813–819，T37 `models/whisper/modeling_whisper.py:230–238,1258,1389–1397,1750–1753`，T5 同檔 210–212、1064–1067，`mini.log:770–777`，`scripts/audit.py:51–60`。

### 2,000 步是否夠大

四版均指定每裝置 4 筆、累積 1 次、峰值 10⁻⁵、暖身 500、共 2,000 步、fp16 和 gradient checkpointing。一般單卡且每步滿批是 8,000 次取樣，可重複。取預設線性排程、AdamW、β₁=0.9、β₂=0.999、ε=10⁻⁸、衰減 0，學習率總和為 0.010。實作可能因 PyTorch 版本使用 fused AdamW。見 A `run.sh:14–40`、B、C `train.sh:45–65`、D `train.sh:48–72`、`train.bat:54–78`，T37 `training_args.py:735–749,1089–1096`、`optimization.py:101–107`，T5 `training_args.py:777–831`。

* **經驗對照只給尺度。** 兩個同基底、峰值相同、暖身 500、記載 5,000 步的 thomas0104 模型，位移為 0.669% 與 1.697%。若假設方向持續而按步數線性縮放，2,000 步約 0.268%、0.679%。若假設增量互不相關而按步數平方根縮放，約 0.423%、1.073%。不同基底的 SH 約為 0.850%、1.344%。這些都低於 2.982%。對照組批次為 2 或 16，資料、梯度相關性與文字長度不同，兩個同基底對照還共用語料來源。這些情境不是預測區間，不能斷言步數一定更多。[scale.tsv](results/scale.tsv) 第 2–4 行，`../codex-training-extent/results/calibration.tsv:2–5`、同目錄上層 `CODEX_TRAINING_EXTENT.md:68–77,97,118`。
* **數值上不能以 0.010 作硬上限。** Adam 的一、二階動量使用不同時間尺度，正規化更新可以大於 1。先前條件式上界為 0.05184，超過扣掉捨入後所需的 0.017578。另以單一座標測試，從零動量開始，令第 t 步梯度為 `1e-6 × exp(0.00285 × (t−1000))`，套用偏差校正與上述排程，累積位移 0.01759063，捨入 FP16 後恰好得到實際最大位移座標的終值。這僅示範最佳化器算式容許該尺度，沒有證明 Whisper 的實際損失會產生這串梯度。見 `scripts/audit.py:163–174`、[adam.tsv](results/adam.tsv) 第 2 行、`../codex-training-extent/results/adam_bounds.tsv:7`。

## 6　實驗紀錄、來源索引與限制

### 兩步 CPU 微調

在隔離目錄以 Git blob `32bab5531eac5558a3edf2f8a7e5832c71689cd1` 的審閱後副本執行，僅另讀 HEAD 的 TSV、WAV。沒有執行儲存庫的安裝器、啟動器、CER 或其他程式。使用 [Whisper-small @ 973afd2](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d)、Transformers 4.57.3、Datasets 4.4.2、torch 2.9.0、evaluate 0.4.6、accelerate 1.12.0。**此環境與 4.36.2 及 HEAD 要求的 5.x、Datasets <4 都有差異。** 詳見 [mini.patch](results/mini.patch) 第 1–19 行、`scripts/mini.py:8–49`、`mini.log:1–4`。

改動包括停用需外部資源的 CER 載入、列印前綴、只評估 loss、CPU FP32、批次 1、暖身 1、共 2 步、每 2 步存檔與評估。沙箱禁止多程序管理器建立連線，改用預設單程序前處理。保留原本的資料讀取、語言判斷、分詞、梯度檢查點及 Trainer 儲存程式。第一步學習率為零，兩步只用來觀察流程。

| 實驗結果 | 與 HF 的關係 | 判定與等級 | 來源 |
|---|---|---|---|
| 8 筆訓練列，2 筆評估列，皆為 `50258 50260 50359 50363`，實際 global_step 為 2 | 儲存的快版範本多了 zh 和 transcribe | 範本不一致／強。原訓練前綴無法判定 | `mini.log:770–780,2461,2472`、`mini_trainer_state.json:7–24`、`mini_diff.tsv:100–102` |
| SpecAugment 關、dropout 0、時間機率 0.05、頻率機率 0、長度 10、快取關 | 方向與靜態分析相同，模型尺寸與版本差異另計 | 不一致／強 | [mini_diff.tsv](results/mini_diff.tsv) 第 2–46 行，`mini_config.json:4,18–19,25–34,43–44` |
| 主設定 forced_decoder_ids 為 null、suppress_tokens 缺鍵，生成設定保留原始表。主設定 max_length、begin_suppress_tokens 在此版本變 null | 前兩項相符。後兩項不能直接套用到 4.36.2 | 前兩項一致／提示，跨版本格式無法判定 | `mini_diff.tsv:8,24,33,42,49,53,57,62`、`mini_generation_config.json:44–61,164–169` |
| 根目錄有訓練參數、狀態、指標與產生的卡，checkpoint-2 有最佳化器。單份模型 479 個 FP32 張量，沒有重複投影 | 支持完整輸出和發布內容的差別，無法用來測試 GPU 混合精度或推論原始步數 | 完整清單不一致／提示 | [mini_files.tsv](results/mini_files.tsv) 第 1–28 行、`mini_README.md:1–18,34–52` |

### 可重查的來源

可先用 `python3 -B scripts/check.py` 核對隨附的表格、報告連結與主要數值，不需下載權重或執行訓練。完整重算需要原工作區與下列環境。

* [scripts/reproduce.sh](scripts/reproduce.sh) 列出本機離線重跑順序及環境，選項 `--mini` 另做兩步實驗，需要約 4 GB 暫存空間。沒有安裝或變更既有環境。交付保留試跑設定、狀態、差異、檔案清單、紀錄與分詞器存檔對照，省去實驗權重與最佳化器。重跑後日誌的時間、警告順序與速度可能有異。
* 本文 T31、T35、T37、T44 分別是 `$CONDA_ENVS/{env-t31,env-t35,env-t37,env-t44}/lib/python3.10/site-packages/transformers/` 的 4.31.0、4.35.2、4.37.2、4.44.0。T5 是 `$ENV_T5/lib/python3.12/site-packages/transformers/` 5.15.0。「Whisper 模型」指該目錄內 `models/whisper/modeling_whisper.py`。Datasets 2.15.0、3.6.0 在上述 env-t35、env-aux 的 `site-packages/datasets/`。版本來自各環境的套件版本與測試紀錄。
* 內文省略目錄的 TSV、log、txt 與 `mini_*` 均在 [results/](results/)。[roundtrip.py](scripts/roundtrip.py) 第 14–44 行實測分詞、前處理與關鍵字。[save_probe.py](scripts/save_probe.py) 第 9–30 行另以縮小的隨機 Whisper 和 V2 生成設定測標準模型存檔。紀錄為 `envs-env-t35.log:1–19`、`envs-env-t37.log:1–23`、`env-t44.log:1–27`、`env-t5.log:1–17` 和同名 `.model.log`。沒有把實驗模型當成發布權重。
* [flags.py](scripts/flags.py) 第 8–16 行只解析啟動器中屬於 Trainer 的選項，未執行 shell、初始化完整訓練裝置或檢查所有相依套件。[lazy.py](scripts/lazy.py) 第 2–7 行獨立檢查 map 資料型別。兩項測試都不能保證某版環境能端到端成功訓練。
* [audit.py](scripts/audit.py) 第 30–105、106–155、156–206 行分別核對歷史與檔案、逐鍵比較、計算尺度和整理對照。[weights.py](scripts/weights.py) 第 7–56 行直接讀兩份檔頭與數值。[decode.py](scripts/decode.py) 第 6–28 行只讀 tar 成員，未將音檔寫到工作區。

**判定的邊界。** 最接近發布時點的 A 版與部分設定、4.36.2 介面及未關閉快取都相容。仍須解釋非預設訓練設定、分詞器、儲存精度、投影重複與實際語料。能直接釐清歷史來源的材料包括當時的指令和程式修訂版、輸入設定與資料清單、帶步數的原始檢查點，以及可連到發布 SHA-256 的匯出紀錄。目前證據足以辨認多個公開預設值的衝突，無從斷定團隊內部有無沿用相同程式。
