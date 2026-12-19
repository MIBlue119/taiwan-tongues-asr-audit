# Taiwan Tongues ASR CE v1.0 的權重從哪裡來？

**獨立查核增補版｜2026 年 12 月 19 日｜數位發展部數位產業署兩份 v1.0**

**兩份 ADI v1.0 的權重完全相同，均已偏離 OpenAI Whisper large-v2。** 在快取中逐值比較的 **8 個台灣相關候選庫（7 組不同權重）** 之內，未找到 ADI 與其中任一版共用額外微調檢查點的證據。若計入 OpenAI 初版、large-v2 和 SYSTRAN 格式對照，共有 **11 個外部同形庫、9 組不同權重**。兩份 ADI 加上上述 11 庫，全數跑完 78 對比較。[快取清冊](results/cache.tsv)及[配對結果](results/joint_pairs.tsv)

**最近鄰是 XA9 的台灣華語 CT2 版，差距很小。** 以 ADI 的 L2 範數為分母，XA9 距離 2.978951%，OpenAI large-v2 距離 2.979039%，差 0.000088 個百分點。去掉詞嵌入表，順序反轉。XA9 與 ADI 相對原版的差分餘弦只有 0.00834，無法據此把 XA9 或它指稱的母檔認定為 ADI 上游。[直接相減複核](results/nearest.tsv)及[各候選摘要](results/adi_summary.tsv)

| 公開版本 | 與另一份 ADI 及外部候選的關係 | 證據分級 |
|---|---|---|
| [可續調版 HF](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/tree/44a55e62fef44a5508ad146ca6120e850a98ecaf) | 與 CT 逐值相等。外部最近為 XA9，僅看 Transformer 層則以 V2 與等值的 SY 並列最近。 | **確證** 排除原樣交付 V2 或已測微調版。**強證據** 支持 V2 系譜，不支持所測線性合併。**無證據** 能認定直接母檔或訓練者。 |
| [推論版 CT](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/tree/377a5ad846a925b37caea7e4f3973181b76671d0) | 與 HF 跨格式相等，外部排名、各層差異相同。 | **確證** 與 HF 共用參數值。**強證據** 符合單純 CT2 轉檔。**無證據** 顯示轉檔伴隨額外微調。無法單憑相等判定轉換方向。 |

**另有 60 個 large-v2 類線索庫未比權重**，原表 47 個、增補 13 個。包含後續版本、重複轉檔、語種對照、尚待核實形狀者及受限庫，不能視為 60 個獨立且時間上可行的母模型。完整名稱見[未比清單](results/unchecked_large_v2.tsv)與文末逐庫表。另有結構未知或只見調適器的線索。**未能完成 HF 全站普查**，證據不支持認定任何個人或公司一定從原檔自行訓練，也不支持認定其沿用了特定他人權重。[統計範圍](results/scope.json)

本文以**確證**（conclusive）表示可重現數字或具名紀錄，**強證據**（strong）表示多項觀察一致，**提示**（suggestive）表示仍待驗證，**無證據**（no evidence）限於受測範圍。研究由 OpenAI Codex（GPT‑6）統籌，GPT‑6.3 Astra（max）分查及複核，細節見第六節。

## 一、兩個檔案代表幾個模型？

兩個儲存庫的模型卡都列出 `openai/whisper-large-v2`。一份標為可繼續微調的 [Transformers 版](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0)，一份標為微調後轉出的 [CTranslate2 版](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0)。[官方 GitHub](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE) 教學中的 large-v3 是參數示例。模型卡有沿用檔案清單的情形，例如 HF 卡也提到 model.bin，實際檔案和架構以下表及[原始清單](results/inventory.tsv)為準。

| 版本 | 可核對的權重提交日 | 檔案與位元組數 | 本機重算 SHA-256 |
|---|---|---|---|
| HF | [2025-10-01，75bad7d](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/commits/main) | [model.safetensors](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/blob/main/model.safetensors) · 3,219,534,264 | `4296fd2ed08fcaa4f72f5fd156b653d3b48bcacc2228169f5f9c7d414da300c0` |
| CT | [2025-10-01，d7f1af1](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/commits/d7f1af144a6ff842e8ace2333077e2a5aac98380) | [model.bin](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/blob/1e9418fc6253a7308be830d4fb0a3968d59bc5ef/model.bin) · 3,086,913,037 | `69dd94eda9f4bbfe56f1d11d5074e7798ad9ba30c8fa336b539dbc94dba6ef00` |

兩個提交都顯示帳號 `suanan`。沒有以此推定真實身分或雇主。提交日也不能當作首次對外開放日或訓練完成日。[公開指標](results/hub_blobs.tsv)和[本機完整雜湊](results/weight_hashes.tsv)相符，分別記錄了遠端檔案頁及本次測量的修訂版。

**確證。** [HF 檔頭](results/HF.tsv)有 1,260 個張量。其中 `proj_out.weight` 與 `model.decoder.embed_tokens.weight` 的 51,865 × 1,280 個 FP16 元素完全相同，重複儲存占 132,774,400 位元組。[CT 檔頭](results/CT.tsv)讓投影引用詞嵌入。兩檔大小相差 132,621,227 位元組，除重複矩陣外還有檔頭、合併矩陣、補零偏差及格式欄位差異。兩庫各有一個多語模型，沒有四個各自獨立的語言權重檔。

拆開 CT 的自注意力 Q/K/V 和跨注意力 K/V、核對 96 組額外 K 偏差全為零，排除重複的投影矩陣後，**1,259 個對應張量、1,543,304,960 個數值全部相等**。按名稱排序，將形狀與 FP16 位元組一起雜湊，兩者都是 `778806d5e4c0823ac12ef793339baafc8a3705d91237691cde56edebf8c4e2ce`。這確認了權重等價，未測兩個推論框架在不同解碼選項下是否輸出相同逐字稿。[解析程式](scripts/compare.py)與[第二次核驗](scripts/verify.py)可重跑。

## 二、模型卡、設定和詞元透露了什麼？

| 可重現的觀察 | 證據能支持到哪裡 |
|---|---|
| HF、CT、V2 的 tokenizer.json 都是 2,480,466 位元組，SHA-256 同為 `27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566`。HF 和 V2 的 added_tokens.json、vocab.json、tokenizer_config.json、special_tokens_map.json、normalizer.json 各自完全相同。 | **確證** 使用相同的序列化資源。原版已具備這些特徵，辨別下游作者的能力有限。[檔案清單](results/inventory.tsv) |
| CT 的 vocabulary.json、HF 解析的詞元對照和 V2 一致，51,865 項。起始轉寫標記 50258，英語 50259，中文 50260，轉寫 50359，停用時間戳 50363。未新增 `<\|nan\|>`、`<\|hak\|>`。HF 的 lang_to_id 與 CT 的 lang_ids 均為 99 個語種，CT 為 50259 至 50357。 | **確證** 沒有這兩個自訂語言標記。無法用此判斷模型是否學過台語或客語。B25、B26、SH 的解析對照也相同。TH、SY 明列 50,364 項，少列 1,501 個時間戳。TW 另將 50279 寫作 iw，V2 寫作 he。這是檔案呈現差異。[解析結果](results/metadata.json) |
| HF 為 32 層編碼器、32 層解碼器，寬度 1,280、80 個 Mel 頻帶，`_name_or_path` 指向 V2，Transformers 4.36.2，config 的 forced_decoder_ids 為 null。generation_config 則為 `[[1,null],[2,50359]]`，有 88 個 suppress_tokens，與 CT 的 suppress_ids 相同。HF 的 generation_config 與 V2、B25、B26 各只差版本欄。 | **強證據** 架構、生成設定與 V2 相容。V3 是 128 個 Mel 頻帶、51,866 個詞元，未列入同形權重排名。設定欄可以被複製或事後修改。[設定](results/metadata.json)及 [V3 檔頭](results/V3.tsv) |
| HF 有 SpecAugment、dropout 0.1、mask_time_prob 0.3、mask_feature_prob 0.1。B25、B26、TH 的 apply_spec_augment 為 false，dropout 0。B25、B26 版本為 4.48.3、4.49.0。HF、CT、B25、B26、TH 的 339 位元組前處理設定相同。CT 的 config.json 與 SY 逐位元組相同，model.bin 大 75 位元組，CT 多出 decoder/alibi_use_positive_positions 和 decoder/scale_alibi 兩個值為 0 的欄位。 | **提示** 匯出或設定有差異。無法由設定還原當時訓練流程。[設定](results/metadata.json)、[CT 結構](results/CT.tsv)、[SY 結構](results/SY.tsv) |
| 去首尾空白後取至少 30 個字元的不重複行，兩份 ADI 卡各有 25 行，彼此重合 21 行，分別與其他快取卡只重合 0 至 1 行。 | **提示** 同案說明大量共用。未發現其他受測卡有大段逐行重合，未測翻譯或改寫。[原始計數](results/cards.tsv) |

**相同大小可能誤導。** [paulpengtw 的 Breeze-ASR-26 轉檔](https://huggingface.co/paulpengtw/faster-whisper-Breeze-ASR-26/commit/57652563066887d96898cce3f57e1d5bf61b8960)和 [shooding 的台語微調轉檔](https://huggingface.co/shooding/taiwan-breeze-asr-26/commit/4fa41c69d0df5ff82a9b38851908ce4123ddc8df)都和 CT 同為 3,086,913,037 位元組，三者 SHA-256 卻分別以 `9c4b0ef7`、`a563e6ce` 和 `69dd94ed` 開頭。另有 [EricChang 的轉檔機器人提交](https://huggingface.co/EricChang/openai-whisper-large-v2-Lora/commit/bc4e828756f2720df59d43244fbc2d83aa0953b1)之 model.safetensors 和 OpenAI V2 的 SHA-256 完全相同。這只確認該筆提交的主權重，未核另存的 LoRA 或合併結果。[提交指標](results/commit_weights.tsv)

### 陽明交大研究中心、客語與台灣華語的三個關鍵查核

**陽明交大與聯發科的 Breeze-ASR-26 權重逐位元相同，確證。** [中心版 NY](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/tree/15fe0db5389df2e51d6d08f8bee65f5768b68e32)與[聯發科版 B26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/tree/7b992682e7f5ceedd0a41ebec240f01ba469d19e)的兩個 FP32 分片分別為 4,992,706,480 與 1,180,663,192 位元組。兩邊逐檔重算 SHA-256，第 1 片都是 `78e177c9a5228eed20f1f33485f8288bda5308a077fa7758281088c2a3100535`，第 2 片都是 `9c1f45081c3a2a606a1dc75e02653770956279d2942015587cf4880879952a7e`。同時確認 1,259 個對齊張量的原精度位元相同。設定、索引與詞表也相同，README 有差異。只有 NY 的本機快照含訓練參數檔，不能據此判定 B26 遠端沒有該檔。[重算雜湊](results/weight_hashes.tsv)、[逐檔表](results/aux_files.tsv)、[逐對表](results/joint_pairs.tsv)

[NY 的 training_args.bin](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/blob/main/training_args.bin) 為 5,304 位元組，SHA-256 為 `404f80a4e22a656e2c87fe68b3115c28b9d2b461706c5d72cd3aaa6e87b332c5`。[腳本](scripts/auxiliary.py)只取 ZIP 內 data.pkl，用 pickletools 檢查指令與相鄰常值，不反序列化、不執行物件。[21 個欄位及位移](results/training_args.tsv)包括學習率 0.00001、3 輪、每裝置訓練批次 6、梯度累積 4、暖身 500 步、seed 42、bf16 開啟、fp16 關閉、do_train 關閉、do_eval 開啟。**確證**限於這份檔案存有這些值。它無法證明實際跑了幾輪、從哪一個檢查點開始，或誰操作，更不能套到 ADI。

**客語代理 OU，來源僅有提示。** [ouob 的 CT2](https://huggingface.co/ouob/whisper-large-v2-taiwanese-hakka-v1-ct2/tree/3e3bfa832c9481855b923cf281023986ca24f645)與[受限的 FormoSpeech](https://huggingface.co/formospeech/whisper-large-v2-taiwanese-hakka-v1)同名多一個格式後綴。[李鴻欣的轉檔教學](https://github.com/hungshinlee/whisper-live-client-for-windows)使用相同輸出目錄名稱，沒有建立該上傳帳號與母檔的連結。OU 沒有可據以追溯的來源卡。其 vocabulary.json 與 CT 的位元組相同，解析後 51,865 個詞元也與 V2 相同。OU 設定與 CT 只差 suppress_ids 為空，CT 有 88 項。這些特徵無法辨認專屬母檔。[設定與映射](results/fingerprints.tsv)及[逐檔雜湊](results/aux_files.tsv)。**OU 的陰性結果只適用該 CT2，FormoSpeech 原版仍未比較。**

**台灣華語 XA，母檔連結有歧義。** [快取版本 README](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW/blob/380a4f63c2ee926075bbaa01a4f4d8db79ca2a19/README.md)的連結文字寫 WANGTINGTING 的 vol2，網址卻指向[無 vol2 後綴的一版](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW)。[vol2 目錄](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW-vol2/tree/main)另有兩個分片。兩版都未拿到原始權重，不能從 XA 反推哪一版逐值相同。XA 的 CT2 設定及詞元解析結果和 CT 一致，兩份 JSON 的檔案雜湊卻各自不同。OU、XA 都是實存 FP16，兩者的 model.bin 均與 CT 不同。[檔頭 OU](results/OU.tsv)、[檔頭 XA](results/XA.tsv)、[檔案表](results/aux_files.tsv)、[權重雜湊](results/weight_hashes.tsv)

## 三、哪一個公開模型最近？

令 A 為 ADI，B 為 OpenAI large-v2，C 為候選。主距離為 `‖A−C‖₂ / ‖A‖₂`，並保留初版的 `‖A−C‖₂ / ‖B‖₂`，候選到 V2 為 `‖C−B‖₂ / ‖B‖₂`。差分餘弦為 `〈A−B,C−B〉 / (‖A−B‖₂ ‖C−B‖₂)`。零向量的餘弦以「—」表示。表中編碼器、解碼器及嵌入三欄都是各自的差分餘弦，前兩欄各含所屬嵌入，第三欄另抽兩側位置嵌入與詞嵌入，三欄不能相加。最小單層距離以該層 ADI 範數為分母。[自動彙整表](results/adi_summary.tsv)

<!-- distances -->

| 代號 | 到 ADI，分母 ADI | 到 ADI，分母 V2 | 候選到 V2，分母 V2 | 差分餘弦 | 編碼器 | 解碼器 | 嵌入 | 最小單層距離 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CT | 0.000000% | 0.000000% | 2.982138% | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 0.000000% |
| XA | 2.978951% | 2.982050% | 0.034545% | 0.00834 | 0.00495 | 0.01052 | 0.13036 | 3.993231% |
| V2 | 2.979039% | 2.982138% | 0.000000% | — | — | — | — | 3.993199% |
| SY | 2.979039% | 2.982138% | 0.000000% | — | — | — | — | 3.993199% |
| TH | 3.026876% | 3.030025% | 0.669410% | 0.04013 | 0.01618 | 0.05294 | 0.18252 | 4.027035% |
| B25 | 3.239076% | 3.242446% | 1.312449% | 0.01306 | -0.00008 | 0.01670 | 0.05812 | 3.996877% |
| TW | 3.369288% | 3.372793% | 1.696778% | 0.03918 | 0.02831 | 0.04461 | 0.15066 | 4.304163% |
| SH | 3.830648% | 3.834633% | 2.569225% | 0.05153 | 0.03966 | 0.05939 | 0.18599 | 4.288044% |
| B26 | 6.598332% | 6.605197% | 6.009331% | 0.03841 | 0.04560 | 0.03891 | 0.09872 | 5.782438% |
| NY | 6.598332% | 6.605197% | 6.009331% | 0.03841 | 0.04560 | 0.03891 | 0.09872 | 5.782438% |
| OU | 6.681691% | 6.688643% | 6.107961% | 0.04014 | 0.04873 | 0.03796 | 0.10822 | 7.159343% |
| V1 | 80.739835% | 80.823838% | 80.734092% | -0.01164 | -0.02858 | -0.00083 | 0.03450 | 112.178149% |

<!-- /distances -->

**比較完整度，確證。** [15 個快取目錄](results/cache.tsv)各有一個快照。13 份同形權重都是寬度 1,280、32 層編碼器、32 層解碼器、80 個 Mel 頻帶，實體詞嵌入都是 51,865 × 1,280。每對均按索引比完 51,865 列，**1,259 個可比張量，形狀不符而跳過 0 個**。額外投影與 K 偏差不重複計入。[額外檢查](results/extra_checks.tsv)逐項核對 HF 的 1 個投影及 CT、SY、OU、XA 各 96 個補零偏差。[每對張量收支](results/joint_pairs.tsv)列出各側原始索引數、別名、重複項和共享列數。快取中的 V3 為 128 頻帶、51,866 列，small 為寬度 768、12＋12 層，排除於整體同形比較之外。

[實測程式](scripts/extended_cpu.py)將 FP16、BF16、FP32 先無損轉入 FP32，再以 FP64 取差、累計平方和與內積。不同精度間另測轉為 FP16 後能否相等。所有 78 對共 [98,202 筆逐張量紀錄](results/joint_tensors.tsv)、[4,992 筆逐層紀錄](results/joint_layers.tsv)及[各分區](results/joint_groups.tsv)，包含拔除嵌入後的編碼器及解碼器。先加總平方範數再開根號，未平均張量百分比。原精度位元相同、統一 FP32 位元相同和浮點數值相等分欄記錄。

### 最近鄰的穩定性與局部重用

- **確證，原版不等於 ADI。** V2 與 HF 只有 9,071,666 個值相等，約 0.588%。唯一整張量不變的是編碼器位置嵌入。把 V2 轉為 FP16 後，相等個數仍相同。原版等值的 SY 是格式控制。V1 為同形初版，與 ADI 距離達 80.74%。**強證據**支持 V2 系譜，取得途徑不明。[逐對原表](results/joint_pairs.tsv)
- **提示，XA 只在全模型略近。** XA 自身離 V2 僅 0.034545%。另取 CT、SY、XA 三份 FP16 直接相減，無須從內積推導距離。拿掉詞嵌入表後，V2 距離 2.924711%，XA 為 2.924742%。64 層中 46 層更接近 V2，18 層更接近 XA。詞嵌入一項使 XA 的平方距離減少 0.116447，全模型淨減僅 0.086805。固定的編碼器位置嵌入占 ADI 平方範數約 58%，會縮小全模型相對距離。不同分區的百分比應分開解讀。[直接複算程式](scripts/nearest.py)及[明細](results/nearest.tsv)
- **確證，未發現原封不動或低於門檻的同位置整層。** 對 8 個台灣相關庫逐層檢查，512 次比較中，原精度位元相同為 0，數值相同為 0，相對 L2 小於 0.0001 也為 0。加上三個外部對照則為 0／704，另將候選轉為 FP16 仍無一層達標。台灣候選最小距離為 XA 編碼器第 31 層的 3.9932%，單層最高差分餘弦為 OU 編碼器第 25 層的 0.09077，層號從 0 起算。整個編碼器、解碼器或嵌入群也沒有達標。[各層](results/joint_layers.tsv)、[門檻計數](results/reuse_checks.tsv)及[分區](results/joint_groups.tsv)
- **個別張量有例外。** [接近門檻的明細](results/near_tensors.tsv)顯示，除同案 CT 外，僅 V1、V2、SY、B26、NY、OU、XA 的編碼器位置嵌入與 ADI 數值相同。它也在基底中，不能指認特定下游來源。詞嵌入單獨的差分餘弦最高為 SH 的 0.18681，同一配對限 Transformer 層時降到 0.02645。對應位置的結果不能排除只取部分列、注意力頭或重排後再訓練。[分區原表](results/joint_groups.tsv)

### 對照組與合併試驗

| 比對 | 公開依據 | 實測距離 | 全模型餘弦 | 區塊餘弦 |
|---|---|---:|---:|---:|
| 格式控制 V2 ↔ SY | [SY 說明](https://huggingface.co/Systran/faster-whisper-large-v2)明列 V2 轉檔 | 0 | 無定義 | 無定義 |
| 正對照 B25 ↔ SH | [SH 的模型卡](https://huggingface.co/shaobai880824/breeze-asr-25-local-hokkien_v1)明列 B25 為母模型 | 2.1249% | **0.5647** | **0.6623** |
| 負對照 TH ↔ B25 | [TH 卡](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char)和 [B25 論文](https://arxiv.org/pdf/2506.11130)分別記載從 V2 微調，團隊、資料與時點不同 | 1.4406% | **0.0543** | **0.0028** |
| 補充 TH ↔ TW | [同帳號另一版](https://huggingface.co/thomas0104/whisper_large_v2_nan_tw)，兩卡都列 Common Voice 11 nan-tw | 1.5576% | 0.3966 | 0.1450 |

[全模型](results/pairs.tsv)與[區塊](results/taiwan_summary.tsv)距離以 V2 範數為共同分母。正對照 64 層的餘弦中位數為 0.3936，範圍 0.0924 至 0.8354。[各層統計](results/ranges.tsv)顯示明顯強於 ADI 對受測候選的訊號。負對照的獨立性依公開訓練描述判定，未取得兩方完整訓練紀錄。對照數少，不能把任何一個數字當成普遍的親緣門檻。TH 和 TW 的相似度也說明正餘弦不足以證明誰接續誰。

**全模型或分層線性合併。** 用最小平方法擬合 `A−B ≈ Σ wᵢ(Cᵢ−B)`。允許負係數和任意尺度，包含線性平均及以 V2 為基點的差分加減。下表的解釋比例為 `1−殘差平方和／ADI 差分平方和`，指在同一組權重上能重建多少變化，並非來源機率。

| 候選範圍 | 全模型共用係數 | 64 層各自擬合，僅計層內 | 64 層、詞嵌入及其他張量共 66 組各自擬合 |
|---|---:|---:|---:|
| 初查時已有較早紀錄的 TH、TW、B25、SH | 0.3896% | 0.1863% | 0.4446% |
| 四組再加於 2024 年已有紀錄的 XA | 0.3923% | 0.1888% | 0.4630% |
| 原四組再加較晚的 B26 | 0.4421% | 0.2968% | 0.5608% |
| 加入 OU 和 XA，合計七組，NY 與 B26 只計一次 | **0.4849%** | **0.4192%** | **0.6969%** |
| 七組再加同形初版 V1 作敏感度檢查 | 0.5017% | 0.4649% | 0.7416% |

[逐層係數與單一來源擬合](results/joint_fit.tsv)、[各種分組摘要](results/joint_fit_summary.tsv)與[程式](scripts/joint_stats.py)可覆核。NY 與 B26 逐位元相同，重複放入無法識別各自係數。V2、SY 的差分均為零。七組全域解仍留下原差分範數的 99.76%。分層擬合中，編碼器 32 層合計解釋 0.7209%，解碼器 32 層合計 0.2170%，單層最高 1.9335%。詞嵌入表單獨可解釋 4.9678%。**強證據**不支持以這些候選做簡單線性合併或各層獨立線性合併。模型庫在提交時間上不一定都可作上游，納入較晚版本是為了測數值相似性。

**輕量再微調，無證據指向特定候選。** 七組的全模型餘弦最高 0.05153，與已知母子正對照 0.56471 有明顯距離。正對照的編碼器、解碼器餘弦為 0.17670、0.58419，負對照為 −0.00004、0.06563。ADI 對七組的兩側最大值分別為 0.04873、0.05939。這些數字來自[同一批分區結果](results/joint_groups.tsv)。接近零不能證明獨立訓練。沒有可普遍適用的「輕量」門檻，初始改動很小的版本尤其難排除。即使最佳線性擬合很差，仍無法排除更早或未公開的中間版、後續微調抹去訊號、任意遮罩、非線性合併、蒸餾或共同語料。

## 四、候選、上傳者與時間線

本次彙整 [HF 網頁索引](results/listings.tsv)和[搜尋引擎所見的索引](results/listings_search.tsv)，共 67 個不同來源頁、1,022 個不同識別碼，其中 499 個名稱符合 `whisper[-_]large[-_]?v2`。識別碼可能是相關帳號下的其他資源，名稱也不保證架構。另以論文、模型樹及個別搜尋補入未寫 Whisper 的項目。**[120 筆逐庫查核表](results/candidates.tsv)** 含目標、對照、僅列名線索、轉檔及架構不符者，不能解讀為 120 次權重比對。表中對應網址分為原始 repo 和日期或特定查核依據。未能確認真名、實驗室、日期者均留在帳號或未核實層級。

[檔案頁](results/search_blobs.tsv)、[補查檔案頁](results/hub_blobs.tsv)及[提交差異](results/commit_weights.tsv)三份初查資料表，合計涵蓋 37 個 ADI 以外儲存庫的 38 個不同 SHA-256 值，與目標完整檔案相同者為零。這批也含分片、其他語言、不同架構或量化版本。**確證**只及於所列檔案位元組不同，不能用來排除轉檔。本輪 CPU 比對使用 13 個儲存庫、16 個權重檔，共 61,867,822,360 位元組，同一內容分庫計算。包含 2 個 ADI、8 個台灣相關候選及 3 個基準或格式對照。[計數](results/coverage.json)與[驗算程式](scripts/audit_tables.py)

### 主要候選

日期以可確認的權重提交為優先。「更新」來自 HF 顯示日期，對應版本可能更早存在。無日期者不納入先後推斷。

| 儲存庫與持有人 | 關聯根據、基底或用途 | 上傳或目前可核時間 | 實查 |
|---|---|---|---|
| [openai/whisper-large-v2](https://huggingface.co/openai/whisper-large-v2)（V2） | OpenAI 的原始參考權重 | [2022-12-05 上傳，2023-08-23 加入 safetensors](https://huggingface.co/openai/whisper-large-v2/commits/main) | 全量、設定、雜湊 |
| [Systran/faster-whisper-large-v2](https://huggingface.co/Systran/faster-whisper-large-v2)（SY） | SYSTRAN 卡明示 V2 轉檔 | [2023-03-23 上傳，03-30 修訂](https://huggingface.co/Systran/faster-whisper-large-v2/commits/fecb99cc227a240ccd295d99b6c9026e7a179508) | 全量、CT 結構、雜湊 |
| [thomas0104/whisper-large-v2-nan-tw-only-char](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char)（TH） | 長庚研究線索，V2、CV11 台語，純漢字 | [2023-03-01 已有卡](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char/commit/f3c836b6e932d5c135cf3e19588deef7ddbb654d)，[05-25 權重變更](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char/commit/9a1e0528318d9f7435b54536ea88f42ed647793e) | 全量、設定、雜湊 |
| [thomas0104/whisper_large_v2_nan_tw](https://huggingface.co/thomas0104/whisper_large_v2_nan_tw)（TW） | 同帳號，V2、CV11 台語 | [更新 2023-09-27](https://huggingface.co/models?other=base_model%3Afinetune%3Aopenai%2Fwhisper-large-v2) | 全量、設定、雜湊，僅用 weights_only 模式 |
| [thomas0104/large_v2_nan_tw_so_short_30s](https://huggingface.co/thomas0104/large_v2_nan_tw_so_short_30s) | 同帳號，V2、台語連續劇 | [更新 2023-09-13](https://huggingface.co/models?other=base_model%3Afinetune%3Aopenai%2Fwhisper-large-v2) | 卡與索引 |
| [MediaTek-Research/Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25)（B25） | 聯發科，V2 台灣華語、中英混用，論文稱 Twister | [2025-06-06 模型提交](https://huggingface.co/MediaTek-Research/Breeze-ASR-25/commits/main) | 全量、設定、雜湊，另核多個修訂版 |
| [shaobai880824/breeze-asr-25-local-hokkien_v1](https://huggingface.co/shaobai880824/breeze-asr-25-local-hokkien_v1)（SH） | 卡明列 B25 為母模型，未核實個人或單位 | [更新 2025-08-03](https://huggingface.co/models?other=base_model%3Afinetune%3AMediaTek-Research%2FBreeze-ASR-25) | 兩分片全量、設定、雜湊，正對照 |
| [MediaTek-Research/Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26)（B26） | 聯發科與陽明交大，V2 台語語音轉華語漢字 | [2025-11-28 模型提交](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/commits/main) | 兩分片全量、設定、雜湊 |
| [Speech-AI-Research-Center/Breeze-ASR-26](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26) | 陽明交大中心版 NY，兩片與 B26 各自逐位元相同 | [中心記載 2026-04-14 發布](https://sites.google.com/nycu.edu.tw/sarc/news) | 全量、設定、雜湊、訓練參數檔 |
| [formospeech/whisper-large-v2-taiwanese-hakka-v1](https://huggingface.co/formospeech/whisper-large-v2-taiwanese-hakka-v1) | 臺師大相關組織，V2 台灣客語 | 未核實 | 卡可讀，需同意條款及分享聯絡資訊，跳過權重 |
| [ouob/whisper-large-v2-taiwanese-hakka-v1-ct2](https://huggingface.co/ouob/whisper-large-v2-taiwanese-hakka-v1-ct2) | 名稱疑似客語轉檔，未確認與上列檔案關係 | 未核實 | OU，全量、詞表、設定、雜湊 |
| [WANGTINGTING/whisper-large-v2-zh-TW](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW) 及 [vol2](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW-vol2) | 兩卡均列 V2、CV16.1，未核實個人或單位 | [更新 2024-06-25、06-26](https://huggingface.co/models?p=25&search=whisper-large-v2&sort=trending) | 卡與索引，vol2 另查 tree |
| [XA9/faster-whisper-large-v2-zh-TW](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW) 及 [int8](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW-int8/blob/main/README.md) | XA 一般版文字指 vol2，但連結指無後綴版本。int8 卡也提 vol2 | [更新 2024-07-16、07-15](https://huggingface.co/XA9) | 一般版全量、設定、詞表、雜湊。int8 僅核卡及雜湊 |
| [JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1](https://huggingface.co/JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1) | V2、CV19 台灣華語，頁面有 PEFT 提示 | [更新 2024-10-31](https://huggingface.co/models?p=33&search=whisper-large-v2&sort=trending) | 卡與索引，未由 full 字樣認定是全量檔 |
| [EricChang/openai-whisper-large-v2-Lora](https://huggingface.co/EricChang/openai-whisper-large-v2-Lora)、[cathyi](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending)、[Gordon119](https://huggingface.co/models?p=23&search=whisper-large-v2&sort=trending) | EricChang 自述台語 LoRA。另有 TD、TAT、tw-tw、tw-zh 等系列，未建立與特定實驗室的可靠連結 | [2023 至 2024 年索引](results/candidates.tsv) | 依名稱初篩，部分卡與提交，未載入 adapter |
| [BELLE-2/Belle-whisper-large-v2-zh](https://huggingface.co/BELLE-2/Belle-whisper-large-v2-zh)、[simonl0909/whisper-large-v2-cantonese](https://huggingface.co/simonl0909/whisper-large-v2-cantonese) | 中文全量微調與 CV11 粵語參考 | [前者 README 於 2023-12 已有紀錄](https://huggingface.co/BELLE-2/Belle-whisper-large-v2-zh/commits/b6e71166a361b2c26b67bda2ff2e432cc2607ce9/README.md)，後者更新 2023-09-30 | 卡、部分歷史及索引，無全量比較 |

### 陽明交大與廖元甫的可查範圍

**確證，公開帳號與機構的關聯。** [廖元甫的 HF 動態](https://huggingface.co/yfliao/activity/all)列有中心版的發布紀錄，[中心模型卡](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26)寫明與聯發科合作。[Breeze Taigi 論文](https://arxiv.org/abs/2603.19259)有陽明交大與聯發科共同署名，[中英姓名對照](https://aclanthology.org/2025.rocling-main.48.pdf#page=1)可核認廖元甫。中心[公告](https://sites.google.com/nycu.edu.tw/sarc/news)記載 2026-04-14 發布，[建庫提交](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/commit/0df08d2d538cb0c1f8b863436edb5f9801a4a3dc)與[上傳資料](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/blob/main/training_args.bin)另見 ChipsRin。[中心說明更新](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/commit/15fe0db5389df2e51d6d08f8bee65f5768b68e32)與[聯發科 README 變更](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/discussions/1)可對照 yfliao 的活動。發布、修改說明和執行訓練是三種不同角色。

**提示，有其他研究，未取得可比權重。** [2023 客語競賽](https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2023)列 BSL-3 使用 large-v2，[yfliao 的訓練程式](https://github.com/yfliao/whisper-hakka)沒有提供本次可核實的該版權重。另查[中心 HF](https://huggingface.co/Speech-AI-Research-Center)、[中心 GitHub](https://github.com/Speech-AI-Research-Center)及模型卡中的展示服務說明，未找到第二組可公開逐值比對的中心 large-v2 權重。不能把推論服務或活動頁視為已比對檢查點，也沒有以研究中心的作品概括廖元甫或其學生的所有研究。

### 帳號歸屬與容易混淆的線索

- [FormoSpeech 自介](https://huggingface.co/formospeech)寫明由臺師大李鴻欣創辦，陳力瑋支援。[組織動態](https://huggingface.co/organizations/formospeech/activity/all)及 [txya900619 個人頁](https://huggingface.co/txya900619)可對照更新活動。創辦、更新文件與親自訓練是不同事實。未找到由廖元甫主持 FormoSpeech 的證據。
- [yfliao 個人頁](https://huggingface.co/yfliao)列 Yuan-Fu Liao、陽明交大及 Speech AI Research Center，也可看到 B26 相關活動。[Breeze Taigi 論文](https://arxiv.org/pdf/2603.19259)列廖元甫及 Yi-Chang Chen 等作者。[YC-Chen 帳號](https://huggingface.co/YC-Chen)及[聯發科提交紀錄](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/commits/main)可對上上傳與 README 更新。**確證**這筆 B26 模型提交晚於兩份 ADI 的 2025-10-01 提交。故該次上傳不能是先前從 HF 下載的來源。無法排除更早的內部版本。
- [B25 論文](https://arxiv.org/pdf/2506.11130)作者署名涵蓋聯發科、臺大與 NVIDIA。[聯發科模型總表](https://github.com/mtkresearch/MR-Models)將開源列在 2025-06-16，與模型檔提交日相異。B25 在時間上可列候選，權重並未支持直接承襲。
- Astra 分查在 [thomas0104 公開頁](https://huggingface.co/thomas0104)看到 Yueh-Che Hsieh 與長庚大學，主流程未能再次開啟該頁。[長庚作者論文](https://aclanthology.org/2023.rocling-1.25.pdf)可核對英文姓名、學校、台語戲劇及 Common Voice 研究。這是帳號關聯線索，沒有據此推定作者參與 ADI。另由 [JacobLinCool 的 HF 頁](https://huggingface.co/JacobLinCool)與[同名 GitHub 自介](https://github.com/JacobLinCool)連到林振可與臺師大背景，不能推定其個人上傳是校方專案。
- [Jobaula](https://huggingface.co/Jobaula/whisper-medium-nan-tw-common-voice)為 medium，[ouob 另一客語版](https://huggingface.co/ouob/whisper-hakka-t1/commit/1d81fb5ea9f5a0aa2fb11b5c33910be8126c8be3)為 base，[臺南大學客語版](https://huggingface.co/NUTN-KWS/Whisper-Taiwanese-Hakka-model-v0.2.6)為 v3-turbo。[臺大 COOL-Whisper](https://huggingface.co/andybi7676/cool-whisper-hf)卡載權重暫時下架，[論文](https://arxiv.org/pdf/2407.10603)涉及教師模型與蒸餾。[Distil-Whisper](https://huggingface.co/distil-whisper/distil-large-v2)也不是完整同形架構。[Formosan 語言標記版](https://huggingface.co/formospeech/whisper-large-v2-formosan-lang-tokens)目標是原住民族語。沒有把這些列為已測的同形微調版。
- [rhap-llm-audio 的 CT2 卡](https://huggingface.co/rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained)自述於 2026-08-22 轉自該帳號自己的同名權重，無法直接連到 ADI。[shooding](https://huggingface.co/shooding/taiwan-breeze-asr-26)則自述在 B26 上使用 ADI 語料。兩者均無法反推 ADI 抄用其權重。另查北科大、中研院、TWM、Taiwan Mobile、長問科技與學生帳號，未找到同時有明確歸屬、同形公開權重、又能連結 ADI 的額外候選。[檢索詞](results/web_queries.tsv)與[搜尋紀錄](results/web_hits.tsv)

## 五、誰訓練、經費及外界質疑

**確證限於公開說法。** [數產署 GitHub](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE)把此案列為「114年數位產業跨域軟體基盤系統建置案」的實證成果之一，明列台灣大哥大執行與維護。[2026-12-16 的授權變更 PR](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/pull/24)也明列兩個 v1.0 儲存庫。上述紀錄支持專案角色，無法證明特定工程師、分公司或合作單位執行哪一次訓練。

**提示，有較早的四語研發紀錄。** [台灣大哥大 2024 年 11 月新聞稿](https://corp.taiwanmobile.com/press-release/news/press_20241121_180113.html)已展示華、台、客、英混用開源模型。[當時 iThome 報導](https://www.ithome.com.tw/news/166112)引述 ASR 產業聯盟協同計畫主持人陳又碩提到蒐集 1.8 萬小時語音，整理標註後訓練。[台灣大活動影片說明](https://www.youtube.com/watch?v=vv2W4AY5iZI)列其長問科技與聯盟身分。這些紀錄早於 B25 公開，但沒有提供能對回本次兩個檔案的提交、雜湊或訓練日誌。不可把 1.8 萬小時直接當作 v1.0 的訓練量，也不能將[商用 myVoca 合作說明](https://corp.taiwanmobile.com/press-release/news/press_20260318_800235.html)直接套入本案。

**經費未獨立核實。** [決標公告轉錄 ADI-114211501](https://bid.twincn.com/item.aspx?sn=16066233708)列整案得標廠商為台灣智慧雲端服務股份有限公司、金額新臺幣 366,273,000 元。[招標意見回復第 28 項](https://www-api.moda.gov.tw/File/Get/adi/zh-tw/Qk3BRFNyGDpFulA#page=20)談到算力伺服器及系統建置維運分工。這些文件沒有證明或否定委託調查時所述的「台灣大哥大系統整合分公司、3,000 萬元分包」。未取得分包契約、經費明細、驗收規格，本文不判斷履約或經費使用。

**無證據將示範資料爭議連到拷貝權重。** [PTT 討論](https://www.ptt.cc/bbs/Gossiping/M.1796310502.A.235.html)及 [iThome 12 月 4 日報導](https://www.ithome.com.tw/news/181028)涉及 Common Voice 標示及 zh-CN 錄音。[數產署 2026-12-04 說明](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample/blob/main/%E8%AA%AA%E6%98%8E%282026-12-04%202200%29.md)與[次日報導](https://www.ithome.com.tw/news/181049)記載，國語、台語、英語示範資料源於 Common Voice 22.0，客語是語音合成資料，署方表示示範資料未用於專案模型訓練。這是署方陳述，未能獨立驗證實際訓練清單。可讀的 [GitHub Issues](https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE/issues) 是較早的開啟中議題快照，當時無結果，未完整查到已關閉或後續討論。搜尋論壇與社群未找到提供可核驗權重證據的直接指控，並不能斷言無人提出質疑。

## 六、範圍、限制及可重現性

**調查執行模型。** 主流程是 OpenAI Codex（執行環境標示 GPT‑6，未提供更細的主模型識別碼或推理設定）。前次三路分查、本次公開資料補查及數值複核的代理均使用 **GPT‑6.3 Astra，`gpt-6.3-astra`，推理等級 `max`**。可選的代理模型另有 `gpt-6.2-astra`、`gpt-6.2-sol`、`gpt-6.1-terra`、`gpt-6.1-sol`。本次使用網頁搜尋、HF 公開頁面與本機 CPU 實測，無法確認主流程另有獨立的 Deep Research 模式。所有權重數字由本次腳本計算。

**可查範圍。** Shell 查詢 huggingface.co 出現 DNS 解析失敗，未觀察到 10.0.0.1 回覆。本輪再次查詢時仍無法解析主機名稱，[複查紀錄](results/refresh.tsv)為 dns_failure_-3。共用快取只讀，不另存大檔。網頁服務可查部分 HF 卡片、索引、歷史與檔案頁，但無法讀取嘗試的 [search](https://huggingface.co/api/models?search=whisper-large-v2)、[author](https://huggingface.co/api/models?author=adi-gov-tw)、[filter](https://huggingface.co/api/models?filter=whisper)、[tree](https://huggingface.co/api/models/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/tree/main) 和 [commits](https://huggingface.co/api/models/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/commits/main) API。[網頁服務的 13 項 API 嘗試](results/api_web.tsv)均未取得內容。**本次沒有完成全站 API 普查。** [API 紀錄](results/api_query.tsv)中的 planned 不算成功查詢。[直接開頁狀態](results/listing_status.tsv)與搜尋補查分列，部分網址只能從其他修訂或搜尋索引核對。相對日期、索引排序及未標記基底的 repo 都可能造成遺漏。

**未檢查的範圍。** [受限表](results/gated.tsv)含人工核准的 FormoSpeech 客語版、兩個方言標記版名稱及另屬 v3 的客語版。未請求權限或下載受限權重。另有下架、只見說明、調適器與無法核實尺寸的[未決項目](results/unresolved.tsv)。無法列舉不可見私庫。本輪沒有用其他分析目錄、執行模型庫程式、寫入共用快取，亦未做辨識品質、資料成員推斷或個人責任判定。

**足以改變結論的資料。** 若要確認誰從哪個檔案開始訓練，需要當時基底的雜湊、訓練工作紀錄、中間檢查點與兩份交付檔的轉換記錄。若要確認經費與驗收，另需分包契約與交付清單。現有權重可確認兩份發布物等價，並可排除受測版本的直接改名、原樣轉出及所測的簡單線性合併。沒有資料可把「尚未發現其他公開母檔」推論成「已證明由台灣大哥大獨立從 OpenAI 原檔訓練」。

**重現資料。** [腳本與欄位說明](scripts/README.md)附[鎖定修訂版](scripts/pins.tsv)、[CPU 入口](scripts/run_cpu.sh)和[匿名目錄複查](scripts/refresh_catalog.py)。初版的 full、extended、taiwan 三批保留供交叉核對。[本次聯同比對](results/joint_pairs.tsv)與[重算程式](scripts/joint_stats.py)已驗證舊配對的相等數、距離和餘弦。檔案校驗見 [SHA256SUMS](SHA256SUMS)。

## 七、候選涵蓋與未比清單

[原始 120 筆](results/candidates_initial.tsv)保留初查文字，[增欄後 120 筆](results/candidates.tsv)與[補充 24 筆](results/supplement.tsv)保留帳號、機構連結、基底、日期、查核方式、檔名及證據網址。日期未能查證的列不推估。網頁補查分為[目錄與設定](results/web_followup.tsv)、[檔名搜尋](results/web_followup_hits.tsv)、[額外維度](results/web_followup_dims.tsv)、[未能開啟的路徑](results/followup_paths.tsv)、[主題搜尋](results/web_followup_search.tsv)與[第二輪搜尋](results/web_followup_more.tsv)。檢索結果的檔名提及可能來自索引檔名或模型卡範例，須以逐庫來源欄為準。另在[能讀取的兩頁索引](results/download_index.tsv)中，將顯示下載數至少 100、具 large-v2 線索的六個非原版庫全數列入，含日、韓、希伯來語等對照。同一庫在不同時間的索引數字可能不同。無法取得按下載量排序的全站 API 回傳，不能聲稱涵蓋排行榜前幾名。

| 互斥狀態 | 原 120 筆 | 新增 24 筆 | 合計 |
|---|---:|---:|---:|
| 同形全量已比，含目標與基準 | 13 | 0 | 13 |
| large-v2 類，已有檔名或可推定 CT2 路徑 | 38 | 9 | 47 |
| large-v2 類，缺檔名或存取狀態待核 | 7 | 3 | 10 |
| large-v2 類，受限 | 2 | 1 | 3 |
| 結構排除，含另一個受限 v3 | 11 | 2 | 13 |
| 調適器或名稱線索 | 26 | 6 | 32 |
| 結構未明 | 21 | 2 | 23 |
| 可見版本無權重或下架 | 2 | 1 | 3 |

[統計與計數規則](results/scope.json)以儲存庫為單位。13 個同形實測庫之外，**60 個 large-v2 類線索尚未比較**，其中 52 個有公開線索、5 個存取狀態不明、3 個受限。[清單](results/unchecked_large_v2.tsv)包含近似用途的華語、粵語、翻譯與他語參照，也列入兩個 ADI 後續版，後續版不能作為 2025 年提交前已從該處取得的證據。單有名稱和卡片的列，形狀只是篩選分類。明確見到分片卻沒下載的情形，例如 [AImpower](https://huggingface.co/AImpower/StutteredSpeechASR/commit/61e329655c494a85bfa69d4a33fc9888a6a34618) 與 [WANGTINGTING vol2](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW-vol2/tree/main)，也不計為部分權重比較。

**下載清單的可用程度。** [to_download.tsv](results/to_download.tsv) 列 52 個未快取且查到公開線索的庫。40 個有目錄、檔案頁或提交支持所列檔名，1 個依模型卡，ILRDF 的兩片只核到首片與編號規則。5 個依 [CT2 格式](https://opennmt.net/CTranslate2/conversion.html)和 [faster-whisper 的載入檔名](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/utils.py)推定 model.bin，仍須核對所在目錄。其餘 5 個缺確切檔名，保留空欄，分別是 thomas0104 台語連續劇版、WANGTINGTING 無後綴版、168express 與 hoshiishi 的 Breeze-ASR-25，以及 EdoAbati 義大利語版。未將格式推定或未見分片的項目當作已證實可下載。未能確認存取狀態的 5 個為 shaobai880824 的 zh-t4、phate334 的兩個 B26 量化版、XA9 粵語 1 int8 及 chickenrice0721 v0.1-lt-ct2。[逐筆狀態](results/unchecked_large_v2.tsv)

**如何判讀模型形狀與存取狀態。** 維度欄依序為寬度、編碼器層數、解碼器層數、Mel 頻帶數、詞表列數。實測來自權重檔頭，設定來自該庫的 config 或提交，推定來自所指基底、文件或名稱，不能視為已讀候選的 config。原型大小相同也不代表同一組權重。大型 v3、turbo、medium、base、蒸餾版或不同架構的檔案不能直接當作未改形的完整權重來源，仍可能涉及轉移部分層或蒸餾。分類字典沒有 base 或 distil，這些以 unknown 加具體排除理由呈現。受限的[方言標記版](https://huggingface.co/formospeech/whisper-large-v2-formosan-lang-tokens)自述增加 42 個詞元，51,907 列是由 51,865 加 42 推算，未曾量測。

[分類程式](scripts/scope.py)的 gated=false 指有公開檔案、提交或卡片且所見版本未顯示限制，未經即時 API 確認。unknown 不代表私庫。FormoSpeech 客語的 manual 依委託提供的存取狀態，公開卡能確認有申請限制。只有實際比過權重才算 full 或 partial，本次沒有僅比部分張量的庫。LoRA 一欄包括僅由名稱辨識的線索。完整合併後另有 CT2 檔的 [shooding](https://huggingface.co/shooding/taiwan-breeze-asr-26)保留在待比組。僅有 PEFT 警示的 [JacobLinCool](https://huggingface.co/JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1)列結構待查。[VocaLink](https://huggingface.co/VocaLink/vocalink-whisper-atypical-zh-tw-v1)明示未提供權重，[johnnycpu](https://huggingface.co/johnnycpu/taiwan-tongues-welfare-asr-lora)明列 ADI 為上游，沒有倒推母子關係。

<!-- coverage -->

### 原清單 120 筆

| 編號 | 儲存庫及模型卡 | 形狀分類 | 維度及證據 | 存取 | 快取 | 查核結果 |
|---:|---|---|---|---|---|---|
| 1 | [MediaTek-Research/Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/MediaTek-Research/Breeze-ASR-25/tree/cffe7ccb404d025296a00758d0a33468bec3a9d0) | 公開線索 | 有 | 全量 |
| 2 | [MediaTek-Research/Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/tree/7b992682e7f5ceedd0a41ebec240f01ba469d19e) | 公開線索 | 有 | 全量 |
| 3 | [Systran/faster-whisper-large-v2](https://huggingface.co/Systran/faster-whisper-large-v2) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/Systran/faster-whisper-large-v2/tree/f0fe81560cb8b68660e564f55dd99207059c092e) | 公開線索 | 有 | 全量 |
| 4 | [adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0/tree/44a55e62fef44a5508ad146ca6120e850a98ecaf) | 公開線索 | 有 | 全量 |
| 5 | [adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0/tree/377a5ad846a925b37caea7e4f3973181b76671d0) | 公開線索 | 有 | 全量 |
| 6 | [openai/whisper-large](https://huggingface.co/openai/whisper-large) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/openai/whisper-large/tree/4ef9b41f0d4fe232daafdb5f76bb1dd8b23e01d7) | 公開線索 | 有 | 全量，初版對照 |
| 7 | [openai/whisper-large-v2](https://huggingface.co/openai/whisper-large-v2) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/openai/whisper-large-v2/tree/ae4642769ce2ad8fc292556ccea8e901f1530655) | 公開線索 | 有 | 全量 |
| 8 | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | large-v3 | [1280/32/32/128/51866 實測](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | 公開線索 | 有 | 結構排除 |
| 9 | [shaobai880824/breeze-asr-25-local-hokkien_v1](https://huggingface.co/shaobai880824/breeze-asr-25-local-hokkien_v1) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/shaobai880824/breeze-asr-25-local-hokkien_v1/tree/6e94cde52d0bb86cd41f33ddfa639ce01d726d22) | 公開線索 | 有 | 全量 |
| 10 | [thomas0104/whisper-large-v2-nan-tw-only-char](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/thomas0104/whisper-large-v2-nan-tw-only-char/tree/ff827938e8072c2f02c90cec2ef79602ad2581d7) | 公開線索 | 有 | 全量 |
| 11 | [thomas0104/whisper_large_v2_nan_tw](https://huggingface.co/thomas0104/whisper_large_v2_nan_tw) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/thomas0104/whisper_large_v2_nan_tw/tree/f1d11439c1968b3b6abbc9a33a6f6f6d57e8aab9) | 公開線索 | 有 | 全量 |
| 12 | [thomas0104/large_v2_nan_tw_so_short_30s](https://huggingface.co/thomas0104/large_v2_nan_tw_so_short_30s) | large-v2 | [待核](https://huggingface.co/thomas0104/large_v2_nan_tw_so_short_30s) | 公開線索 | 無 | 檔名或存取待查 |
| 13 | [formospeech/whisper-large-v2-taiwanese-hakka-v1](https://huggingface.co/formospeech/whisper-large-v2-taiwanese-hakka-v1) | large-v2 | [待核](https://huggingface.co/formospeech/whisper-large-v2-taiwanese-hakka-v1) | 人工核准 | 無 | 存取受限 |
| 14 | [ouob/whisper-large-v2-taiwanese-hakka-v1-ct2](https://huggingface.co/ouob/whisper-large-v2-taiwanese-hakka-v1-ct2) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/ouob/whisper-large-v2-taiwanese-hakka-v1-ct2/tree/3e3bfa832c9481855b923cf281023986ca24f645) | 公開線索 | 有 | 全量 |
| 15 | [Speech-AI-Research-Center/Breeze-ASR-26](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/Speech-AI-Research-Center/Breeze-ASR-26/tree/15fe0db5389df2e51d6d08f8bee65f5768b68e32) | 公開線索 | 有 | 全量 |
| 16 | [WANGTINGTING/whisper-large-v2-zh-TW](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW) | large-v2 | [待核](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW) | 公開線索 | 無 | 檔名或存取待查 |
| 17 | [WANGTINGTING/whisper-large-v2-zh-TW-vol2](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW-vol2) | large-v2 | [待核](https://huggingface.co/WANGTINGTING/whisper-large-v2-zh-TW-vol2) | 公開線索 | 無 | 待下載 |
| 18 | [XA9/faster-whisper-large-v2-zh-TW-int8](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW-int8) | large-v2 | [待核](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW-int8) | 公開線索 | 無 | 待下載 |
| 19 | [XA9/faster-whisper-large-v2-zh-TW](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW) | large-v2 | [1280/32/32/80/51865 實測](https://huggingface.co/XA9/faster-whisper-large-v2-zh-TW/tree/380a4f63c2ee926075bbaa01a4f4d8db79ca2a19) | 公開線索 | 有 | 全量 |
| 20 | [JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1](https://huggingface.co/JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1) | unknown | [待核](https://huggingface.co/JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1) | 公開線索 | 無 | 結構待查 |
| 21 | [EricChang/openai-whisper-large-v2-Lora](https://huggingface.co/EricChang/openai-whisper-large-v2-Lora) | LoRA | [待核](https://huggingface.co/EricChang/openai-whisper-large-v2-Lora) | 公開線索 | 無 | 調適器線索 |
| 22 | [EricChang/Taiwanese-Whisper](https://huggingface.co/EricChang/Taiwanese-Whisper) | unknown | [待核](https://huggingface.co/EricChang/Taiwanese-Whisper) | 公開線索 | 無 | 結構待查 |
| 23 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-epoch2-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=13&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 24 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-epoch3-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-epoch3-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=13&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 25 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-testLR-epoch1-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-testLR-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=13&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 26 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-testLR-epoch2-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-testLR-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-ContinualTraining-testLR-epoch2-total5epoch/tree/main) | 公開線索 | 無 | 未見權重 |
| 27 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch1-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=11&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 28 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch2-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=11&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 29 | [EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch3-total5epoch](https://huggingface.co/EricChang/TAT-TD-openai-whisper-large-v2-Lora-epoch3-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=11&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 30 | [EricChang/TD500-openai-whisper-large-v2-Lora-epoch1-total5epoch](https://huggingface.co/EricChang/TD500-openai-whisper-large-v2-Lora-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=11&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 31 | [EricChang/TD500-openai-whisper-large-v2-Lora-epoch2-total5epoch](https://huggingface.co/EricChang/TD500-openai-whisper-large-v2-Lora-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=11&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 32 | [Gordon119/TAT-openai-whisper-large-v2-reproduce-epoch4-total5epoch](https://huggingface.co/Gordon119/TAT-openai-whisper-large-v2-reproduce-epoch4-total5epoch) | unknown | [待核](https://huggingface.co/Gordon119/TAT-openai-whisper-large-v2-reproduce-epoch4-total5epoch) | 公開線索 | 無 | 結構待查 |
| 33 | [Gordon119/TAT-openai-whisper-large-v2-reproduce-epoch5-total5epoch](https://huggingface.co/Gordon119/TAT-openai-whisper-large-v2-reproduce-epoch5-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 34 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-tag_v1-epoch5-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-tag_v1-epoch5-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 35 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch1-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch1-total5epoch) | unknown | [待核](https://huggingface.co/models?p=15&search=OpenAI&sort=trending) | 待查 | 無 | 結構待查 |
| 36 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch2-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch2-total5epoch) | unknown | [待核](https://huggingface.co/models?p=15&search=OpenAI&sort=trending) | 待查 | 無 | 結構待查 |
| 37 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch3-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch3-total5epoch) | unknown | [待核](https://huggingface.co/models?p=15&search=OpenAI&sort=trending) | 待查 | 無 | 結構待查 |
| 38 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch4-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch4-total5epoch) | unknown | [待核](https://huggingface.co/models?p=15&search=OpenAI&sort=trending) | 待查 | 無 | 結構待查 |
| 39 | [Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch5-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-mix-with-zh-TAT-epoch5-total5epoch) | unknown | [待核](https://huggingface.co/models?p=23&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 40 | [Gordon119/TAT_TD-openai-whisper-large-v2-reproduce-mix-epoch1-total5epoch](https://huggingface.co/Gordon119/TAT_TD-openai-whisper-large-v2-reproduce-mix-epoch1-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 41 | [Gordon119/TD-openai-whisper-large-v2-reproduce-epoch1-total5epoch](https://huggingface.co/Gordon119/TD-openai-whisper-large-v2-reproduce-epoch1-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 42 | [Gordon119/TD-openai-whisper-large-v2-reproduce-epoch2-total5epoch](https://huggingface.co/Gordon119/TD-openai-whisper-large-v2-reproduce-epoch2-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 43 | [Gordon119/TD-openai-whisper-large-v2-reproduce-epoch3-total5epoch](https://huggingface.co/Gordon119/TD-openai-whisper-large-v2-reproduce-epoch3-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 44 | [Gordon119/TD-openai-whisper-large-v2-reproduce-epoch4-total5epoch](https://huggingface.co/Gordon119/TD-openai-whisper-large-v2-reproduce-epoch4-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 45 | [Gordon119/TD-openai-whisper-large-v2-reproduce-epoch5-total5epoch](https://huggingface.co/Gordon119/TD-openai-whisper-large-v2-reproduce-epoch5-total5epoch) | unknown | [待核](https://huggingface.co/models?p=22&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 46 | [cathyi/openai-whisper-large-v2-Lora](https://huggingface.co/cathyi/openai-whisper-large-v2-Lora) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 47 | [cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch1-total5epoch](https://huggingface.co/cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 48 | [cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch2-total5epoch](https://huggingface.co/cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 49 | [cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch3-total5epoch](https://huggingface.co/cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch3-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 50 | [cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch4-total5epoch](https://huggingface.co/cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch4-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 51 | [cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch5-total5epoch](https://huggingface.co/cathyi/tw-tw-openai-whisper-large-v2-Lora-epoch5-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 52 | [cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch1-total5epoch](https://huggingface.co/cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 53 | [cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch2-total5epoch](https://huggingface.co/cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 54 | [cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch3-total5epoch](https://huggingface.co/cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch3-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 55 | [cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch4-total5epoch](https://huggingface.co/cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch4-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 56 | [cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch5-total5epoch](https://huggingface.co/cathyi/tw-zh-openai-whisper-large-v2-Lora-epoch5-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=8&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 57 | [cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch1-total5epoch](https://huggingface.co/cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch1-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=9&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 58 | [cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch2-total5epoch](https://huggingface.co/cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch2-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=9&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 59 | [cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch3-total5epoch](https://huggingface.co/cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch3-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=9&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 60 | [cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch4-total5epoch](https://huggingface.co/cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch4-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=9&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 61 | [cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch5-total5epoch](https://huggingface.co/cathyi/tw-zh2.6-openai-whisper-large-v2-Lora-epoch5-total5epoch) | LoRA | [待核](https://huggingface.co/models?p=9&search=whisper-large-v2&sort=trending) | 待查 | 無 | 調適器線索 |
| 62 | [shaobai880824/breeze-asr-25-zh-t4](https://huggingface.co/shaobai880824/breeze-asr-25-zh-t4) | large-v2 | [待核](https://huggingface.co/models?other=base_model%3Afinetune%3AMediaTek-Research%2FBreeze-ASR-25) | 待查 | 無 | 檔名或存取待查 |
| 63 | [shaobai880824/breeze-asr-25-final-chinese](https://huggingface.co/shaobai880824/breeze-asr-25-final-chinese) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/shaobai880824/breeze-asr-25-final-chinese/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 64 | [shaobai880824/breeze-asr-25-final-corrected](https://huggingface.co/shaobai880824/breeze-asr-25-final-corrected) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/shaobai880824/breeze-asr-25-final-corrected/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 65 | [SoybeanMilk/faster-whisper-Breeze-ASR-25](https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-25) | large-v2 | [待核](https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-25) | 公開線索 | 無 | 待下載 |
| 66 | [phate334/Breeze-ASR-25-ct2](https://huggingface.co/phate334/Breeze-ASR-25-ct2) | large-v2 | [待核](https://huggingface.co/phate334/Breeze-ASR-25-ct2) | 公開線索 | 無 | 待下載 |
| 67 | [shdennlin/breeze-asr-25-ct2](https://huggingface.co/shdennlin/breeze-asr-25-ct2) | large-v2 | [待核](https://huggingface.co/shdennlin/breeze-asr-25-ct2) | 公開線索 | 無 | 待下載 |
| 68 | [phate334/Breeze-ASR-25-int8-CT2](https://huggingface.co/phate334/Breeze-ASR-25-int8-CT2) | large-v2 | [待核](https://huggingface.co/phate334/Breeze-ASR-25-int8-CT2) | 公開線索 | 無 | 待下載，路徑推定 |
| 69 | [thuniverse-ai/Breeze-ASR-25-ct2](https://huggingface.co/thuniverse-ai/Breeze-ASR-25-ct2) | large-v2 | [待核](https://huggingface.co/thuniverse-ai/Breeze-ASR-25-ct2) | 公開線索 | 無 | 待下載，路徑推定 |
| 70 | [WizardForest/faster-whisper-Breeze-ASR-25-int8](https://huggingface.co/WizardForest/faster-whisper-Breeze-ASR-25-int8) | large-v2 | [待核](https://huggingface.co/WizardForest/faster-whisper-Breeze-ASR-25-int8) | 公開線索 | 無 | 待下載 |
| 71 | [jfiekdjdk/Breeze-ASR-25-ct2-int8](https://huggingface.co/jfiekdjdk/Breeze-ASR-25-ct2-int8) | large-v2 | [待核](https://huggingface.co/jfiekdjdk/Breeze-ASR-25-ct2-int8) | 公開線索 | 無 | 待下載 |
| 72 | [Vonernue/WhisperLiveKit-Breeze-ASR-25](https://huggingface.co/Vonernue/WhisperLiveKit-Breeze-ASR-25) | large-v2 | [待核](https://huggingface.co/Vonernue/WhisperLiveKit-Breeze-ASR-25) | 公開線索 | 無 | 待下載 |
| 73 | [168express/Breeze-ASR-25](https://huggingface.co/168express/Breeze-ASR-25) | large-v2 | [待核](https://huggingface.co/168express/Breeze-ASR-25) | 公開線索 | 無 | 檔名或存取待查 |
| 74 | [c1ayvveng/Breeze-ASR-25-faster-whisper](https://huggingface.co/c1ayvveng/Breeze-ASR-25-faster-whisper) | large-v2 | [待核](https://huggingface.co/c1ayvveng/Breeze-ASR-25-faster-whisper) | 公開線索 | 無 | 待下載，路徑推定 |
| 75 | [SoybeanMilk/faster-whisper-Breeze-ASR-26](https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-26) | large-v2 | [待核](https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-26) | 公開線索 | 無 | 待下載 |
| 76 | [paulpengtw/faster-whisper-Breeze-ASR-26](https://huggingface.co/paulpengtw/faster-whisper-Breeze-ASR-26) | large-v2 | [待核](https://huggingface.co/paulpengtw/faster-whisper-Breeze-ASR-26) | 公開線索 | 無 | 待下載 |
| 77 | [weemed/Breeze-ASR-26-ct2](https://huggingface.co/weemed/Breeze-ASR-26-ct2) | large-v2 | [待核](https://huggingface.co/weemed/Breeze-ASR-26-ct2) | 公開線索 | 無 | 待下載，路徑推定 |
| 78 | [dseditor/Breeze-ASR-26-ct2](https://huggingface.co/dseditor/Breeze-ASR-26-ct2) | large-v2 | [待核](https://huggingface.co/dseditor/Breeze-ASR-26-ct2) | 公開線索 | 無 | 待下載 |
| 79 | [phate334/Breeze-ASR-26-int8_float16-CT2](https://huggingface.co/phate334/Breeze-ASR-26-int8_float16-CT2) | large-v2 | [待核](https://huggingface.co/phate334/Breeze-ASR-26-float16-CT2/commit/a6ad5f635ccd2070159cd8d4758623dd78a99969) | 待查 | 無 | 檔名或存取待查 |
| 80 | [WizardForest/faster-whisper-Breeze-ASR-26-int8](https://huggingface.co/WizardForest/faster-whisper-Breeze-ASR-26-int8) | large-v2 | [待核](https://huggingface.co/WizardForest/faster-whisper-Breeze-ASR-26-int8) | 公開線索 | 無 | 待下載 |
| 81 | [Ryanjelly/gua-hang-taigi-asr](https://huggingface.co/Ryanjelly/gua-hang-taigi-asr) | LoRA | [待核](https://huggingface.co/Ryanjelly/gua-hang-taigi-asr) | 公開線索 | 無 | 調適器線索 |
| 82 | [shooding/taiwan-breeze-asr-26](https://huggingface.co/shooding/taiwan-breeze-asr-26) | large-v2 | [待核](https://huggingface.co/shooding/taiwan-breeze-asr-26) | 公開線索 | 無 | 待下載 |
| 83 | [rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained](https://huggingface.co/rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained) | unknown | [待核](https://huggingface.co/rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained) | 公開線索 | 無 | 結構待查 |
| 84 | [rhap-llm-audio/Taiwan-Tongues-ASR-CE-pretrained](https://huggingface.co/rhap-llm-audio/Taiwan-Tongues-ASR-CE-pretrained) | unknown | [待核](https://huggingface.co/rhap-llm-audio/Taiwan-Tongues-ASR-CE-pretrained) | 公開線索 | 無 | 結構待查 |
| 85 | [BELLE-2/Belle-whisper-large-v2-zh](https://huggingface.co/BELLE-2/Belle-whisper-large-v2-zh) | large-v2 | [待核](https://huggingface.co/BELLE-2/Belle-whisper-large-v2-zh) | 公開線索 | 無 | 待下載 |
| 86 | [simonl0909/whisper-large-v2-cantonese](https://huggingface.co/simonl0909/whisper-large-v2-cantonese) | large-v2 | [待核](https://huggingface.co/simonl0909/whisper-large-v2-cantonese) | 公開線索 | 無 | 待下載 |
| 87 | [EdwardTaiwan/whisper-large-v2-dharmazen](https://huggingface.co/EdwardTaiwan/whisper-large-v2-dharmazen) | unknown | [待核](https://huggingface.co/models?p=5&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 88 | [XA9/faster-whisper-large-v2-cantonese-1](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-1) | large-v2 | [待核](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-1) | 公開線索 | 無 | 待下載 |
| 89 | [XA9/faster-whisper-large-v2-cantonese-1-int8](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-1-int8) | large-v2 | [待核](https://huggingface.co/XA9) | 待查 | 無 | 檔名或存取待查 |
| 90 | [XA9/faster-whisper-large-v2-cantonese-2](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-2) | large-v2 | [待核](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-2) | 公開線索 | 無 | 待下載，路徑推定 |
| 91 | [XA9/faster-whisper-large-v2-cantonese-2-int8](https://huggingface.co/XA9/faster-whisper-large-v2-cantonese-2-int8) | large-v2 | [待核](https://huggingface.co/XA9) | 公開線索 | 無 | 待下載 |
| 92 | [blackmount8/Belle-whisper-large-v2-zh-ct2-float16](https://huggingface.co/blackmount8/Belle-whisper-large-v2-zh-ct2-float16) | large-v2 | [待核](https://huggingface.co/blackmount8/Belle-whisper-large-v2-zh-ct2-float16) | 公開線索 | 無 | 待下載 |
| 93 | [chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt) | large-v2 | [待核](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt) | 公開線索 | 無 | 待下載 |
| 94 | [chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt-ct2](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt-ct2) | large-v2 | [待核](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.1-lt-ct2) | 待查 | 無 | 檔名或存取待查 |
| 95 | [chickenrice0721/whisper-large-v2-translate-zh-v0.2-st](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.2-st) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.2-st/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 96 | [chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2) | large-v2 | [待核](https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2) | 公開線索 | 無 | 待下載 |
| 97 | [ippersky/whisper-large-v2-accented-zh](https://huggingface.co/ippersky/whisper-large-v2-accented-zh) | unknown | [待核](https://huggingface.co/models?p=33&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 98 | [wanghp/Belle-whisper-large-v2-zh](https://huggingface.co/wanghp/Belle-whisper-large-v2-zh) | unknown | [待核](https://huggingface.co/models?p=23&search=whisper-large-v2&sort=trending) | 待查 | 無 | 結構待查 |
| 99 | [ILRDF/whisper-large-v2-formosan-all](https://huggingface.co/ILRDF/whisper-large-v2-formosan-all) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/ILRDF/whisper-large-v2-formosan-all/commit/8384dadba7c07ee775f942c714b67b2b965de193) | 公開線索 | 無 | 待下載，僅核首片 |
| 100 | [faur-ai/whisper-large-v2-bg](https://huggingface.co/faur-ai/whisper-large-v2-bg) | large-v2 | [待核](https://huggingface.co/faur-ai/whisper-large-v2-bg/blob/main/pytorch_model.bin) | 公開線索 | 無 | 待下載 |
| 101 | [collabora/whisper-large-v2-hindi](https://huggingface.co/collabora/whisper-large-v2-hindi) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/collabora/whisper-large-v2-hindi/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 102 | [collabora/faster-whisper-large-v2-hindi](https://huggingface.co/collabora/faster-whisper-large-v2-hindi) | large-v2 | [待核](https://huggingface.co/collabora/faster-whisper-large-v2-hindi) | 公開線索 | 無 | 待下載 |
| 103 | [zh-plus/faster-whisper-large-v2-japanese-5k-steps](https://huggingface.co/zh-plus/faster-whisper-large-v2-japanese-5k-steps) | large-v2 | [待核](https://huggingface.co/zh-plus/faster-whisper-large-v2-japanese-5k-steps/blob/main/model.bin) | 公開線索 | 無 | 待下載 |
| 104 | [Systran/faster-distil-whisper-large-v2](https://huggingface.co/Systran/faster-distil-whisper-large-v2) | unknown | [1280/32/2/80/51865 推定](https://huggingface.co/distil-whisper/distil-large-v2/blob/main/config.json) | 公開線索 | 無 | 結構排除，蒸餾 |
| 105 | [Sagicc/whisper-large-v2-sr-combined](https://huggingface.co/Sagicc/whisper-large-v2-sr-combined) | large-v2 | [待核](https://huggingface.co/Sagicc/whisper-large-v2-sr-combined/blob/main/pytorch_model.bin) | 公開線索 | 無 | 待下載 |
| 106 | [jlondonobo/whisper-large-v2-pt-v3](https://huggingface.co/jlondonobo/whisper-large-v2-pt-v3) | large-v2 | [待核](https://huggingface.co/jlondonobo/whisper-large-v2-pt-v3/blob/4f5d0d8be1718f6304e70ee95f4ecd6ef70846a0/pytorch_model.bin) | 公開線索 | 無 | 待下載 |
| 107 | [bardsai/whisper-large-v2-pl](https://huggingface.co/bardsai/whisper-large-v2-pl) | large-v2 | [待核](https://huggingface.co/bardsai/whisper-large-v2-pl/blob/933abbf580879c51a7bf9dbd15a7d03699ba08d3/pytorch_model.bin) | 公開線索 | 無 | 待下載 |
| 108 | [Jobaula/whisper-medium-nan-tw-common-voice](https://huggingface.co/Jobaula/whisper-medium-nan-tw-common-voice) | medium | [1024/24/24/80/51865 推定](https://huggingface.co/openai/whisper-medium/blob/main/config.json) | 公開線索 | 無 | 結構排除 |
| 109 | [ouob/whisper-hakka-t1](https://huggingface.co/ouob/whisper-hakka-t1) | unknown | [512/6/6/80/51865 設定](https://huggingface.co/ouob/whisper-hakka-t1/blob/a203a0643130bda36337f86f7f3260506de5373d/config.json) | 公開線索 | 無 | 結構排除，base |
| 110 | [formospeech/whisper-large-v3-taiwanese-hakka](https://huggingface.co/formospeech/whisper-large-v3-taiwanese-hakka) | large-v3 | [1280/32/32/128/51866 推定](https://huggingface.co/openai/whisper-large-v3/blob/main/config.json) | 受限 | 無 | 結構排除 |
| 111 | [NUTN-KWS/Whisper-Taiwanese-Hakka-model-v0.2.6](https://huggingface.co/NUTN-KWS/Whisper-Taiwanese-Hakka-model-v0.2.6) | turbo | [1280/32/4/128/51866 設定](https://huggingface.co/NUTN-KWS/Whisper-Taiwanese-Hakka-model-v0.2.6/blob/main/config.json) | 公開線索 | 無 | 結構排除 |
| 112 | [NUTN-KWS/Whisper-Taiwanese-model-v0.5](https://huggingface.co/NUTN-KWS/Whisper-Taiwanese-model-v0.5) | turbo | [1280/32/4/128/51866 設定](https://huggingface.co/NUTN-KWS/Whisper-Taiwanese-model-v0.5/blob/936afb1b5636c6ef2c8dddd409f971bc21c7a2e8/config.json) | 公開線索 | 無 | 結構排除 |
| 113 | [distil-whisper/distil-large-v2](https://huggingface.co/distil-whisper/distil-large-v2) | unknown | [1280/32/2/80/51865 設定](https://huggingface.co/distil-whisper/distil-large-v2/blob/main/config.json) | 公開線索 | 無 | 結構排除，蒸餾 |
| 114 | [NbAiLab/nb-whisper-large](https://huggingface.co/NbAiLab/nb-whisper-large) | large-v3 | [1280/32/32/128/51866 設定](https://huggingface.co/NbAiLab/nb-whisper-large/blob/main/config.json) | 公開線索 | 無 | 結構排除 |
| 115 | [andybi7676/cool-whisper-hf](https://huggingface.co/andybi7676/cool-whisper-hf) | unknown | [待核](https://huggingface.co/andybi7676/cool-whisper-hf) | 公開線索 | 無 | 下架 |
| 116 | [tc3oliver/TingMix-Large](https://huggingface.co/tc3oliver/TingMix-Large) | unknown | [待核](https://huggingface.co/tc3oliver/TingMix-Large) | 公開線索 | 無 | 結構排除 |
| 117 | [xamjiang/GongShaHui](https://huggingface.co/xamjiang/GongShaHui) | turbo | [1280/32/4/128/51866 推定](https://huggingface.co/openai/whisper-large-v3-turbo/blob/main/config.json) | 公開線索 | 無 | 結構排除 |
| 118 | [formospeech/whisper-large-v2-formosan-lang-tokens](https://huggingface.co/formospeech/whisper-large-v2-formosan-lang-tokens) | large-v2 | [1280/32/32/80/51907 推定](https://huggingface.co/formospeech/whisper-large-v2-formosan-lang-tokens) | 受限 | 無 | 存取受限 |
| 119 | [adi-gov-tw/Taiwan-Tongues-ASR-CE-v2.0](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v2.0) | large-v2 | [待核](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v2.0) | 公開線索 | 無 | 待下載，後續版 |
| 120 | [adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v2.0](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v2.0) | large-v2 | [待核](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v2.0) | 公開線索 | 無 | 待下載，後續版 |

### 新增線索 24 筆

| 編號 | 儲存庫及模型卡 | 形狀分類 | 維度及證據 | 存取 | 快取 | 查核結果 |
|---:|---|---|---|---|---|---|
| 121 | [jonatasgrosman/whisper-large-zh-cv11](https://huggingface.co/jonatasgrosman/whisper-large-zh-cv11) | large-v2 | [待核](https://huggingface.co/jonatasgrosman/whisper-large-zh-cv11) | 公開線索 | 無 | 待下載 |
| 122 | [AImpower/StutteredSpeechASR](https://huggingface.co/AImpower/StutteredSpeechASR) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/AImpower/StutteredSpeechASR/commit/61e329655c494a85bfa69d4a33fc9888a6a34618) | 公開線索 | 無 | 待下載 |
| 123 | [Scrya/whisper-large-v2-cantonese](https://huggingface.co/Scrya/whisper-large-v2-cantonese) | large-v2 | [待核](https://huggingface.co/Scrya/whisper-large-v2-cantonese) | 公開線索 | 無 | 待下載 |
| 124 | [ILRDF/whisper-large-v2-formosan-all-ct2](https://huggingface.co/ILRDF/whisper-large-v2-formosan-all-ct2) | large-v2 | [待核](https://huggingface.co/ILRDF/whisper-large-v2-formosan-all-ct2/commit/9a3a67398e152b1b80e05e7e89dc956eb267c845) | 公開線索 | 無 | 待下載 |
| 125 | [ivrit-ai/whisper-v2-d4](https://huggingface.co/ivrit-ai/whisper-v2-d4) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/ivrit-ai/whisper-v2-d4/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 126 | [ivrit-ai/faster-whisper-v2-d4](https://huggingface.co/ivrit-ai/faster-whisper-v2-d4) | large-v2 | [待核](https://huggingface.co/ivrit-ai/faster-whisper-v2-d4) | 公開線索 | 無 | 待下載 |
| 127 | [hoshiishi/Breeze-ASR-25](https://huggingface.co/hoshiishi/Breeze-ASR-25) | large-v2 | [待核](https://huggingface.co/hoshiishi/Breeze-ASR-25) | 公開線索 | 無 | 檔名或存取待查 |
| 128 | [phate334/Breeze-ASR-26-float16-CT2](https://huggingface.co/phate334/Breeze-ASR-26-float16-CT2) | large-v2 | [待核](https://huggingface.co/phate334/Breeze-ASR-26-float16-CT2/commit/a6ad5f635ccd2070159cd8d4758623dd78a99969) | 公開線索 | 無 | 待下載 |
| 129 | [phate334/Breeze-ASR-26-int8-CT2](https://huggingface.co/phate334/Breeze-ASR-26-int8-CT2) | large-v2 | [待核](https://huggingface.co/phate334/Breeze-ASR-26-float16-CT2/commit/a6ad5f635ccd2070159cd8d4758623dd78a99969) | 待查 | 無 | 檔名或存取待查 |
| 130 | [ILRDF/whisper-large-v2-formosan-lang-tokens](https://huggingface.co/ILRDF/whisper-large-v2-formosan-lang-tokens) | large-v2 | [1280/32/32/80/51907 推定](https://huggingface.co/ILRDF/whisper-large-v2-formosan-lang-tokens) | 受限 | 無 | 存取受限 |
| 131 | [EdoAbati/whisper-large-v2-it](https://huggingface.co/EdoAbati/whisper-large-v2-it) | large-v2 | [待核](https://huggingface.co/EdoAbati/whisper-large-v2-it) | 公開線索 | 無 | 檔名或存取待查 |
| 132 | [BELLE-2/Belle-distilwhisper-large-v2-zh](https://huggingface.co/BELLE-2/Belle-distilwhisper-large-v2-zh) | unknown | [1280/32/2/80/51865 推定](https://huggingface.co/distil-whisper/distil-large-v2/blob/main/config.json) | 公開線索 | 無 | 結構排除，蒸餾 |
| 133 | [yfliao/whisper-large-v3-turbo](https://huggingface.co/yfliao/whisper-large-v3-turbo) | turbo | [1280/32/4/128/51866 推定](https://huggingface.co/openai/whisper-large-v3-turbo/blob/main/config.json) | 待查 | 無 | 結構排除 |
| 134 | [shaobai880824/breeze-asr-25-a100-optimized](https://huggingface.co/shaobai880824/breeze-asr-25-a100-optimized) | unknown | [待核](https://huggingface.co/Jaffe2718/ggml-whisper-unofficial/blob/main/README.md) | 待查 | 無 | 結構待查 |
| 135 | [elvismtw/whisper_large_v2_pure_canto_mix_mandalish](https://huggingface.co/elvismtw/whisper_large_v2_pure_canto_mix_mandalish) | unknown | [待核](https://huggingface.co/elvismtw/whisper_large_v2_pure_canto_mix_mandalish) | 待查 | 無 | 結構待查 |
| 136 | [jed351/whisper-large-v2-LORA-zh-HK](https://huggingface.co/jed351/whisper-large-v2-LORA-zh-HK) | LoRA | [待核](https://huggingface.co/jed351/whisper-large-v2-LORA-zh-HK) | 待查 | 無 | 調適器線索 |
| 137 | [johnnycpu/taiwan-tongues-welfare-asr-lora](https://huggingface.co/johnnycpu/taiwan-tongues-welfare-asr-lora) | LoRA | [待核](https://huggingface.co/johnnycpu/taiwan-tongues-welfare-asr-lora) | 公開線索 | 無 | 調適器線索，後續版 |
| 138 | [bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.1](https://huggingface.co/bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.1) | LoRA | [待核](https://huggingface.co/bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.1) | 公開線索 | 無 | 調適器線索 |
| 139 | [bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.2](https://huggingface.co/bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.2) | LoRA | [待核](https://huggingface.co/bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.2) | 公開線索 | 無 | 調適器線索 |
| 140 | [VocaLink/vocalink-whisper-atypical-zh-tw-v1](https://huggingface.co/VocaLink/vocalink-whisper-atypical-zh-tw-v1) | LoRA | [待核](https://huggingface.co/VocaLink/vocalink-whisper-atypical-zh-tw-v1) | 公開線索 | 無 | 未見權重 |
| 141 | [jshrdt/lowhipa-large-cv](https://huggingface.co/jshrdt/lowhipa-large-cv) | LoRA | [待核](https://huggingface.co/jshrdt/lowhipa-large-cv) | 公開線索 | 無 | 調適器線索 |
| 142 | [jshrdt/lowhipa-large-comb](https://huggingface.co/jshrdt/lowhipa-large-comb) | LoRA | [待核](https://huggingface.co/jshrdt/lowhipa-large-comb) | 公開線索 | 無 | 調適器線索 |
| 143 | [vumichien/whisper-large-v2-mix-jp](https://huggingface.co/vumichien/whisper-large-v2-mix-jp) | large-v2 | [1280/32/32/80/51865 設定](https://huggingface.co/vumichien/whisper-large-v2-mix-jp/blob/main/config.json) | 公開線索 | 無 | 待下載 |
| 144 | [byoussef/whisper-large-v2-Ko](https://huggingface.co/byoussef/whisper-large-v2-Ko) | large-v2 | [待核](https://huggingface.co/byoussef/whisper-large-v2-Ko/blob/main/model.safetensors) | 公開線索 | 無 | 待下載 |

<!-- /coverage -->
