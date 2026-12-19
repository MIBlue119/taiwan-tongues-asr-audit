# 程式來源

圖的分母是固定版本全部 Python 非空行，含註解。依檔案歸類後計算涵蓋行數。無法從這組資料推算逐行複製率。改版需重新審核混合檔與授權標示。

| data.json 欄位 | 來源與規則 |
|---|---|
| `commit` | `research/PROVENANCE.md` 首段的原專案版本 c4b2c27，完整 SHA 取自 adi-gov-tw/Taiwan-Tongues-ASR-CE 的 Git 快照。 |
| `files[].path, lines` | 對該版本執行 `git ls-tree -r --name-only` 和 `git show <SHA>:<路徑>`，逐行 strip 後計非空行。31 個 .py 扣除 5 個空白 __init__.py，共 26 檔、5,322 行。25 檔與 `research/scripts/similarity_results.txt` 的 tgt_lines 交叉核對。 |
| `files[].group` | 依 `research/PROVENANCE.md`「元件來源總表」。hf 為 train_asr.py。voice 含 12 個與 VoiceStreamAI 同名的比對檔和沿用語言代碼表的 utils.py，含重寫內容與僅沿用介面的 faster_whisper_asr.py。other 是其餘檔案，含 simple_vad.py 及整合程式。 |
| `files[].ratio` | similarity_results.txt 的 HEAD 對 seq2seq_v4.31.0 行級 ratio 或各 VoiceStreamAI 歷史最佳匹配的 ratio。0 至 1。api/config.py 僅有 11 個非空行，原表未給分，null 表示未量測。 |
| `tokenRatio, upstreamRetention` | 同檔第一段 v4.31.0 的 token_ratio 和 up_tokens_matched，分別為兩邊詞元序列相似度與上游詞元保留率。 |
| `notices.hf, voice, other` | PROVENANCE.md「授權標示」和元件表的查核摘要，不判斷是否侵權。 |

hf 770 行、voice 1,200 行、other 3,352 行。混合檔全數計入有來源痕跡的一組。若只想算相同行，必須另做逐行配對與歸屬判讀，不能將 ratio 乘以行數。檔案數和行數都不代表投入人力。

重建需要有該提交的原專案 Git 目錄。從查核專案根目錄執行 `python -B design/refresh.py provenance --upstream /path/to/Taiwan-Tongues-ASR-CE`，再跑 `python -B design/build.py`。不更新資料時直接開啟本資料夾的 HTML 即可。
