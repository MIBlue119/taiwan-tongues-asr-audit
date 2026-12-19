# 重現步驟

全部腳本與結果檔在 [{{repo}}]({{repo}})。每個目錄各自獨立，路徑都由環境變數或參數指定。下載回來的模型庫一律當成不可信資料處理：腳本只解析權重，不執行模型庫裡的程式。

| 目錄 | 內容 | 報告 |
|---|---|---|
| `eval/` | 實測：下載、推論、計分 | `eval/EVAL.md`、`eval/results/summary.json` |
| `research/` | 程式來源比對、機關回復摘要與回復函 | `research/PROVENANCE.md`、`research/ADI_REPLY.md` |
| `forensics/` | 權重血緣比對 | `forensics/LINEAGE.md` |
| `codex-lineage/` | 第二次獨立的權重比對 | `codex-lineage/CODEX_LINEAGE.md` |
| `codex-training-extent/` | 能否從權重推出訓練資料量 | `codex-training-extent/CODEX_TRAINING_EXTENT.md` |
| `training-data-inference/` | 示範語料是否用於訓練的成員推論 | `training-data-inference/TRAINING_DATA.md` |
| `codex-script-vs-model/` | 公開訓練腳本與釋出模型是否相符 | `codex-script-vs-model/CODEX_SCRIPT_VS_MODEL.md` |
| `site/` | 這個網站的建置腳本與內容 | `site/build.py` |

## 實測

需要一張 GPU。全部步驟可以中斷後續跑。

```bash
cd eval
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export EVAL_CACHE_DIR=/path/to/cache        # 資料、模型與 Hugging Face 快取都放這裡
PYTHON=.venv/bin/python ./run_all.sh        # 下載 -> 轉檔 -> 推論 -> 計分
```

資料集與模型都釘在固定的 Hugging Face commit，清單在 `eval/common.py`。`run_all.sh` 最後執行 `score.py`，寫出 `results/summary.json` 與 `results/summary.md`。只想重算分數、不重跑推論時，直接執行 `score.py` 即可，它讀的是已經存在 `results/hyp/` 的逐句輸出。

## 程式來源比對

```bash
bash research/scripts/run_all.sh <數產署程式庫的本機路徑> <工作目錄>
```

輸出在 `research/scripts/similarity_results.txt`。比對是決定性的，重跑結果相同。

## 權重血緣

```bash
cd forensics
export HF_HOME=/path/to/hf-cache
python 00_repo_metadata.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0
python 04_delta_vs_base.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 --out results/delta__adi-pretrained__vs__openai-large-v2.csv
python 03_compare_weights.py adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0 MediaTek-Research/Breeze-ASR-26 --out results/pair__adi-pretrained__breeze-asr-26.csv
python 02_remote_fingerprint.py --candidates candidates_screen.txt --out results/screen_fingerprint.json
python 06_summarise_screen.py results/screen_fingerprint.json --out results/screen_fingerprint
```

每一組比較的逐張量結果在 `forensics/results/pair__*.csv`，彙整在 `summary_pairs.csv`。第二次獨立比對的入口是 `codex-lineage/scripts/run_cpu.sh`，訓練資料量分析的入口是 `codex-training-extent/scripts/run.sh`。兩者都只用 CPU。

## 重建這個網站

需要 ffmpeg 與 poppler（`pdftoppm`）。音檔來源是實測步驟解開的示範資料集。

```bash
cd site
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export EVAL_CACHE_DIR=/path/to/cache        # 與實測相同。或直接用 EVAL_DATA_DIR 指到解開的資料集
.venv/bin/python build.py                   # 產生 dist/：頁面、音檔、頻譜圖、回復函影像
.venv/bin/python build.py --results ../eval/results   # 預設就是這個目錄；指到別的目錄可用另一份計分結果建置
.venv/bin/python build.py --no-media        # 只重建頁面
python verify.py dist --results ../eval/results   # 需要 playwright。檢查表格與 summary.json 一致、音檔與圖片可載入
```

- 實測表格與圖：建置時從 `eval/results/summary.json` 讀出。`eval/EVAL.md` 存在時視為定稿，頁面上的期中提示會自動移除。某個模型與語言的逐句輸出筆數不足時，對應的格子留空並列出，不會用跑到一半的結果計分。
- 第 2.1 至 2.6 節與第 7.2、7.3 節的判讀數字：由 `site/findings.py` 在建置時從 `eval/results/`（`summary.json`、`leakage.json`、`verification.json`、`expected_claim.txt`、語言切換查證檔）、示範資料集的 manifest 與 `training-data-inference/results/` 讀出。重跑計分後重新建置，這些數字會跟著更新。
- 第 5 節串流模組的檔案數：從 `research/scripts/similarity_results.txt` 計數。
- 逐句瀏覽：建置時從 `eval/results/hyp/common/test/*.jsonl` 重新計算每一句的錯誤，寫成 `dist/data/<語言>.json`（給瀏覽頁用）、`.csv` 與 `.jsonl`（下載用），索引在 `dist/data/index.json`。每一句的音檔在 `dist/audio/`。
- 聽聽看的片段：`site/gallery.py` 以固定種子分層抽樣，逐句錯誤率用 `eval/textnorm.py` 計算。抽到的清單寫在 `dist/gallery.json`。
- 第 9 節的經費合計：從 `site/data/speech_contracts.csv` 加總。這個檔案是[台灣語音語料調查](https://taiwan-speech-data.weiren.chatgpt.site/)匯出的逐案表，下載於 2026-12-19。
- 報告本文在 `site/content/*.md`。上面列出的以外，其餘段落的數字抄自上表各份報告，出處寫在每一節開頭。
