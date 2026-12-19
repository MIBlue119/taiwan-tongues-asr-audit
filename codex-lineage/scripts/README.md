# 重現 CPU 比對

使用 Python 3.11.4、NumPy 2.4.6、PyTorch 2.9.1。只有 TW 的 PyTorch 序列化檔需要 torch。所有模型都當作資料讀取，不載入 Hub 程式、不啟動推論、不使用 GPU。請使用已備妥的唯讀 HF 快取，版本清單見 [pins.tsv](pins.tsv)。在本目錄執行下列命令。若要另存輸出，請先把 RESULTS 設到可寫目錄，並使用絕對路徑。

```bash
export HF_HOME=$AUDIT_WORK/hf
export READERS=12
bash run_cpu.sh
```

- `inventory.py` 產生檔案清單、模型卡長行交集、設定與序列化詞元對照，解析 CT2 format 6、WhisperSpec revision 3。只列快取已有的檔案。JSON 中沒有明列的時間戳不能推論執行期不存在。若某 repo 只有部分檔案，不能從本表判定遠端缺檔。
- `hashes.py` 按位元組順序重算 SHA-256。分片分別計算。輸出檔名前的代號對應 pins。圖表中的大檔 SHA-256 由此而來。
- `compare.py` 以檔頭取得 safetensors 位移。TW 透過 torch.load 的 weights_only=True、CPU 與 FakeTensorMode 讀出儲存位置，串流讀連續張量。CT2 非 pickle。自行按名稱拆開 QKV 和 KV、驗證 K 偏差為零。以 FP64 計算差分和 Gram 矩陣。單一張量的 rel_left、rel_right、rel_base 分母分別為左模型、右模型、V2 的該張量 L2 範數。eq 為原精度解碼後相等個數。eq_after_fp16 僅供有 FP16 對象的配對，將對側 FP32 轉 FP16，B25 的 BF16 保持原數值。空白代表不適用或分母為零。
- `full` 涵蓋兩個 ADI、V2、SY、B25、TH、V1。`extended` 將 SY、V1 換成 B26、SH。`taiwan` 再加入 TW。每個批次都逐一遍歷 1,259 個張量。中途曾測試一小部分張量，報告只用全量數據。若只重跑其中一批，請先產生 CT、SY 的索引。
- `verify.py` 依張量名稱排序，每項寫入名稱、NUL、Python tuple 形狀字串、NUL 和 little-endian FP16 C 序位元組，連續計算 SHA-256，並直接比較原數值。另對 HF 輸出投影做位元檢查。
- `summary.py` 加總平方範數及內積，`matrix` 僅含 Transformer 層內非正規化權重，`blocks` 含層內所有參數。用 numpy.linalg.lstsq 解差分的最小平方法。空白 cosine 表示至少一側差分為零。`layer_fit.py` 將 64 個區塊、詞嵌入及其他張量分組各擬合一次。
- `candidates.py` 結合人工核閱的模型卡與網頁索引。`audit_tables.py` 核對重疊配對、張量數、逐值相等數及本機雜湊，產生 pairs、ranges、coverage 和 weight_hashes。首次執行的日期與搜尋結果已凍結成 TSV，重新執行 CPU 程式不會重做網路搜尋。

## 網路資料的範圍

`hub_api.py` 是分開的匿名查詢程式。設定 HF_HOME 與 RESULTS 後執行 `python3 -B hub_api.py`。若重新連線，請改用新的 RESULTS 以保留本次失敗紀錄。程式會追蹤分頁，篩出候選，讀公開模型的 tree 和 commits，不下載模型、使用憑證或存取 gated 內容。本輪 shell 在 DNS 檢查就停止，api_query.tsv 內 planned 只是預定查詢。本次沒有取得 API JSON 清單。

網頁工具另行查詢公開 HTML。listings.tsv 為索引頁上可解析的識別碼和顯示更新日期，可包含資料集、空間、重複或無關項目。listing_status.tsv 只記直接開頁的結果，inaccessible 表示工具無法開啟該 URL。listings_search.tsv 則來自搜尋引擎索引文字，含對部分直接開頁失敗頁面的補查。web_queries、web_hits、extra_web、index_queries 是檢索軌跡，並非全網存檔。時間相對字樣不換算成絕對年份。commit_status、blob_status 僅限嘗試的 main 路徑，其他版本可另由搜尋命中。commits 是擷取的部分提交摘要，並非完整歷史。repo_search 的 first_sha256 可能來自同頁舊版本、非模型檔或訓練狀態，不列入正式雜湊統計。search_blobs 和 hub_blobs 摘自檔案頁，commit_weights 只取提交差異內能直接歸屬檔名及長度的指標。除本機已重算者外，均為頁面宣告值。網頁查詢使用獨立搜尋服務，結果隨索引時點改變，無法保證日後再查得到相同版面。

## 增補查核

同一支 `run_cpu.sh` 會依序重建舊批次及新批次，舊三批用於重疊結果複核。預設輸出是旁邊的 results。不同輸出目錄只會重建可由本機快取與凍結網路表重現的資料，不會自動複製所有歷史網頁紀錄。舊版 candidates.py 現在寫 candidates_initial.tsv，scope.py 再產生原順序的 120 筆增欄表與 24 筆新線索。原始檔 SHA-256 為 `0a8d83e95b5f80870ae95e9f9d1591e24b667bdd3651ade7fad5c0c90e2fa933`。

- `extended_cpu.py` 首先比對快取實際 snapshots 與 pins.tsv，若日後快取增加會中止，避免把舊範圍當成新普查。cache.tsv 列出全部模型、實測形狀與索引數。整個快取維持唯讀。13 份同形模型直接讀取權重，各自驗證額外零偏差與重複投影後，對 78 組配對輸出 joint_tensors.tsv。CT2 解析限 WhisperSpec v3、檔案格式 6 及 FP16。其他量化格式不可套用此解析器。詞嵌入以 2,048 列分段讀取，本次各有 51,865 列。若將來詞元位置改變，需先驗證詞元到列號的對應，不能僅用最短列數認定語意相同。未從 PyTorch 檔執行模型程式，只有 TW 用 `torch.load(..., map_location="cpu", weights_only=True)` 搭配 FakeTensorMode 取得儲存位移。請勿以一般反序列化載入訓練參數。
- `auxiliary.py` 對中心版 training_args.bin 只開啟 ZIP 中的 data.pkl，用 pickletools.genops 線性掃描列入白名單的簡單數值與布林值，輸出指令位移。未建立任何 pickle 物件，略過字串、路徑、複合物件。aux_files.tsv 限快取可見檔案，空值不可當作遠端缺檔。
- `joint_stats.py` 從張量的差分內積彙整 joint_pairs、joint_groups、joint_layers。距離是比例，乘 100 才是百分比。rel_left 與 rel_right 依配對順序使用左或右範數，rel_base 使用 V2 範數。adi_summary 統一使用 ADI 分母，另列 V2 分母以便和早期報告互查。左或右為 HF 時，eq_after_fp16 與 rel_adi_after_fp16 將對側所有 dtype 實際轉至 FP16。same_bits_native 需 dtype 相同再核對位元，same_bits_f32 以無損 FP32 正規化，eq 只判斷數值。補零及重複張量見 extra_checks。near_tensors 含同案 CT，分析外部例外時須排除 CT。
- joint_groups 的 encoder、decoder 含各自嵌入，encoder_blocks、decoder_blocks 只含 Transformer 層，embeddings 合併詞嵌入及兩個位置嵌入，tokens 只含詞嵌入。other 是 64 層和 tokens 之外的所有張量。joint_fit 每個區域另建候選差分的 Gram 矩陣，用最小平方法求不受限係數。columns 逐一列出解向量順序。V2 與 SY 為零差分，NY 與 B26 完全相同，擬合中以 B26 代表兩庫。groups66 是不重疊的 64 層、tokens、other。逐層解釋比例以目標差分平方範數加權彙整。
- `nearest.py` 另取 CT、SY、XA，按 FP64 直接相減。advantage_sq 計算 `(CT−SY)²−(CT−XA)²` 的總和，正值表示 XA 較近。gap_pp 以百分點表示。檔案中的單層加總及摘要列不可再重複相加。
- `scope.py` 依初查原順序套用逐筆查證結果。shape_evidence 和 dim_source 區分檔頭、該庫設定、基底範本或索引線索。下載表多檔名以直線分隔，兩片需一起取得，另取索引。相同庫同時提供 PyTorch 與 safetensors 時是不同格式選項。CT2 不同子目錄為不同精度選項。file_evidence 標明是否只有轉檔慣例、分片編號、卡片或缺檔，不能當作全都已驗證。狀態 queue 計有檔名的 47 列，to_download 另保留 5 個公開線索但缺確切檔名的庫。若可連線，在新 RESULTS 下執行 `python3 -B refresh_catalog.py`，逐庫匿名查 metadata 和遞迴目錄，跳過已知受限庫及 API 告知受限的庫，不下載權重。refresh.tsv 記錄本次解析失敗。補查各網頁快照與模型卡來源見 web_followup*.tsv、followup_paths.tsv、download_index.tsv 及各庫連結，這些網頁檢索快照不是 API 成功回應。
- `check_release.py` 核對資料列數、形狀、身份、門檻、擬合與清單狀態，寫出 reuse_checks.tsv。`publish_tables.py` 可由輸出表更新報告內兩處自動表格，另存時可指定 REPORT。靜態文字及網頁判讀不會隨之改動。

從本目錄重驗既有表格不需載入權重。請先設定 HF_HOME，並沿用上述 Python 環境。

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python3 -B check_release.py
(cd .. && sha256sum --quiet --check SHA256SUMS)
```
