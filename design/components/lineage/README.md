# 權重來源

開啟 `index.html` 即可離線閱讀。更新數值時，在專案根目錄執行 `python -B design/refresh.py lineage` 和 `python -B design/build.py`。

## data.json 欄位

| 欄位 | 來源與定義 |
|---|---|
| `base, delta` | `forensics/results/summary_delta_vs_base.csv`，可微調版對 large-v2、block=ALL 的 base、pooled_rel_delta。位移為比例，僅見於補充說明。 |
| `layers` | `codex-lineage/results/joint_layers.tsv` 每對 32 層編碼器加 32 層解碼器，共 64 列。 |
| `models[].tag, repo, label` | `codex-lineage/results/adi_summary.tsv` 的 tag、repo。label 是易讀短名。七組為 B25、B26、TH、TW、OU、XA、SH。alias 是同權重 NY 的 repo。基底、格式對照與 large-v1 不列作微調候選。 |
| `models[].low, median, high` | joint_layers.tsv 中 HF 與該 tag 的 64 個 cos 最小值、中位數與最大值。可用 adi_summary.tsv 的 layer_min_cos、layer_median_cos、layer_max_cos 複核。每層等權。 |
| `models[].decoder` | `forensics/results/summary_pairs.csv`，adi-pretrained 與同名 b、block=decoder 的 cos_delta_pooled。SH 在這一批沒有對應列，故為 null。只供展開複核。 |
| `controls[].left, right, kind` | 依 `forensics/LINEAGE.md` §5 和 `codex-lineage/CODEX_LINEAGE.md` §3。independent 為 B25–TH、B26–TW，child 為 B25–SH。low、median、high 同用 joint_layers.tsv 對應配對的 cos。 |
| `screen.found, ok, selected` | `forensics/results/screen_fingerprint.csv` 的總列數、status=ok 數、其中 d_ct > 0 且 0 < d_c0 < 0.3 的數量，沿用 `06_summarise_screen.py`。 |
| `screen.valid, low, median, high` | 上一列選出的 260 組取有限的 cos_dec2d，計數、最小值、中位數及最大值。9 組缺值不補零。 |
| `screen.childN, childLow, childHigh` | `forensics/results/screen_posctrl_target-breeze-asr-25.csv` 中 status=ok 的四個 shaobai880824 衍生版，取 cos_dec2d 的筆數、最小、最大值。 |

底紋顯示對照逐層觀察範圍。兩組獨立微調合併取外界，已知接續微調只取一對。七個候選的**中位數**皆在前者範圍內。部分單層超出這個範圍。這些範圍沒有機率或顯著性的意義。單一探針結果、解碼器合併值、全模型合併值與逐層中位數須分開報導。勿把相似度當百分比或據以認定訓練者、時數或資料來源。

目前主圖顯示 −0.05 至 0.90，探針圖顯示 −0.05 至 1.00。若更換研究對象，須重檢座標範圍、對照關係和結論。產生器會檢查候選中位數與母數。
