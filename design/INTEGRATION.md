# 站方整合清單

先用瀏覽器開啟 [圖表與插圖總覽](index.html)。每個 `components/<名稱>/index.html` 也是一份完整離線檔，無外部程式庫、字型或網路請求。各元件的 README 有欄位對照。所有資料和文字在建置時產生，網頁不需要執行 Python 或 JavaScript。

## 1　放置元件

| 元件 | 建議位置 | 必要資料 |
|---|---|---|
| [evidence](components/evidence/) | 結論各命題旁取用徽章，§6.6、§7、§10 放限制框 | grades、limit，見該目錄 README 的 HTML 範例 |
| [timeline](components/timeline/) | 換掉 §1.4 靜態表 | 版本與回函事件 events |
| [benchmark](components/benchmark/) | §2 的 bench_chart，保留 bench_main 的 ID 及成對比較 | 四語 test/common 的 rate、ci95、n、origin 與 expected |
| [provenance](components/provenance/) | §5 結果表前，原始證據保留於展開區 | 固定版本 Python 清單、非空行、來源、相似度與授權標示 |
| [lineage](components/lineage/) | §6.5 獨立比對。§6.3 原圖是六組解碼器合併值，請分開標明 | 七組逐層中位數、三組校準、探針摘要與六組解碼器複核 |
| [spending](components/spending/) | 換掉 §9 的 spend_chart，保留逐案連結和成果欄 | groups 和另列的 reference，主案合計只加 groups |

## 2　接入 site/build.py

- [ ] 建置後將 `design/audit.css` 接在既有 style.css 最後一次即可。CSS 使用 `ta-` 前綴，沿用站方 `--bg`、`--fg`、`--muted`、`--acc`、`--line`、`--code`。新增的藍色與斜紋設在元件內。深色模式會自動切換。
- [ ] 在 blocks 組好後、render 前加入以下片段。若只選部分元件，縮短清單即可。也能直接從每份 demo 複製完整 `<figure>…</figure>`。不要嵌入 demo 的 body 或整份 style。

```python
from importlib.util import module_from_spec, spec_from_file_location

design = REPO / "design"
spec = spec_from_file_location("audit_figures", design / "build.py")
figures = module_from_spec(spec)
spec.loader.exec_module(figures)
for name in ("timeline", "provenance", "lineage", "benchmark", "spending"):
    blocks["viz_" + name] = figures.render(name)
```

- [ ] 在 Markdown 獨立一行放 `{{viz_lineage}}` 這類替換標籤，不必改原本的正規表示式。更新 benchmark 與 spending 時，刪除同一位置重複的舊圖。勿直接把逐層中位數套進原本的 decoder 圖說。
- [ ] 現有 illustration() 已接主圖與耳機。加上 archive（§1.4）和 lineage（§6）時，同時複製 PNG。主圖使用 1536 × 768，章圖為 1280 × 640。主圖保留原比例。精確提示詞與替代文字見 [images/README.md](images/README.md)。

```html
<picture>
  <source srcset="img/hero.webp" type="image/webp">
  <img src="img/hero.png" alt="" width="1536" height="768" decoding="async">
</picture>
```

## 3　更新與驗收

- [ ] 從專案根目錄執行。已有快照可只跑 build。正式發布先同步 summary.json，同一次建置要使用相同的 results 目錄。

```sh
python -B design/refresh.py benchmark --results eval/results
python -B design/refresh.py lineage
python -B design/refresh.py spending
python -B design/build.py
python -B design/verify.py
```

- [ ] 尚無總表時，使用 eval 的 Python 與 EVAL_DATA_DIR，將第一行改為 `python -B design/refresh.py benchmark --from-hyp`。結果不完整的格子是 null、placeholder=true。程式來源另需原專案快照，見 provenance README。更新事件及證據分級時人工核對 JSON。
- [ ] 驗證工具需要 html5lib、Pillow。另可加 `--browser` 跑 Playwright Chromium（可用 CHROME 指定執行檔）。站方另跑原有 `site/verify.py`，確認分數一致、媒體可讀。整合後以手機及鍵盤逐項開啟資料表，做一次實際列印預覽。

本次已用無頭 Firefox 查看全部六個 demo 的 360 px、1280 px 明暗版本，另測 320 px 套用站方 CSS、360 px 展開表格及 780 px 套用列印樣式。Chromium 在本機沙箱啟動失敗，Firefox 測試採命令列截圖。未實測螢幕閱讀器、實體鍵盤焦點順序、Safari、紙本分頁或音訊聽感。
