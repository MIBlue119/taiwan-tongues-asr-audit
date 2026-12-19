# 政府語料相關經費

按[台灣語音語料調查](https://taiwan-speech-data.weiren.chatgpt.site/) 2026-12-19 本機快照的「各機關的投入與可用成果」及 24 件逐案表核對，再從 `site/data/speech_contracts.csv` 重算。只讀取該檔。各欄使用整數新臺幣元。

| data.json 欄位 | 來源 |
|---|---|
| `years` | 逐案表／CSV「立約或決標年」最小與最大值。 |
| `groups[].name` | 「機關組別」依調查表展開。教育部含國教院，原語會對應原民會／原語會。 |
| `groups[].count, ntd` | 分組筆數及「金額新臺幣元」加總。主案共 24 件，287,695,504 元。 |
| `aiCount, aiNTD` | 「類別」為「族語 AI」的筆數與金額，已包含在主案內。 |
| `reference.name, ntd, letter` | `research/ADI_REPLY.md` 的 ASR 子項與首段文號。30,000,000 元為服務分包，未進入 groups。 |

主表 05、06 為教育部決算所列合約金額，其餘採決標金額。跨年案只計一次，不加計預算、變更、決算實現數或對照項目。分包金額僅用於同尺度顯示。原決標及變更後母案也未加總。

在專案根目錄執行 `python -B design/refresh.py spending` 及 `python -B design/build.py`。更新快照時需同步核對總額、件數檢查和回函內容。
