# 證據標示與查核限制

`data.json` 的 grades 每筆含 key、label、definition 與 example。key 控制圖形與框線，label 永遠以文字顯示。definition 和 example 是依下列報告整理的編輯文字，更新後執行 `python -B design/build.py`。

| key | 取材依據 |
|---|---|
| confirmed | `codex-lineage/CODEX_LINEAGE.md` §1 兩種格式的權重逐值比對。 |
| strong | 同報告 §2、3 的基底與權重分布。 |
| suggestive | `codex-training-extent/CODEX_TRAINING_EXTENT.md` 文字線索、繁簡字與替代解釋。 |
| absent | `codex-lineage/CODEX_LINEAGE.md` 開頭「無證據」的範圍。改寫為「未發現證據」以保留查核範圍。 |
| unknown | `codex-training-extent/CODEX_TRAINING_EXTENT.md` §1 的不重複時數問題。 |

limit 的 title、gap、checked、need 依 `forensics/LINEAGE.md`「無法查證的項目」整理，依序說明問題、缺什麼、做過什麼、還要什麼。若只用單一標示或限制框，載入 `design/audit.css` 即可，不需要外層 figure 或 JavaScript。

```html
<p><span class="ta-badge" data-grade="confirmed">確證</span>
  兩份模型的對應權重逐值相同。</p>
<aside class="ta-limit" aria-label="本次未查證">
  <strong>本次未查證</strong>
  <p>回函列出場域實證要求。我們未取得驗收紀錄，無法確認完成數。</p>
</aside>
```

徽章跟著命題使用。引用回函時另寫明「依數產署回函」，不要把機關當作證據等級。研究尚在進行使用原有的 pending 提示。
