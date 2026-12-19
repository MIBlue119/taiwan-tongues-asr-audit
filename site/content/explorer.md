# 逐句瀏覽：每一句測試音檔、每個模型寫了什麼

這一頁可以翻閱測試集的每一句。每一句列出參考答案、各模型在[實測](index.html#benchmark)主要設定下的輸出與該句的錯誤率。和參考答案不同的地方有標記：<span class="legend xp"><b>錯</b> 是不同的字，<i>多</i> 是多寫的字，<s>漏</s> 是漏掉的字。</span>

- 文字是正規化後的內容，也就是實際拿去計分的文字。每一句下方可以展開正規化前的原始文字。
- 錯誤率的算法與實測相同，由 `site/analysis.py` 用 `eval/textnorm.py` 計算。國語、台語、客語是 CER，英語是 WER。
- 「A」「B」可以任選兩個模型。篩選「A 全對而 B 有錯」再把 A、B 對調，就能看到兩個方向各有哪些句子。
- {{audio_note}}
- 讀數字之前請先看各語言測試集的限制：[實測的限制](index.html#benchmark)。

{{incomplete_note}}

<div id="xp" class="xp" markdown="0">
<div class="xp-controls" role="group" aria-label="篩選與排序">
<label class="lang">語言 <select id="xp-lang">{{xp_lang_options}}</select></label>
<label>模型 A <select id="xp-a"></select></label>
<label>模型 B <select id="xp-b"></select></label>
<label>篩選 <select id="xp-filter">
<option value="all">全部</option>
<option value="a_ok_b_bad">A 全對而 B 有錯</option>
<option value="b_ok_a_bad">B 全對而 A 有錯</option>
<option value="a_better">A 的錯誤率比 B 低</option>
<option value="b_better">B 的錯誤率比 A 低</option>
<option value="all_ok">所有模型都全對</option>
<option value="all_bad">所有模型都有錯</option>
<option value="over">任一模型錯誤率超過 100%</option>
</select></label>
<label>排序 <select id="xp-sort"></select></label>
<label class="q">搜尋文字 <input id="xp-q" type="search" placeholder="參考答案、模型輸出或檔名" autocomplete="off"></label>
</div>
<p class="meta xp-bar"><span id="xp-status" role="status"></span><span id="xp-dl"></span></p>
<div id="xp-list"></div>
<div class="xp-pager"><button type="button" id="xp-prev">上一頁</button><span id="xp-page"></span><button type="button" id="xp-next">下一頁</button></div>
</div>
<noscript><p>這一頁需要 JavaScript。逐句結果也可以直接下載：{{noscript_downloads}}</p></noscript>
<script src="explorer.js" defer></script>

## 音檔來源與授權

音檔取自數產署的示範語料集，以 CC0-1.0 釋出。國語、台語、英語的錄音來自 Mozilla Common Voice 22.0 的志願錄音者，客語是數產署專案團隊以語音合成產生。本站把音檔轉成單聲道 32 kbps 的 MP3，內容沒有剪輯。
