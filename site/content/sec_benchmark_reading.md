### 2.1 國語：數產署模型的錯誤率較高 {#zh-result}

完整報告：`eval/EVAL.md`。這一節的數字全部在建置時從 `eval/results/` 讀出。

數產署模型在國語測試集（{{r_zh_n}} 句）的 CER 是 {{r_zh_subj}}%，whisper-large-v2 是 {{r_zh_base}}%。同一批句子成對重抽，差距是 {{r_zh_diff}} 個百分點，95% 區間 {{r_zh_diff_ci}}，不含 0。

改用數產署自己的計分規則或解碼設定，結論相同：

{{r_zh_robust}}

{{r_zh_same_rank}}差距有兩個來源。第一，數產署模型把 {{r_ls_n}} 句國語寫成通順但無關的英文，這些句子貢獻了全部 {{r_zh_edits}} 個編輯中的 {{r_ls_edits}} 個。第二，排除這些句子後，它的 CER 仍是 {{r_ls_excl}}% {{r_ls_excl_ci}}，比 whisper-large-v2 高約 {{r_ls_gap}} 個百分點。

### 2.2 國語音檔被寫成英文：查證過程 {#lang-switch}

例如「{{r_ls_ex_ref}}」被寫成 *{{r_ls_ex_hyp}}*。為了確認這不是評測程式造成的，評測對這 {{r_ls_nsw}} 句和 {{r_ls_nct}} 句固定種子抽出的對照句做了下面的檢查（`eval/diagnose_langswitch.py`，結果在 `eval/results/langswitch_diagnosis.taiwan-tongues-v1.0.zhtw.test.json`）：

{{r_ls_table}}

- 送進解碼器的 prompt 是 `<|startoftranscript|><|zh|><|transcribe|>`，token id `[{{r_ls_prompt}}]`。語言標記和任務標記都正確。
- 模型自己的語言辨識對這 {{r_ls_nsw}} 句給 `<|zh|>` 的平均機率是 {{r_ls_pzh}}，給 `<|en|>` 的是 {{r_ls_pen}}。不指定語言時，{{r_ls_auto_zh}} 句都被偵測為中文。模型知道這是中文，解碼器仍然寫出英文。
- 重跑一次，{{r_ls_rerun_same}} 句的輸出逐字相同。改用 float32、繞過 faster-whisper 直接呼叫 CTranslate2，結果不變。所以這不是量化或包裝程式造成的，是模型本身的行為。
- 數產署自己的解碼設定靠 temperature 回退救回其中 {{r_ls_up_saved}} 句，仍有 {{r_ls_up}} 句輸出英文。整個測試集在該設定下仍有 {{r_ls_up_full}} 句切換。
- 同一組權重用 transformers 解碼，只剩 {{r_ls_hf}} 句。兩個解碼器的 beam search 實作不同，這些句子的中文假設和英文假設分數很接近，所以結果會隨實作改變。數產署自己發佈和使用的是 CTranslate2 格式，主要結果因此用 CTranslate2。
- whisper-large-v2 在同樣的句子上是 {{r_ls_whisper}} 句。
- 和說話人有關：這 {{r_ls_n}} 句來自 {{r_ls_speakers}} 位說話人，其中一位{{r_ls_top_tot}}。

除了整句切換，數產署模型還有句中夾英文的輸出。這類句子含漢字，沒有算進這 {{r_ls_n}} 句。其他模型也有同類行為，只是發生在不同語言：{{r_ls_others}}。

### 2.3 台語、客語、英語 {#other-langs}

**台語：量到的主要是寫法，不是辨識。** 四個模型的 CER 都在 {{r_hok_min}}% 以上，其中 {{r_hok_n100}} 個超過 100%。參考答案是台文漢字的詞條，平均 {{r_hok_avg}} 個字。模型多半輸出華語用字，一個字不同就是很高的 CER，多寫幾個字就超過 100%。最低的是台語專用的 {{r_hok_best}}（{{r_hok_best_v}}%），但仍然很高。這一欄只適合看「誰比較會寫台文漢字」，不適合當台語辨識率。

**客語：數產署模型領先，但測試集是合成語音。** 數產署模型 {{r_hak_subj}}%，其他三個模型 {{r_hak_lo}}% 到 {{r_hak_hi}}%。對 whisper-large-v2 的成對差異是 {{r_hak_diff}} 個百分點 {{r_hak_diff_ci}}，不含 0。從示範訓練集另抽 {{r_hak_tr_n}} 句當補充樣本，結果相同：{{r_hak_tr_subj}}% 對 {{r_hak_tr_base}}%。限制是：測試集只有 {{r_hak_n}} 句，全部由專案團隊自己的語音合成模型產生，參考答案是華語句子。數產署模型的訓練資料可能來自同一套合成系統。這個領先能不能推到真人客語，這份資料回答不了。

**英語：語言標記決定結果。** 給正確的 `<|en|>` 標記時，數產署模型的 WER 是 {{r_en_subj}}%，whisper-large-v2 是 {{r_en_base}}%，成對差異 {{r_en_diff}} 個百分點 {{r_en_diff_ci}}。最低的是 {{r_en_best}}（{{r_en_best_v}}%）。Breeze-ASR-26 是 {{r_en_b26}}%，其中 {{r_en_b26_ls}} 句直接輸出中文。數產署自己的程式對所有音檔一律送 `<|zh|>`。照那個設定跑，數產署模型幾乎不受影響（{{r_en_up_subj}}%），whisper-large-v2 則有 {{r_en_up_base_ls}} 句被翻成中文，WER 升到 {{r_en_up_base}}%。[第 7 節](#training-data)發現數產署模型的英語是掛在 `<|zh|>` 標記下訓練的，和這個結果一致。

### 2.4 Breeze-ASR-26 的數字 {#breeze26}

Breeze-ASR-26 是針對台語訓練的模型，在國語、客語、英語上是在設計用途之外。它的數字還受兩個設定影響：

- **不做 temperature 回退對它不利。** 主要設定不做回退。改用數產署 `evaluate_asr.py` 的設定（開啟回退）後，Breeze-ASR-26 的國語 CER 從 {{r_b26_zh}}% 降到 {{r_b26_zh_up}}%，數產署模型從 {{r_zh_subj}}% 降到 {{r_subj_zh_up}}%。{{r_up_rank}}
- **後端的選擇對它影響很大。** 用 transformers 對照跑每個語言的前 {{r_hf_n}} 句，有 {{r_hf_runaway}} 個「模型、語言、句子」組合出現同一段文字重複到長度上限的失控輸出，其中 {{r_hf_runaway_b26}} 個是 Breeze-ASR-26。主要結果用的 CTranslate2 路徑在同樣的句子上有 {{r_hf_runaway_ct2}} 個。照 transformers 的方式跑，它在這 {{r_hf_n}} 句的國語 CER 是 {{r_hf_b26_zh}}%。主要結果的路徑對它比較有利。

### 2.5 測試句與訓練句的重疊 {#overlap}

`eval/leakage.py` 比對每個語言示範資料集的 `test.tsv` 和 `train.tsv`：

{{r_leak_table}}

國語和台語的訓練集與測試集不是按說話人或句子切開的，同一批人唸同一批句子，只是不同的錄音檔。用這份訓練集微調、再用這份測試集評估，分數會偏樂觀。數產署說模型不是用示範語料訓練的，[第 7 節](#training-data)的成員推論也找不到看過示範訓練集的痕跡。{{r_leak_zh_reading}}

### 2.6 事前寫下的預期，有兩項錯了 {#expectations}

評測者在任何模型產生輸出之前（{{r_expect_when}}），把預期寫進 `eval/results/expected_claim.txt`。和結果不符的兩項如下：

{{r_expect_table}}

評測報告把這個對照原樣保留。台語與英語的預期和結果相符，全文見 `eval/EVAL.md`。
