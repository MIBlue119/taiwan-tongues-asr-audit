#!/usr/bin/env bash
# 重現 PROVENANCE.md 的相似度數字。
# 用法: run_all.sh <Taiwan-Tongues-ASR-CE clone 路徑> <工作目錄(會下載上游檔案)>
# 只讀取/比對文字，不執行任何被稽核的程式碼。
set -euo pipefail
T=$(realpath "$1"); W=$(realpath "$2"); S="$(dirname "$(realpath "$0")")/similarity.py"
mkdir -p "$W/hf"; cd "$W"
[ -d vsai ] || git clone -q https://github.com/alesaccoia/VoiceStreamAI vsai
for t in v4.31.0 v4.57.0; do
  [ -s hf/seq2seq_$t.py ] || curl -s -o hf/seq2seq_$t.py https://raw.githubusercontent.com/huggingface/transformers/$t/examples/pytorch/speech-recognition/run_speech_recognition_seq2seq.py
done
[ -s hf/streaming_event.py ] || curl -s -o hf/streaming_event.py https://raw.githubusercontent.com/huggingface/community-events/main/whisper-fine-tuning-event/run_speech_recognition_seq2seq_streaming.py
[ -s coc_hf.md ] || curl -s -o coc_hf.md https://raw.githubusercontent.com/huggingface/transformers/main/CODE_OF_CONDUCT.md
git -C "$T" show 506bc68:train_asr.py > train_asr_init.py

echo "## train_asr.py (HEAD) vs HF example"; python3 -I "$S" tokens "$T/train_asr.py" hf/seq2seq_v4.31.0.py hf/seq2seq_v4.57.0.py hf/streaming_event.py
python3 -I "$S" file "$T/train_asr.py" hf/seq2seq_v4.31.0.py
echo "## train_asr.py (init 506bc68) vs HF example"; python3 -I "$S" tokens train_asr_init.py hf/seq2seq_v4.31.0.py; python3 -I "$S" file train_asr_init.py hf/seq2seq_v4.31.0.py
echo "## CODE_OF_CONDUCT.md vs huggingface/transformers"; python3 -I "$S" file "$T/CODE_OF_CONDUCT.md" coc_hf.md
echo "## api/stt_streaming/src/** vs VoiceStreamAI (全 git 歷史中同名檔之最佳匹配)"
for f in asr/asr_factory.py asr/asr_interface.py asr/faster_whisper_asr.py vad/vad_factory.py vad/vad_interface.py vad/pyannote_vad.py buffering_strategy/buffering_strategies.py buffering_strategy/buffering_strategy_factory.py buffering_strategy/buffering_strategy_interface.py audio_utils.py client.py main.py; do
  echo "# $f"; python3 -I "$S" githist "$T/api/stt_streaming/src/$f" vsai "$(basename $f)" | head -1
done
echo "## 無同名上游檔者：對 VoiceStreamAI 全部 .py 歷史 blob 取最佳匹配"
for f in api/stt_streaming/src/utils.py api/stt_streaming/src/vad/simple_vad.py api/streaming_asr.py api/file_asr.py api/auth_api.py api/auth_shared.py api/app.py api/punctuation.py api/repetition.py api/build.py cer.py evaluate_asr.py; do
  echo "# $f"; python3 -I "$S" githist "$T/$f" vsai .py | head -1
done

echo "## 基準線(noise floor)：與『同類但無關』腳本的相似度"
[ -s hf/ctc_v4.31.0.py ] || curl -s -o hf/ctc_v4.31.0.py https://raw.githubusercontent.com/huggingface/transformers/v4.31.0/examples/pytorch/speech-recognition/run_speech_recognition_ctc.py
[ -s hf/summ_v4.31.0.py ] || curl -s -o hf/summ_v4.31.0.py https://raw.githubusercontent.com/huggingface/transformers/v4.31.0/examples/pytorch/summarization/run_summarization.py
[ -s base_yeyu_finetune.py ] || curl -s -o base_yeyu_finetune.py https://raw.githubusercontent.com/yeyupiaoling/Whisper-Finetune/master/finetune.py
[ -s base_ufal_server.py ] || curl -s -o base_ufal_server.py https://raw.githubusercontent.com/ufal/whisper_streaming/main/whisper_online_server.py
[ -s base_ufal_online.py ] || curl -s -o base_ufal_online.py https://raw.githubusercontent.com/ufal/whisper_streaming/main/whisper_online.py
echo "# train_asr.py vs 同 repo 姊妹範例(CTC、摘要；共用 HF 樣板) 與 第三方 Whisper 微調腳本"
python3 -I "$S" tokens "$T/train_asr.py" hf/ctc_v4.31.0.py hf/summ_v4.31.0.py base_yeyu_finetune.py
python3 -I "$S" file "$T/train_asr.py" hf/ctc_v4.31.0.py hf/summ_v4.31.0.py base_yeyu_finetune.py
echo "# stt_streaming 各檔 vs 另一個無關的 Whisper 串流專案 (ufal/whisper_streaming)"
for f in asr/faster_whisper_asr.py vad/pyannote_vad.py buffering_strategy/buffering_strategies.py client.py main.py utils.py audio_utils.py; do
  echo "# $f"; python3 -I "$S" file "$T/api/stt_streaming/src/$f" base_ufal_server.py base_ufal_online.py
done
