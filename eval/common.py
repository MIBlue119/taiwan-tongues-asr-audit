"""Shared configuration for the Taiwan-Tongues ASR benchmark.

All paths are configurable through environment variables; nothing is
hard-coded to a particular machine.

  EVAL_CACHE_DIR  root for everything downloaded/derived   (default ./cache)
  EVAL_DATA_DIR   extracted datasets                       (default $EVAL_CACHE_DIR/data)
  EVAL_CT2_DIR    CTranslate2 float16 model directories    (default $EVAL_CACHE_DIR/ct2)
  EVAL_RESULTS_DIR hypotheses + summaries                  (default ./results)
  HF_HOME         Hugging Face cache (standard variable)   (default $EVAL_CACHE_DIR/hf)
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_DIR = Path(os.environ.get("EVAL_CACHE_DIR", "./cache")).resolve()
DATA_DIR = Path(os.environ.get("EVAL_DATA_DIR", CACHE_DIR / "data")).resolve()
CT2_DIR = Path(os.environ.get("EVAL_CT2_DIR", CACHE_DIR / "ct2")).resolve()
RESULTS_DIR = Path(os.environ.get("EVAL_RESULTS_DIR", HERE / "results")).resolve()
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))

# Pinned Hugging Face revisions (commit SHAs) so that the benchmark is reproducible.
DATASETS = {
    "zhtw": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample",
        "revision": "ae716234c7188e2b87431b7c1a8a18036819b334",
        "label": "國語",
        "origin": "common_voice",
    },
    "hokkien": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample",
        "revision": "bd6f66281acd082d26cd5e40f8d6289e2adf40d1",
        "label": "台語",
        "origin": "common_voice",
    },
    "hakka": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hakka-sample",
        "revision": "dc02f48233f7067951557f2ac4e192f8b176f247",
        "label": "客語",
        "origin": "tts_synthetic",
    },
    "en": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-en-sample",
        "revision": "c4419abb693bc73f376853e1b407dc51e8b60304",
        "label": "英語",
        "origin": "common_voice",
    },
}
LANGS = list(DATASETS)
# Languages scored with CER only (Han script). English is scored with WER (headline) + CER.
HAN_LANGS = ["zhtw", "hokkien", "hakka"]
WER_LANGS = ["en"]

# kind == "ct2": the repo already is a CTranslate2 / faster-whisper model directory.
# kind == "hf":  transformers checkpoint, converted locally to CTranslate2 float16.
MODELS = {
    "whisper-large-v2": {
        "repo": "openai/whisper-large-v2",
        "revision": "ae4642769ce2ad8fc292556ccea8e901f1530655",
        "kind": "hf",
        "allow": ["model.safetensors"],
        "label": "openai/whisper-large-v2",
    },
    "taiwan-tongues-v1.0": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0",
        "revision": "377a5ad846a925b37caea7e4f3973181b76671d0",
        "kind": "ct2",
        "allow": ["model.bin", "vocabulary.json"],
        "label": "adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0",
    },
    "breeze-asr-26": {
        "repo": "MediaTek-Research/Breeze-ASR-26",
        "revision": "7b992682e7f5ceedd0a41ebec240f01ba469d19e",
        "kind": "hf",
        "allow": ["model-*.safetensors", "model.safetensors.index.json"],
        "label": "MediaTek-Research/Breeze-ASR-26",
    },
    "breeze-asr-25": {
        "repo": "MediaTek-Research/Breeze-ASR-25",
        "revision": "cffe7ccb404d025296a00758d0a33468bec3a9d0",
        "kind": "hf",
        "allow": ["model.safetensors"],
        "label": "MediaTek-Research/Breeze-ASR-25",
    },
    # The ministry's "for fine-tuning" HF checkpoint. Not a benchmark column; used only by
    # the language-switch diagnosis to compare it with the CTranslate2 inference model.
    "taiwan-tongues-pretrained-v1.0": {
        "repo": "adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0",
        "revision": "44a55e62fef44a5508ad146ca6120e850a98ecaf",
        "kind": "hf",
        "allow": ["model.safetensors"],
        "label": "adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0",
        "reference_only": True,
    },
}
MODEL_KEYS = [k for k, m in MODELS.items() if not m.get("reference_only")]
ALL_MODEL_KEYS = list(MODELS)
# Small config/tokenizer files fetched for every model in addition to "allow".
COMMON_ALLOW = [
    "*.json", "merges.txt", "README.md", "LICENSE",
]

# Decoding configurations (identical for every model).
#  common   : headline setting. Beam 5, greedy temperature only (no fallback),
#             no VAD, no previous-text conditioning, no prompt.
#  upstream : what the ministry's own evaluate_asr.py does (VAD filter on,
#             faster-whisper default temperature fallback, condition on previous
#             text, empty initial prompt).
DECODE_CONFIGS = {
    "common": dict(
        beam_size=5,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
        word_timestamps=False,
        initial_prompt=None,
    ),
    "upstream": dict(
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
        word_timestamps=False,
        initial_prompt="",
    ),
}

# Language token given to the decoder, per (dataset language, decode config).
#
# Whisper large-v2's vocabulary has no Taiwanese Hokkien (nan) or Hakka (hak)
# token, and the ministry's own inference code passes language="zh" for
# everything: evaluate_asr.py hard-codes language="zh", and api/file_asr.py only
# accepts ("zh", "id") and falls back to "zh" for any other code, English
# included. Therefore:
#   Mandarin / Hokkien / Hakka : <|zh|> in every config, for every model.
#   English, config "common"   : <|en|> for every model (the correct token).
#   English, config "upstream" : <|zh|> for every model (what the ministry's
#                                code would actually send for an English clip).
WHISPER_TASK = "transcribe"
_LANGUAGE_TOKEN = {
    "en": {"common": "en", "hf-matched": "en", "upstream": "zh"},
}


def whisper_language(lang: str, config: str) -> str:
    return _LANGUAGE_TOKEN.get(lang, {}).get(config, "zh")


SEED = 20261219


def manifest_path(lang: str, split: str) -> Path:
    return DATA_DIR / lang / f"{split}.manifest.jsonl"


def model_dir(key: str) -> Path:
    return CT2_DIR / key


def hyp_path(model: str, lang: str, split: str, config: str) -> Path:
    return RESULTS_DIR / "hyp" / config / split / f"{model}.{lang}.jsonl"
