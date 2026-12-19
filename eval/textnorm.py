"""Text normalisation and CER helpers.

Two normalisations are implemented:

* ``normalize_common``  - the benchmark's headline normalisation, applied identically
  to reference and hypothesis of every model.
* ``ministry_*``        - a re-implementation of the post-processing used by the
  ministry's own ``evaluate_asr.py`` / ``cer.py`` (adi-gov-tw/Taiwan-Tongues-ASR-CE,
  commit c4b2c275), so that the ministry model can also be scored "its own way".
"""
from __future__ import annotations

import difflib
import re
import unicodedata
import warnings

import cn2an
import opencc
from rapidfuzz.distance import Levenshtein

_s2tw = opencc.OpenCC("s2tw")

# A parenthesised span with no Han character inside, e.g. the Tai-lo romanisation
# that the Common Voice nan-tw sentences carry: "道館（tō-kuán）" -> "道館".
_HAN = r"㐀-䶿一-鿿豈-﫿\U00020000-\U0003ffff"
_ROMAN_PAREN = re.compile(rf"[（(][^（()）{_HAN}]*[)）]")


def strip_romanisation(text: str) -> str:
    return _ROMAN_PAREN.sub("", text)


def normalize_common(text: str, strip_roman: bool = True) -> str:
    """Headline normalisation.

    1. drop parenthesised romanisation annotations (spans without Han characters)
    2. Unicode NFKC (full-width -> half-width, compatibility forms)
    3. Simplified -> Traditional with OpenCC ``s2tw`` (character-level, Taiwan
       standard glyphs; *no* phrase/vocabulary rewriting as ``s2twp`` would do)
    4. lowercase
    5. remove every punctuation / symbol / whitespace / control character
       (Unicode categories P*, S*, Z*, C*), i.e. CER is counted over letters,
       digits and Han characters only
    """
    if strip_roman:
        text = strip_romanisation(text)
    text = unicodedata.normalize("NFKC", text)
    text = _s2tw.convert(text)
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] not in "PSZC")


# --------------------------------------------------------------------------- #
# English: Whisper's EnglishTextNormalizer (lowercase, strip punctuation, expand
# contractions, spell numbers as digits, British -> American spelling). The class
# ships with transformers; english_spelling.json is the spelling map published as
# normalizer.json in openai/whisper-large-v2 (vendored next to this file).
# --------------------------------------------------------------------------- #
_english_normalizer = None


def normalize_english(text: str) -> str:
    global _english_normalizer
    if _english_normalizer is None:
        import json
        from pathlib import Path

        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        mapping = json.loads((Path(__file__).with_name("english_spelling.json")).read_text(encoding="utf-8"))
        _english_normalizer = EnglishTextNormalizer(mapping)
    return _english_normalizer(text).strip()


def english_words(text: str) -> list[str]:
    """Word sequence for WER: Whisper English normaliser, then whitespace split."""
    return normalize_english(text).split()


def normalize_english_chars(text: str) -> str:
    """Character sequence for English CER: Whisper English normaliser, then the
    common normalisation (which also removes spaces, as for the Han-script languages)."""
    return normalize_common(normalize_english(text), strip_roman=False)


# --------------------------------------------------------------------------- #
# Ministry pipeline (re-implemented from upstream evaluate_asr.py and cer.py)
# --------------------------------------------------------------------------- #
_REPLACE_WORDS = {
    "百分之十五": "15%",
    "百分之五": "5%",
    "百分之十二點五": "12.5%",
    "百分之七": "7%",
    "零八零零零九五九八": "080009598",
}
_CHARS_TO_IGNORE = (
    r'[,"\'。，^¿¡；「」《》:：＄$\[\]〜～·・‧―─–－⋯、＼【】=<>{}_〈〉　）（—『』«»→„…(),`&＆﹁﹂#＃\\!?！;]'
)
_HOMOPHONE = {"她": "他", "它": "他", "臺": "台", "著": "著", "的": "的", "得": "的"}
_CN_DIGITS = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def ministry_postprocess_hyp(text: str) -> str:
    """evaluate_asr.py: replace_words -> s2tw -> cn2an -> strip punctuation + NFKC -> lower."""
    for old, new in _REPLACE_WORDS.items():
        text = text.replace(old, new)
    text = _s2tw.convert(text)
    if text:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                text = cn2an.transform(text, "cn2an")
        except Exception:
            pass
    text = re.sub(_CHARS_TO_IGNORE, "", text)
    return unicodedata.normalize("NFKC", text).lower()


def _arabic_to_chinese(num_str: str) -> str:
    if (num_str.startswith("0") and len(num_str) > 1) or len(num_str) > 9:
        return "".join(_CN_DIGITS[int(d)] for d in num_str)
    units = ["", "十", "百", "千", "萬", "十萬", "百萬", "千萬", "億"]
    try:
        num_str = str(int(num_str))
    except ValueError:
        return ""
    length, result, zero_flag = len(num_str), [], False
    for i, digit in enumerate(num_str):
        n = int(digit)
        if n == 0:
            zero_flag = True
        else:
            if zero_flag:
                result.append(_CN_DIGITS[0])
                zero_flag = False
            result.append(_CN_DIGITS[n] + units[length - i - 1])
    if result and result[-1] == _CN_DIGITS[0] and len(result) > 1:
        result.pop()
    if not result:
        return _CN_DIGITS[0]
    if len(result) == 2 and result[0] == "一十":
        result[0] = "十"
    return "".join(result)


def ministry_clean_text(text: str) -> str:
    """cer.py clean_text(): homophone folding, digits -> Chinese numerals,
    keep only [\\u4e00-\\u9fa5a-zA-Z], lowercase."""
    text = text.replace("\n", "").replace("\r", "")
    for old, new in _HOMOPHONE.items():
        text = text.replace(old, new)
    text = re.sub(r"\d+", lambda m: _arabic_to_chinese(m.group(0)), text)
    return re.sub(r"[^一-龥a-zA-Z]", "", text).lower()


def normalize_ministry_ref(text: str, strip_roman: bool = True) -> str:
    return ministry_clean_text(strip_romanisation(text) if strip_roman else text)


def normalize_ministry_hyp(text: str) -> str:
    return ministry_clean_text(ministry_postprocess_hyp(text))


def ministry_difflib_errors(ref: str, hyp: str) -> int:
    """Error count exactly as upstream cer.py computes it (difflib.SequenceMatcher
    opcodes, which is *not* a minimal edit distance)."""
    errors = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp).get_opcodes():
        if tag == "replace":
            errors += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            errors += i2 - i1
        elif tag == "insert":
            errors += j2 - j1
    return errors


# --------------------------------------------------------------------------- #
_HAN_RE = re.compile(rf"[{_HAN}]")
_CJK_RE = re.compile(rf"[{_HAN}\u3040-\u30ff\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[a-z]")


def is_language_switch(ref: str, hyp: str, lang: str) -> bool:
    """Output written in the wrong script for the language of the clip.

    Han-script languages (zhtw / hokkien / hakka): the reference contains Han
    characters and the normalised hypothesis is non-empty but contains none
    (in practice: fluent English, occasionally kana or hangul).
    English: at least half of the normalised hypothesis is Han / kana / hangul.
    """
    h = normalize_common(hyp)
    if not h:
        return False
    if lang == "en":
        return len(_CJK_RE.findall(h)) * 2 >= len(h)
    return bool(_HAN_RE.search(normalize_common(ref))) and not _HAN_RE.search(h)


def edit_counts(ref, hyp) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of a minimal alignment.
    ref/hyp are strings (characters) or lists of words."""
    s = d = i = 0
    for op in Levenshtein.editops(ref, hyp):
        if op.tag == "replace":
            s += 1
        elif op.tag == "delete":
            d += 1
        else:
            i += 1
    return s, d, i
