"""Listening gallery: fixed-seed stratified selection, cards, audio and spectrograms.

Per-utterance data comes from analysis.load(), i.e. the eval's own normalisation and
edit distance.
"""
from __future__ import annotations

import concurrent.futures
import html
import random
import subprocess
from pathlib import Path

import numpy as np

import analysis as A
import common as C  # eval/common.py

# The selection rule looks at these three models only. Breeze-ASR-25 is shown on the
# cards when its run is complete but never influences which clips are picked.
SELECTION_MODELS = ["whisper-large-v2", "taiwan-tongues-v1.0", "breeze-asr-26"]
SUBJECT, BASELINE = A.SUBJECT, A.BASELINE

# (stratum, clips for a normal test set, clips for a test set under 100 utterances).
# Drawn in this order without replacement. The two "better" strata take the largest gaps
# in order (ties broken by id); the others are drawn at random with the fixed seed.
QUOTAS = [
    ("subject_better", 2, 2), ("baseline_better", 2, 2), ("runaway", 2, 2),
    *[(f"only_wrong:{m}", 2, 1) for m in SELECTION_MODELS],
    *[(f"only_right:{m}", 2, 1) for m in SELECTION_MODELS],
    ("all_correct", 3, 2), ("all_wrong", 3, 2),
]
DISPLAY_ORDER = (["all_correct"] + [f"only_wrong:{m}" for m in SELECTION_MODELS] +
                 [f"only_right:{m}" for m in SELECTION_MODELS] +
                 ["all_wrong", "subject_better", "baseline_better", "runaway", "fill"])
# One clip from each of these strata makes the compact "same sentence, every model" view.
DIGEST_STRATA = ["all_correct", "subject_better", "baseline_better", "all_wrong"]

# Spectrogram parameters: the Whisper front end (16 kHz, 25 ms window, 10 ms hop,
# 80 mel bands) and one fixed dB range for every clip, so colours are comparable.
SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 80
DB_MIN, DB_MAX = -60.0, 20.0  # dB re. 1.0 on librosa's unnormalised power mel spectrogram; clips peak near +19 dB


def stratum_label(s: str) -> str:
    if s.startswith("only_wrong:"):
        return f"只有 {A.short(s.split(':')[1])} 出錯"
    if s.startswith("only_right:"):
        return f"只有 {A.short(s.split(':')[1])} 全對"
    return {"all_correct": "三個模型都全對", "all_wrong": "三個模型都有錯",
            "subject_better": f"{A.short(SUBJECT)} 比 {A.short(BASELINE)} 好最多",
            "baseline_better": f"{A.short(BASELINE)} 比 {A.short(SUBJECT)} 好最多",
            "runaway": "失控輸出", "fill": "隨機補足"}[s]


def select(lang: str, d: dict) -> list[dict]:
    """-> [{id, stratum}] in display order; [] unless all three selection models are complete."""
    if any(m not in d["models"] for m in SELECTION_MODELS):
        return []
    rows = sorted(d["rows"], key=lambda r: r["id"])
    small = len(rows) < 100
    ok = lambda r, m: r["edits"][m] == 0
    gap = lambda r: r["err"][BASELINE] - r["err"][SUBJECT]  # > 0: the ministry model is better
    pools: dict[str, list[dict]] = {
        "subject_better": sorted([r for r in rows if gap(r) > 0], key=lambda r: (-gap(r), r["id"])),
        "baseline_better": sorted([r for r in rows if gap(r) < 0], key=lambda r: (gap(r), r["id"])),
        "runaway": [r for r in rows if any(r["err"][m] > 1.0 or r["mismatch"][m] for m in SELECTION_MODELS)],
        "all_correct": [r for r in rows if all(ok(r, m) for m in SELECTION_MODELS)],
        "all_wrong": [r for r in rows if not any(ok(r, m) for m in SELECTION_MODELS)],
    }
    for m in SELECTION_MODELS:
        others = [x for x in SELECTION_MODELS if x != m]
        pools[f"only_wrong:{m}"] = [r for r in rows if not ok(r, m) and all(ok(r, x) for x in others)]
        pools[f"only_right:{m}"] = [r for r in rows if ok(r, m) and not any(ok(r, x) for x in others)]
    rng = random.Random(f"{C.SEED}-{lang}")
    taken: set[str] = set()
    picked: list[dict] = []
    for stratum, k_normal, k_small in QUOTAS:
        k = k_small if small else k_normal
        pool = [r for r in pools[stratum] if r["id"] not in taken]
        chosen = pool[:k] if stratum in ("subject_better", "baseline_better") else rng.sample(pool, min(k, len(pool)))
        for r in chosen:
            taken.add(r["id"])
            picked.append({"id": r["id"], "stratum": stratum})
    target = sum(q[2] if small else q[1] for q in QUOTAS)
    rest = [r for r in rows if r["id"] not in taken]
    for r in rng.sample(rest, min(max(target - len(picked), 0), len(rest))):
        picked.append({"id": r["id"], "stratum": "fill"})
    picked.sort(key=lambda p: (DISPLAY_ORDER.index(p["stratum"]), p["id"]))
    return picked


# --------------------------------------------------------------------------- media
def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def make_audio(src: Path, dst: Path) -> None:
    """Mono 22.05 kHz MP3 at 32 kbit/s: plays everywhere, about 4 kB per second."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp3")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "22050",
         "-c:a", "libmp3lame", "-b:a", "32k", "-map_metadata", "-1", str(tmp)], check=True)
    tmp.rename(dst)


def make_spectrogram(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = decode(src)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    db = np.clip(10 * np.log10(np.maximum(mel, 1e-10)), DB_MIN, DB_MAX)
    dur = len(y) / SR
    fig, ax = plt.subplots(figsize=(8.4, 2.3), dpi=100)
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=DB_MIN, vmax=DB_MAX,
              extent=(0, dur, 0, N_MELS), interpolation="nearest")
    hz = [250, 1000, 2000, 4000, 8000]
    mel_f = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=SR / 2)[1:-1]
    ax.set_yticks([float(np.interp(f, mel_f, np.arange(N_MELS) + 0.5)) for f in hz])
    ax.set_yticklabels(["0.25", "1", "2", "4", "8"])
    ink = "#8a857a"  # mid-tone axis ink, readable on the light and the dark paper
    ax.set_ylabel("kHz", fontsize=9, color=ink)
    ax.set_xlabel("s", fontsize=9, labelpad=1, color=ink)
    ax.tick_params(labelsize=8, length=3, colors=ink)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.98, bottom=0.2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, transparent=True)
    plt.close(fig)


def build_media(data: dict, picks: dict[str, list[dict]], out: Path, all_audio: bool) -> None:
    """audio/<lang>/<id>.mp3 for every test clip (or only the picked ones) and
    spec/<lang>/<id>.png for the picked ones. Removes files that are no longer wanted."""
    keep: set[Path] = set()
    jobs = []
    for lang, d in data.items():
        picked = {p["id"] for p in picks.get(lang, [])}
        for r in d["rows"]:
            src = C.DATA_DIR / lang / r["audio"]
            if all_audio or r["id"] in picked:
                dst = out / "audio" / lang / f"{r['id']}.mp3"
                keep.add(dst)
                jobs.append((src, dst))
            if r["id"] in picked:
                dst = out / "spec" / lang / f"{r['id']}.png"
                keep.add(dst)
                make_spectrogram(src, dst)  # matplotlib is not thread-safe; a few dozen images
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for f in [ex.submit(make_audio, s, d) for s, d in jobs]:
            f.result()
    for sub in ("audio", "spec"):
        if (out / sub).exists():
            for f in (out / sub).rglob("*"):
                if f.is_file() and f not in keep:
                    f.unlink()


# --------------------------------------------------------------------------- cards
def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def card_html(lang: str, row: dict, d: dict, stratum: str, compact: bool = False, level: int = 3) -> str:
    uid = row["id"]
    metric = A.unit(lang)
    sep = " " if lang in C.WER_LANGS else ""
    hl = "en" if lang == "en" else "zh-Hant"
    cid = f"{lang}-{html.escape(uid)}"
    trs, raw = [], []
    for m in d["models"]:
        diff = A.diff_html(lang, row["rtok"], row["htok"][m])
        e = row["err"][m]
        trs.append(f'<tr class="{A.mcls(m)}{" ok" if row["edits"][m] == 0 else ""}"><th scope="row">{A.mlabel(m)}</th>'
                   f'<td class="num err"><span class="eb" style="--e:{min(e, 1.0):.3f}" aria-hidden="true"></span>{fmt_pct(e)}</td>'
                   f'<td class="hyp" lang="{hl}">{diff}</td></tr>')
        raw.append(f'<li><code>{A.short(m)}</code>：{html.escape(row["hyp"][m].strip()) or "（空）"}</li>')
    origin = "語音合成（TTS）" if C.DATASETS[lang]["origin"] == "tts_synthetic" else "Common Voice 22.0"
    audio = f'<audio controls preload="none" src="audio/{lang}/{uid}.mp3" aria-labelledby="h-{cid}"></audio>'
    tbl = (f'<table class="hyps"><thead><tr><th>來源</th><th class="num">{metric}</th><th>文字（正規化後）</th></tr></thead><tbody>'
           f'<tr class="ref"><th scope="row">參考答案</th><td class="num">—</td><td class="hyp" lang="{hl}">'
           f'{sep.join(html.escape(t) for t in row["rtok"])}</td></tr>{"".join(trs)}</tbody></table>')
    synth = "（合成語音）" if C.DATASETS[lang]["origin"] == "tts_synthetic" else ""
    h = f"h{level}"
    head = (f'<header class="clip-head"><{h} id="h-{cid}">{C.DATASETS[lang]["label"]}{synth} · <code>{html.escape(uid)}</code></{h}>'
            f'<span class="tag">{stratum_label(stratum)}</span></header>')
    if compact:
        return (f'<article class="pair compact">{head}{audio}{tbl}'
                f'<p class="meta"><a href="listen.html#{cid}">頻譜圖與原始文字</a></p></article>')
    return (
        f'<article class="pair" id="{cid}">{head}'
        f'<p class="meta clip-meta">{origin} · {row["dur"]:.2f} 秒</p>{audio}'
        f'<a class="spec" href="spec/{lang}/{uid}.png" title="開啟原尺寸頻譜圖"><img src="spec/{lang}/{uid}.png" '
        f'alt="{html.escape(uid)} 的 log-mel 頻譜圖" loading="lazy" decoding="async" width="840" height="230"></a>{tbl}'
        f'<details><summary>正規化前的原始文字</summary><ul><li>參考答案：{html.escape(row["ref"])}</li>{"".join(raw)}</ul></details>'
        f'</article>')


def build(data: dict) -> dict:
    """-> {lang: {"picks", "cards", "digest", "n", "models", "counts"}}"""
    out = {}
    for lang, d in data.items():
        picks = select(lang, d)
        if not picks:
            continue
        by_id = {r["id"]: r for r in d["rows"]}
        cards = [card_html(lang, by_id[p["id"]], d, p["stratum"], level=3) for p in picks]
        digest = []
        for s in DIGEST_STRATA:
            p = next((p for p in picks if p["stratum"] == s), None)
            if p:
                digest.append(card_html(lang, by_id[p["id"]], d, s, compact=True, level=4))
        counts: dict[str, int] = {}
        for p in picks:
            counts[p["stratum"]] = counts.get(p["stratum"], 0) + 1
        out[lang] = {"picks": picks, "cards": cards, "digest": digest, "n": len(d["rows"]),
                     "models": d["models"], "counts": counts}
    return out
