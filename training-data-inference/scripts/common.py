"""Shared helpers. All machine-specific paths come from the environment.

MIA_WORK  scratch directory (audio extracted from tars, checkpoints, logs)
HF_HOME   Hugging Face cache (models and dataset snapshots)
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("MIA_RESULTS", ROOT / "results"))
WORK = Path(os.environ.get("MIA_WORK", ROOT / "work"))

LANGS = ["zhtw", "hokkien", "hakka", "en"]
DATASET_REPO = "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-{lang}-sample"
# Current revision (re-uploaded 2026-12-06) and the last revision of the original October 2025 upload.
NEW_REV = {
    "zhtw": "ae716234c7188e2b87431b7c1a8a18036819b334",
    "hokkien": "bd6f66281acd082d26cd5e40f8d6289e2adf40d1",
    "hakka": "dc02f48233f7067951557f2ac4e192f8b176f247",
    "en": "c4419abb693bc73f376853e1b407dc51e8b60304",
}
OLD_REV = {
    "zhtw": "ff0e8047bdce71c881c6d26eec7b2bbab6381ac1",
    "hokkien": "ffcc36b9afe31ec50f7742c0c4c614f1a5b40151",
    "hakka": "f0bf7332be464f875664b818386c2c30c145d21f",
    "en": "deb015ad6c9e5600d360d5918ff2f622a758137b",
}

MODELS = {
    "ministry": "adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v1.0",
    "large-v2": "openai/whisper-large-v2",
    "large-v3": "openai/whisper-large-v3",
    "breeze25": "MediaTek-Research/Breeze-ASR-25",
}


def snapshot(lang: str, revision: str | None, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            DATASET_REPO.format(lang=lang),
            repo_type="dataset",
            revision=revision,
            allow_patterns=patterns,
        )
    )


def read_tsv(path: Path, quoted: bool = False) -> list[dict]:
    """The October 2025 TSVs are unquoted (Common Voice style); the December 2026 re-upload
    is CSV-quoted (fields containing a double quote are wrapped), so it needs quoted=True."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL if quoted else csv.QUOTE_NONE))


def clip_id(path: str) -> str:
    """'clips\\common_voice_zh-TW_1.mp3' -> 'common_voice_zh-TW_1'."""
    return re.split(r"[\\/]", path)[-1].rsplit(".", 1)[0]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    out = []
    with op(path, "rt", encoding="utf-8") as f:
        try:
            for x in f:
                if x.strip():
                    out.append(json.loads(x))
        except EOFError:  # a .gz that another process is still appending to
            pass
    return out


def cap_gpu() -> None:
    """Optional hard cap on this process's GPU memory (shared GPU): MIA_GPU_FRAC=0.17 is ~4 GB of 24 GB."""
    frac = os.environ.get("MIA_GPU_FRAC")
    if frac:
        import torch

        torch.cuda.set_per_process_memory_fraction(float(frac))
