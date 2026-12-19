#!/usr/bin/env python
"""Download datasets + models at pinned revisions and prepare them for evaluation.

  python download.py data      # test.tsv/train.tsv + test tars -> manifests
  python download.py trainsample   # fixed-seed sample of N clips from each train split
  python download.py models    # fetch models, convert HF checkpoints to CTranslate2 float16
  python download.py all

Datasets are WebDataset tars whose members are  <stem>.{mp3|wav}, <stem>.txt, <stem>.json.
Only audio members are written to disk; archives are treated as untrusted (member
names are sanitised, nothing is executed).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import tarfile
from pathlib import Path

import common as C

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a"}


def _hub():
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    return hf_hub_download, list_repo_files, snapshot_download


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def unquote(field: str) -> str:
    """The TSVs are read without quote handling (sentences may contain a lone '"').
    A few English rows are CSV-quoted ("He said ""hi"".") - undo exactly that form."""
    if len(field) >= 2 and field.startswith('"') and field.endswith('"') and '""' in field:
        return field[1:-1].replace('""', '"')
    return field


def utt_id(tsv_path_field: str) -> str:
    return Path(tsv_path_field).stem


def fetch_tsvs(lang: str) -> dict[str, Path]:
    hf_hub_download, _, _ = _hub()
    ds = C.DATASETS[lang]
    out = {}
    d = C.DATA_DIR / lang
    d.mkdir(parents=True, exist_ok=True)
    for split in ("test", "train"):
        p = hf_hub_download(ds["repo"], f"{split}.tsv", repo_type="dataset", revision=ds["revision"])
        dst = d / f"{split}.tsv"
        if not dst.exists():
            shutil.copyfile(p, dst)
        out[split] = dst
    return out


def split_tars(lang: str, split: str) -> list[str]:
    hf_hub_download, list_repo_files, _ = _hub()
    ds = C.DATASETS[lang]
    files = sorted(
        f for f in list_repo_files(ds["repo"], repo_type="dataset", revision=ds["revision"])
        if f.startswith(f"{split}/") and f.endswith(".tar")
    )
    return [
        hf_hub_download(ds["repo"], f, repo_type="dataset", revision=ds["revision"]) for f in files
    ]


def iter_samples(tar_path: str):
    """Yield (stem, meta_dict, audio_ext, audio_bytes) from a WebDataset tar."""
    cur_stem, cur = None, {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name  # drop any directory component
            stem, ext = Path(name).stem, Path(name).suffix.lower()
            if stem != cur_stem:
                if cur_stem is not None and "audio" in cur:
                    yield cur_stem, cur.get("json", {}), cur["ext"], cur["audio"], cur.get("txt")
                cur_stem, cur = stem, {}
            data = tf.extractfile(m).read()
            if ext == ".json":
                cur["json"] = json.loads(data.decode("utf-8"))
            elif ext == ".txt":
                cur["txt"] = data.decode("utf-8").strip()
            elif ext in AUDIO_EXT:
                cur["audio"], cur["ext"] = data, ext
        if cur_stem is not None and "audio" in cur:
            yield cur_stem, cur.get("json", {}), cur["ext"], cur["audio"], cur.get("txt")


def sample_key(meta: dict) -> str:
    """Key that links a tar sample to its TSV row (TSV 'path' stem)."""
    for k in ("path", "audio_relpath"):
        if meta.get(k):
            return utt_id(meta[k])
    raise KeyError(f"no path field in sample metadata: {sorted(meta)}")


def build_manifest(lang: str, split: str, out_split: str, wanted: set[str] | None) -> None:
    tsv = {utt_id(r["path"]): r for r in read_tsv(C.DATA_DIR / lang / f"{split}.tsv")}
    clip_dir = C.DATA_DIR / lang / out_split
    clip_dir.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for tar in split_tars(lang, split):
        for stem, meta, ext, audio, txt in iter_samples(tar):
            key = sample_key(meta)
            if wanted is not None and key not in wanted:
                continue
            if key not in tsv:
                print(f"[warn] {lang}/{split}: {key} in tar but not in tsv", file=sys.stderr)
                continue
            if key in seen:
                print(f"[warn] {lang}/{split}: duplicate {key}", file=sys.stderr)
                continue
            seen.add(key)
            row = tsv[key]
            ref = unquote(row["sentence"])
            if txt is not None and txt != ref.strip():
                print(f"[warn] {lang}/{split}: {key} txt != tsv sentence", file=sys.stderr)
            dst = clip_dir / f"{key}{ext}"
            if not dst.exists():
                dst.write_bytes(audio)
            rows.append({
                "id": key,
                "lang": lang,
                "split": out_split,
                "audio": f"{out_split}/{key}{ext}",
                "ref": ref,
                "origin": C.DATASETS[lang]["origin"],
                "client_id": row.get("client_id", ""),
                "sentence_id": row.get("sentence_id", ""),
                "locale": row.get("locale", ""),
                "tar_member": stem,
            })
    missing = (set(tsv) if wanted is None else wanted) - seen
    if missing:
        print(f"[warn] {lang}/{split}: {len(missing)} tsv rows without audio", file=sys.stderr)
    rows.sort(key=lambda r: r["id"])
    with open(C.manifest_path(lang, out_split), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{lang}/{out_split}: {len(rows)} utterances -> {C.manifest_path(lang, out_split)}")


def cmd_data(langs):
    for lang in langs:
        fetch_tsvs(lang)
        build_manifest(lang, "test", "test", None)


def cmd_trainsample(langs, n):
    ids_dir = C.RESULTS_DIR / "sampled_ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        fetch_tsvs(lang)
        ids_file = ids_dir / f"{lang}.trainsample.txt"
        if ids_file.exists():  # the committed ID list is authoritative
            ids = ids_file.read_text(encoding="utf-8").split()
        else:
            all_ids = sorted({utt_id(r["path"]) for r in read_tsv(C.DATA_DIR / lang / "train.tsv")})
            ids = sorted(random.Random(C.SEED).sample(all_ids, min(n, len(all_ids))))
            ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
        build_manifest(lang, "train", "trainsample", set(ids))


def cmd_models(keys):
    _, _, snapshot_download = _hub()
    C.CT2_DIR.mkdir(parents=True, exist_ok=True)
    for key in keys:
        m = C.MODELS[key]
        out = C.model_dir(key)
        if (out / "model.bin").exists():
            print(f"{key}: already prepared at {out}")
            continue
        snap = Path(snapshot_download(
            m["repo"], revision=m["revision"], allow_patterns=m["allow"] + C.COMMON_ALLOW,
        ))
        if m["kind"] == "ct2":
            out.mkdir(parents=True, exist_ok=True)
            for f in snap.iterdir():
                if f.suffix in {".bin", ".json"}:
                    dst = out / f.name
                    if not dst.exists():
                        dst.symlink_to(f.resolve())
            print(f"{key}: linked CTranslate2 model -> {out}")
            continue
        # transformers checkpoint -> CTranslate2 float16 (same format as the ministry model)
        from ctranslate2.converters import TransformersConverter
        from transformers import WhisperTokenizerFast

        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        TransformersConverter(str(snap), copy_files=["preprocessor_config.json"]).convert(
            str(tmp), quantization="float16"
        )
        if (snap / "tokenizer.json").exists():
            shutil.copyfile(snap / "tokenizer.json", tmp / "tokenizer.json")
        else:  # repo ships only the slow tokenizer files; build tokenizer.json from them
            WhisperTokenizerFast.from_pretrained(str(snap)).backend_tokenizer.save(
                str(tmp / "tokenizer.json")
            )
        tmp.rename(out)
        print(f"{key}: converted to CTranslate2 float16 -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "trainsample", "models", "all"])
    ap.add_argument("--langs", nargs="+", default=C.LANGS, choices=C.LANGS)
    ap.add_argument("--models", nargs="+", default=C.MODEL_KEYS, choices=C.ALL_MODEL_KEYS)
    ap.add_argument("--train-sample-n", type=int, default=1000)
    a = ap.parse_args()
    if a.what in ("data", "all"):
        cmd_data(a.langs)
    if a.what in ("trainsample", "all"):
        cmd_trainsample(a.langs, a.train_sample_n)
    if a.what in ("models", "all"):
        cmd_models(a.models)


if __name__ == "__main__":
    main()
