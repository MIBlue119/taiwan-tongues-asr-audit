#!/usr/bin/env python
"""Build member-candidate / non-member samples from the ministry demo datasets.

Non-member candidates: every clip in test.tsv.
Member candidates:     clips from train.tsv, matched to each test clip
  zhtw, hokkien: same speaker (client_id), different sentence, nearest sentence length,
                 then nearest text exposure (number of train clips carrying the same sentence).
  en:            test speakers never appear in train, so match on sentence length and on
                 speakers who have exactly one train clip where possible.
  hakka:         single TTS voice, match on duration_seconds.
Also checks that the current split equals the October 2025 split restricted to surviving clips,
and extracts the selected audio from the WebDataset tars into $MIA_WORK/audio/<lang>/.

Outputs results/samples_<lang>.jsonl and results/splits.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import tarfile

import common as C

K_MATCH = {"zhtw": 1, "hokkien": 2, "en": 3, "hakka": 10}
N_RANDOM_TRAIN = {"zhtw": 600, "hokkien": 300, "en": 300, "hakka": 0}


def split_report(lang, new, old):
    N = {s: {C.clip_id(r["path"]) for r in new[s]} for s in new}
    O = {s: {C.clip_id(r["path"]) for r in old[s]} for s in old}
    rep = {
        "n_new": {s: len(N[s]) for s in N},
        "n_old": {s: len(O[s]) for s in O},
        "new_train_in_old_train": len(N["train"] & O["train"]),
        "new_train_in_old_test": len(N["train"] & O["test"]),
        "new_test_in_old_test": len(N["test"] & O["test"]),
        "new_test_in_old_train": len(N["test"] & O["train"]),
        "new_train_and_test": len(N["train"] & N["test"]),
        "old_train_and_test": len(O["train"] & O["test"]),
    }
    for nm, d in (("new", new), ("old", old)):
        if "client_id" in d["train"][0]:
            tr = {r["client_id"] for r in d["train"]}
            te = {r["client_id"] for r in d["test"]}
            trs = {r["sentence"].strip() for r in d["train"]}
            rep[nm + "_test_speakers"] = len(te)
            rep[nm + "_test_speakers_in_train"] = len(te & tr)
            rep[nm + "_train_speakers"] = len(tr)
            rep[nm + "_test_clips_sentence_in_train"] = sum(r["sentence"].strip() in trs for r in d["test"])
            rep[nm + "_clip_prefixes"] = dict(
                collections.Counter(C.clip_id(r["path"]).rsplit("_", 1)[0] for r in d["train"] + d["test"])
            )
    # how many sentences changed text between the October TSV and the current one
    osent = {C.clip_id(r["path"]): r["sentence"] for s in old for r in old[s]}
    changed = [(c, osent[c], r["sentence"]) for s in new for r in new[s]
               if (c := C.clip_id(r["path"])) in osent and osent[c] != r["sentence"]]
    rep["sentences_changed_old_to_new"] = len(changed)
    rep["sentences_changed_examples"] = changed[:5]
    return rep


def build(lang, new, seed):
    rng = random.Random(seed)
    train, test = new["train"], new["test"]
    expo = collections.Counter(r["sentence"].strip() for r in train)
    has_spk = "client_id" in train[0]
    spk_n = collections.Counter(r["client_id"] for r in train) if has_spk else {}
    by_spk = collections.defaultdict(list)
    if has_spk:
        for r in train:
            by_spk[r["client_id"]].append(r)
    order = list(train)
    rng.shuffle(order)
    used, rows = set(), []

    def row(r, group, pair, how):
        sent = r["sentence"].strip()
        return {
            "id": C.clip_id(r["path"]), "lang": lang, "group": group, "pair": pair, "match": how,
            "sentence": r["sentence"], "n_chars": len(sent),
            # number of train.tsv clips carrying this exact sentence (for a train clip this includes itself)
            "text_exposure": expo.get(sent, 0),
            "speaker": r.get("client_id", "")[:16],
            "speaker_train_clips": spk_n.get(r.get("client_id", ""), 0) if has_spk else None,
            "locale": r.get("locale"), "duration_tsv": float(r["duration_seconds"]) if "duration_seconds" in r else None,
        }

    for i, t in enumerate(test):
        ts = t["sentence"].strip()
        rows.append(row(t, "test", i, "-"))
        if lang == "hakka":
            d = float(t["duration_seconds"])
            cands = sorted((r for r in order if r["path"] not in used),
                           key=lambda r: abs(float(r["duration_seconds"]) - d))
            how = "duration"
        elif lang == "en" or t["client_id"] not in by_spk:
            pool = [r for r in order if r["path"] not in used and abs(len(r["sentence"].strip()) - len(ts)) <= 2]
            cands = sorted(pool, key=lambda r: (spk_n[r["client_id"]] != 1, abs(len(r["sentence"].strip()) - len(ts))))
            how = "length"
        else:
            pool = [r for r in by_spk[t["client_id"]] if r["path"] not in used and r["sentence"].strip() != ts]
            rng.shuffle(pool)
            cands = sorted(pool, key=lambda r: (abs(len(r["sentence"].strip()) - len(ts)),
                                                abs(expo[r["sentence"].strip()] - max(expo.get(ts, 0), 1))))
            how = "speaker+length"
        for m in cands[: K_MATCH[lang]]:
            used.add(m["path"])
            rows.append(row(m, "train", i, how))
    extra = [r for r in order if r["path"] not in used][: N_RANDOM_TRAIN[lang]]
    rows += [row(r, "train_random", -1, "random") for r in extra]
    return rows


def extract(lang, snap, rows, out_dir):
    want = {r["id"] for r in rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in out_dir.iterdir()}
    todo = want - have
    for tar in sorted(snap.glob("t*/*.tar")):
        if not todo:
            break
        with tarfile.open(tar) as tf:
            pending = {}
            for m in tf:
                if not m.isfile():
                    continue
                stem, ext = m.name.rsplit(".", 1)
                if ext == "json":
                    meta = json.load(tf.extractfile(m))
                    cid = C.clip_id(meta.get("path") or meta["audio_relpath"])
                    if cid in todo and stem in pending:
                        aext, data = pending.pop(stem)
                        (out_dir / f"{cid}.{aext}").write_bytes(data)
                        todo.discard(cid)
                    pending.pop(stem, None)
                elif ext in ("mp3", "wav"):
                    # audio precedes its json inside each sample; keep it until the json names the clip
                    pending = {stem: (ext, tf.extractfile(m).read())}
        print(lang, tar.name, "remaining", len(todo), flush=True)
    return sorted(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=C.LANGS)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--no-extract", action="store_true")
    a = ap.parse_args()
    rep_path = C.RESULTS / "splits.json"
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    for lang in a.langs:
        snap = C.snapshot(lang, C.NEW_REV[lang], ["*.tsv", "train/*.tar", "test/*.tar"])
        old = C.snapshot(lang, C.OLD_REV[lang], ["*.tsv"])
        new_t = {s: C.read_tsv(snap / f"{s}.tsv", quoted=True) for s in ("train", "test")}
        old_t = {s: C.read_tsv(old / f"{s}.tsv") for s in ("train", "test")}
        report[lang] = split_report(lang, new_t, old_t)
        report[lang]["new_revision"] = snap.name
        report[lang]["old_revision"] = old.name
        rows = build(lang, new_t, a.seed)
        def unq(x):  # a few October rows are CSV-quoted inside an otherwise unquoted file
            return x[1:-1].replace('""', '"') if len(x) > 1 and x[0] == x[-1] == '"' else x
        osent = {C.clip_id(r["path"]): unq(r["sentence"]) for s in old_t for r in old_t[s]}
        for r in rows:  # the transcript as it stood in the October 2025 TSV
            r["sentence_old"] = osent.get(r["id"], r["sentence"])
        C.write_jsonl(C.RESULTS / f"samples_{lang}.jsonl", rows)
        cnt = collections.Counter(r["group"] for r in rows)
        report[lang]["sample_counts"] = dict(cnt)
        print(lang, dict(cnt), flush=True)
        if not a.no_extract:
            missing = extract(lang, snap, rows, C.WORK / "audio" / lang)
            report[lang]["audio_missing"] = missing
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
