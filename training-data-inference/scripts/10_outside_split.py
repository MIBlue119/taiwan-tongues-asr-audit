#!/usr/bin/env python
"""Non-members from OUTSIDE the ministry dataset.

The train-vs-test comparison cannot see a model that was trained on train AND test. The
ministry Mandarin/Taiwanese demo sets are exactly Common Voice 22.0 "validated" (see
results/splits.json and results/cv22_relation.json). Common Voice also ships an "other" split:
clips that have not collected two validation votes yet. They are in neither ministry split,
but come from the same volunteers, the same website and the same sentence pool.

  non-member group ("test")  : CV22 "other" clips with votes (up=1, down=0), whose speaker
                               also has clips in the ministry train split
  member candidates ("train"): ministry train clips, same speaker, nearest sentence length

Confound: "other" clips are one vote short of validated, so a few more of them are misread.
That shows up as a train-vs-other gap under ANY model; the reference model (large-v2) and the
negative-control pair (large-v3 minus large-v2) measure it.

Inputs: CV22 TSVs and "other" tars fetched from the ungated mirror fsicoli/common_voice_22_0
into $MIA_WORK/ext (commands in TRAINING_DATA.md).
Outputs: results/samples_<lang>_other.jsonl, results/cv22_relation.json, audio in $MIA_WORK/audio/<lang>/.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import random
import tarfile

import common as C

CV = {"zhtw": "zh-TW", "hokkien": "nan-tw"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs=2, default=[800, 500], help="non-members for zhtw, hokkien")
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()
    b = importlib.import_module("01_build_samples")
    relation = {}
    for lang, n_want in zip(("zhtw", "hokkien"), a.n):
        rng = random.Random(a.seed)
        cvd = C.WORK / "ext" / "cv22" / CV[lang]
        snap = C.snapshot(lang, C.NEW_REV[lang], ["*.tsv", "train/*.tar"])
        old = C.snapshot(lang, C.OLD_REV[lang], ["*.tsv"])
        train = C.read_tsv(snap / "train.tsv", quoted=True)
        test = C.read_tsv(snap / "test.tsv", quoted=True)
        tr_ids = {C.clip_id(r["path"]) for r in train}
        te_ids = {C.clip_id(r["path"]) for r in test}
        o_tr = {C.clip_id(r["path"]) for r in C.read_tsv(old / "train.tsv")}
        o_te = {C.clip_id(r["path"]) for r in C.read_tsv(old / "test.tsv")}
        rel = {}
        for split in ("train", "dev", "test", "validated", "other", "invalidated"):
            ids = {C.clip_id(r["path"]) for r in C.read_tsv(cvd / f"{split}.tsv")}
            rel[split] = {"n": len(ids), "in_ministry_train": len(ids & tr_ids), "in_ministry_test": len(ids & te_ids),
                          "in_october_train": len(ids & o_tr), "in_october_test": len(ids & o_te)}
        relation[lang] = rel

        # which "other" clips are physically in the tar we fetched
        tar_path = sorted((C.WORK / "ext" / "cv22_audio").glob(f"{CV[lang]}_other_*.tar"))
        in_tar = {}
        for tp in tar_path:
            with tarfile.open(tp) as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith(".mp3"):
                        in_tar[C.clip_id(m.name)] = (tp, m.name)
        other = [r for r in C.read_tsv(cvd / "other.tsv")
                 if r["up_votes"] == "1" and r["down_votes"] == "0" and C.clip_id(r["path"]) in in_tar]
        expo = collections.Counter(r["sentence"].strip() for r in train)
        # keep the two designs disjoint: clips already used by 01_build_samples.py are not reused
        taken = {r["id"] for r in C.read_jsonl(C.RESULTS / f"samples_{lang}.jsonl")}
        by_spk = collections.defaultdict(list)
        for r in train:
            if C.clip_id(r["path"]) not in taken:
                by_spk[r["client_id"]].append(r)
        other = [r for r in other if r["client_id"] in by_spk]
        rng.shuffle(other)
        # cap clips per speaker so a few prolific volunteers do not dominate
        per = collections.Counter()
        rows, used, i = [], set(), 0
        for o in other:
            if i >= n_want:
                break
            if per[o["client_id"]] >= 15:
                continue
            os_ = o["sentence"].strip()
            pool = [r for r in by_spk[o["client_id"]] if r["path"] not in used and r["sentence"].strip() != os_]
            if not pool:
                continue
            rng.shuffle(pool)
            m = min(pool, key=lambda r: (abs(len(r["sentence"].strip()) - len(os_)),
                                         abs(expo[r["sentence"].strip()] - max(expo.get(os_, 0), 1))))
            used.add(m["path"])
            per[o["client_id"]] += 1
            for r, g in ((o, "test"), (m, "train")):
                s = r["sentence"].strip()
                rows.append({"id": C.clip_id(r["path"]), "lang": lang, "group": g, "pair": i, "match": "speaker+length",
                             "sentence": r["sentence"], "n_chars": len(s), "text_exposure": expo.get(s, 0),
                             "speaker": r["client_id"][:16], "cv_split": "other" if g == "test" else "validated"})
            i += 1
        C.write_jsonl(C.RESULTS / f"samples_{lang}_other.jsonl", rows)
        out_dir = C.WORK / "audio" / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        need = {r["id"] for r in rows if r["group"] == "test"}
        for tp in tar_path:
            with tarfile.open(tp) as tf:
                for m in tf:
                    cid = C.clip_id(m.name)
                    if m.isfile() and cid in need and not (out_dir / f"{cid}.mp3").exists():
                        (out_dir / f"{cid}.mp3").write_bytes(tf.extractfile(m).read())
        missing = b.extract(lang, snap, [r for r in rows if r["group"] == "train"], out_dir)
        relation[lang]["other_design"] = {"pairs": i, "speakers": len(per), "other_clips_in_fetched_tar": len(in_tar),
                                          "missing_train_audio": len(missing),
                                          "test_sentence_in_ministry_train": sum(r["text_exposure"] > 0 for r in rows if r["group"] == "test")}
        print(lang, relation[lang]["other_design"], flush=True)
    (C.RESULTS / "cv22_relation.json").write_text(json.dumps(relation, indent=1))


if __name__ == "__main__":
    main()
