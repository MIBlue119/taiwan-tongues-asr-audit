#!/usr/bin/env python3
"""Dump public HF repo metadata: card data, LFS sha256 of every file, commit history, the file tree at
every commit (to detect files that were added and later removed) and branches/tags.

Usage: python 00_repo_metadata.py REPO [REPO ...] [--outdir results]
"""
import argparse, json, os, urllib.request

UA = {"User-Agent": "lineage-audit-script"}

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.load(r)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("repos", nargs="+"); ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    for repo in a.repos:
        api = "https://huggingface.co/api/models/" + repo
        info = get(api + "?blobs=true")
        commits = get(api + "/commits/main")
        out = dict(repo=repo, createdAt=info.get("createdAt"), lastModified=info.get("lastModified"), sha=info.get("sha"),
                   gated=info.get("gated"), cardData=info.get("cardData"), tags=info.get("tags"),
                   files=[dict(path=s["rfilename"], size=s.get("size"), lfs_sha256=(s.get("lfs") or {}).get("sha256"),
                               blob_id=s.get("blobId")) for s in info.get("siblings", [])],
                   refs=get(api + "/refs"),
                   commits=[dict(id=c["id"], date=c["date"], title=c["title"],
                                 authors=[x.get("user") for x in c.get("authors", [])],
                                 tree=[dict(path=t["path"], size=t.get("size"), lfs_sha256=(t.get("lfs") or {}).get("oid"))
                                       for t in get(f"{api}/tree/{c['id']}?recursive=true")]) for c in commits])
        fn = os.path.join(a.outdir, "repo_metadata__" + repo.replace("/", "__") + ".json")
        json.dump(out, open(fn, "w"), ensure_ascii=False, indent=1)
        paths = sorted({t["path"] for c in out["commits"] for t in c["tree"]})
        print(repo, "commits:", len(commits), "distinct paths ever present:", paths)

if __name__ == "__main__":
    main()
