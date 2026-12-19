#!/usr/bin/env python3
"""相似度量測：比對 Taiwan-Tongues-ASR-CE 檔案與候選上游檔案。

用法:
  python3 -I similarity.py file  <target.py> <upstream.py> [...]
  python3 -I similarity.py tokens <target.py> <upstream.py> [...]   (token 級，不受排版影響)
  python3 -I similarity.py githist <target.py> <upstream_git_repo> [path-glob-substring]

指標:
  ratio        difflib.SequenceMatcher(以「去頭尾空白後的非空行」為單位).ratio()
  tgt_in_up    target 的非空、非瑣碎行(長度>=8)中，有多少比例逐字出現在 upstream
  up_in_tgt    upstream 的非空、非瑣碎行中，有多少比例逐字出現在 target
只讀取檔案內容，不執行任何被比對的程式。
"""
import difflib, subprocess, sys

def norm(text):
    return [l.strip() for l in text.splitlines() if l.strip()]

def measure(t, u):
    a, b = norm(t), norm(u)
    ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    sa = [l for l in a if len(l) >= 8]; sb = [l for l in b if len(l) >= 8]
    setb, seta = set(sb), set(sa)
    tin = sum(1 for l in sa if l in setb) / max(1, len(sa))
    uin = sum(1 for l in sb if l in seta) / max(1, len(sb))
    return ratio, tin, uin, len(a), len(b)

def tok_ratio(t, u):
    """格式無關(排版/換行/縮排)的 token 級相似度；去除註解行以外不做其他處理。"""
    import re
    ta, tb = re.findall(r"\w+|[^\w\s]", t), re.findall(r"\w+|[^\w\s]", u)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return sm.ratio(), matched / max(1, len(ta)), matched / max(1, len(tb)), len(ta), len(tb)

def fmt(name, m):
    return f"{name}\tratio={m[0]:.3f}\ttgt_in_up={m[1]:.3f}\tup_in_tgt={m[2]:.3f}\ttgt_lines={m[3]}\tup_lines={m[4]}"

def main():
    mode = sys.argv[1]
    tgt = open(sys.argv[2], encoding="utf-8", errors="replace").read()
    if mode == "file":
        for p in sys.argv[3:]:
            print(fmt(p, measure(tgt, open(p, encoding="utf-8", errors="replace").read())))
    elif mode == "tokens":
        for p in sys.argv[3:]:
            r = tok_ratio(tgt, open(p, encoding="utf-8", errors="replace").read())
            print(f"{p}\ttoken_ratio={r[0]:.3f}\ttgt_tokens_matched={r[1]:.3f}\tup_tokens_matched={r[2]:.3f}\ttgt_tokens={r[3]}\tup_tokens={r[4]}")
    elif mode == "githist":
        repo = sys.argv[3]; sub = sys.argv[4] if len(sys.argv) > 4 else ".py"
        out = subprocess.run(["git", "-C", repo, "rev-list", "--all", "--objects"],
                             capture_output=True, text=True).stdout
        seen, res = set(), []
        for line in out.splitlines():
            parts = line.split(" ", 1)
            if len(parts) < 2 or sub not in parts[1] or parts[0] in seen:
                continue
            seen.add(parts[0])
            typ = subprocess.run(["git", "-C", repo, "cat-file", "-t", parts[0]], capture_output=True, text=True).stdout.strip()
            if typ != "blob":
                continue
            blob = subprocess.run(["git", "-C", repo, "cat-file", "-p", parts[0]], capture_output=True).stdout.decode("utf-8", "replace")
            res.append((measure(tgt, blob), parts[0][:10], parts[1]))
        res.sort(reverse=True)
        for m, h, p in res[:3]:
            print(fmt(f"blob {h} {p}", m))

if __name__ == "__main__":
    main()
