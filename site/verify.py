#!/usr/bin/env python
"""Check a built site in headless Chromium (needs: pip install playwright && playwright install chromium).

    python site/verify.py site/dist [--results eval/results] [--shots DIR] [--url https://...]

Serves the directory locally (or uses --url) and checks, on desktop and phone widths:
  * no failed requests or console errors, every <img> decoded, every <audio> reaches loadedmetadata
  * the headline benchmark table equals summary.json (every CER/WER cell and CI)
  * the page does not scroll sideways at 375 px
Exits non-zero on any failure. Full-page screenshots go to --shots.
"""
from __future__ import annotations

import argparse
import os
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["index.html", "benchmark.html", "listen.html", "explorer.html", "reproduce.html"]
MODELS = ["whisper-large-v2", "taiwan-tongues-v1.0", "breeze-asr-26", "breeze-asr-25"]
LANGS = ["zhtw", "hokkien", "hakka", "en"]


def expected_cells(summary: dict) -> dict[str, list[str]]:
    res = summary["results"].get("test/common", {})
    langs = [l for l in LANGS if any(l in res[m] for m in res)]
    cols = [(l, "common") for l in langs if l != "en"] + [(l, k) for l in langs if l == "en" for k in ("wer", "common")]
    out = {}
    for m in MODELS:
        if m not in res:
            continue
        row = []
        for l, k in cols:
            s = res[m].get(l, {}).get(k)
            row.append("–" if not s else f"{100 * s['cer']:.2f} [{100 * s['ci95'][0]:.2f}, {100 * s['ci95'][1]:.2f}]")
        out[m] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dist", type=Path)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "eval" / "results")
    ap.add_argument("--shots", type=Path, default=None)
    ap.add_argument("--url", default=None, help="check a deployed site instead of serving dist locally")
    a = ap.parse_args()

    base = a.url
    if not base:
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        handler = functools.partial(Quiet, directory=str(a.dist))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
    base = base.rstrip("/")
    sp = a.results / "summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    fails: list[str] = []

    with sync_playwright() as pw:
        exe = os.environ.get("VERIFY_CHROME")  # e.g. /usr/bin/google-chrome when playwright's own build is absent
        browser = pw.chromium.launch(executable_path=exe) if exe else pw.chromium.launch()
        for name, vp in (("desktop", {"width": 1280, "height": 900}), ("phone", {"width": 375, "height": 800})):
            ctx = browser.new_context(viewport=vp, device_scale_factor=1)
            for page_name in PAGES:
                page = ctx.new_page()
                errors: list[str] = []
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                # Chromium aborts the rest of a media download once it has the metadata; that is not a failure.
                page.on("requestfailed", lambda r: None if r.failure == "net::ERR_ABORTED" and r.resource_type == "media"
                        else errors.append(f"request failed: {r.url} {r.failure}"))
                page.on("response", lambda r: errors.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None)
                page.goto(f"{base}/{page_name}", wait_until="load")
                # trigger lazy images, then wait for all of them
                page.evaluate("""async () => {
                    document.querySelectorAll('img').forEach(i => i.loading = 'eager');
                    await Promise.all([...document.images].map(i => i.decode().catch(() => {})));
                }""")
                imgs = page.evaluate("[...document.images].map(i => [i.currentSrc, i.naturalWidth])")
                bad = [s for s, w in imgs if not w]
                if bad:
                    fails.append(f"{name}/{page_name}: {len(bad)} images failed, e.g. {bad[0]}")
                audio = page.evaluate("""async () => {
                    const els = [...document.querySelectorAll('audio')];
                    return await Promise.all(els.map(a => new Promise(res => {
                        const done = ok => res([a.currentSrc || a.src, ok, a.duration]);
                        a.addEventListener('loadedmetadata', () => done(true), {once: true});
                        a.addEventListener('error', () => done(false), {once: true});
                        setTimeout(() => done(false), 15000);
                        a.preload = 'metadata'; a.load();
                    })));
                }""")
                bad = [s for s, ok, d in audio if not ok or not d or d <= 0]
                if bad:
                    fails.append(f"{name}/{page_name}: {len(bad)} audio failed, e.g. {bad[0]}")
                overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                if overflow > 1:
                    fails.append(f"{name}/{page_name}: page scrolls sideways by {overflow}px")
                if errors:
                    fails.append(f"{name}/{page_name}: {errors[:3]}")
                if page_name == "index.html" and summary and name == "desktop":
                    exp = expected_cells(summary)
                    got = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('#bench-main tr[data-model]')]
                        .map(tr => [tr.dataset.model, [...tr.querySelectorAll('td')].map(td => td.innerText.replace(/\\s+/g, ' ').trim())]))""")
                    if got != exp:
                        fails.append(f"benchmark table differs from summary.json:\n  page {got}\n  json {exp}")
                    else:
                        print(f"benchmark table == summary.json ({sum(len(v) for v in exp.values())} cells, {len(exp)} models)")
                print(f"{name:8s} {page_name:16s} images {len(imgs):3d}  audio {len(audio):3d}  overflow {overflow}px  errors {len(errors)}")
                if a.shots:
                    a.shots.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(a.shots / f"{name}-{page_name}.png"), full_page=True)
                page.close()
            ctx.close()
        browser.close()
    for f in fails:
        print("FAIL", f)
    print("OK" if not fails else f"{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
