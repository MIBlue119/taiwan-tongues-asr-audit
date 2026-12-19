# Handover notes for `site/`

State at handover (2026-12-19 23:45 +0800): `site/dist` is built and deployed to
<https://taiwan-tongues-asr-audit.pages.dev/> (Pages project `taiwan-tongues-asr-audit`,
production branch `main`). The benchmark on the live site is interim.

## Paths and environment

- Site venv (Python 3.11, packages from `site/requirements.txt`): `$AUDIT_WORK/work/site/venv`.
- `EVAL_DATA_DIR=$AUDIT_WORK/data` must be set for every build. Without it the
  manifests are not found and the gallery, explorer and per-utterance analysis come out empty.
- `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out of `eval/` (build imports `eval/common.py`,
  `eval/textnorm.py`).
- Scratch: `$AUDIT_WORK/work/site/` (`prov/`, `dist-dev/`, `shots/`, `tools/shot.py`).
  `/home` is 96% full.
- Needs `ffmpeg` and `pdftoppm` on PATH.

## Interim scoring (why `--results` pointed at the scratch dir)

`eval/results/summary.json` and `eval/EVAL.md` did not exist at handover, so the live build used
a provisional summary written outside the repo by the eval's own scorer:

    W=$AUDIT_WORK/work/site
    # $W/prov/hyp is a symlink to eval/results/hyp; leakage.json was copied in by hand
    cd eval && EVAL_RESULTS_DIR=$W/prov EVAL_DATA_DIR=$AUDIT_WORK/data \
        PYTHONDONTWRITEBYTECODE=1 $W/venv/bin/python score.py > $W/prov/score.log
    cd ../site && EVAL_DATA_DIR=$AUDIT_WORK/data PYTHONDONTWRITEBYTECODE=1 \
        $W/venv/bin/python build.py --results $W/prov          # writes site/dist

Once the eval is final, drop `--results` (default is `eval/results`). `score.py` and
`analysis.load()` both skip hypothesis files that are shorter than the manifest, so unfinished
runs are never scored; they are listed in the 「部分結果尚未跑完」 note instead.

## Build behaviour worth knowing

- `build.py` flags: `--results`, `--out` (default `site/dist`), `--no-media` (skip audio,
  spectrograms and letter images; fast text-only rebuild), `--gallery-audio-only` (no audio for
  explorer rows).
- The 「期中結果」 banner shows whenever `eval/EVAL.md` is absent and a summary exists. It
  disappears by itself once that file exists.
- Optional sections render only when both the source report and `content/sec_<name>.md` exist,
  otherwise a 「分析進行中」 block: `benchmark_reading` (needs `eval/EVAL.md` and
  `content/sec_benchmark_reading.md`, not written), `training_data` (needs
  `training-data-inference/TRAINING_DATA.md` and `content/sec_training_data.md`, not written),
  `script_vs_model` (written).
- Placeholders are `{{name}}` in `content/*.md`, substituted after Markdown conversion.
- `analysis.stats_table` asserts that its language-switch count equals `n_lang_switch` in
  `summary.json`. If the eval changes `textnorm.is_language_switch`, re-score before building or
  the build stops on that assert.
- Media files are cached by name in the output dir. After changing audio or spectrogram
  parameters, delete `dist/audio` and `dist/spec` or nothing is regenerated.
- Gallery selection (`gallery.py`): seed `20261219-<lang>`, three selection models; Breeze-ASR-25
  is displayed but never affects selection. Picks are written to `dist/gallery.json`.
- Explorer data format (`data/<lang>.json`, read by `static/explorer.js`): row =
  `[id, duration, ref, ref_normalised, n_ref_units, [[edits, diff_html, raw_hyp] per model]]`;
  diff tags are `<b>` substituted, `<i>` inserted, `<s>` deleted.
- Lineage tables come from `forensics/results/summary_pairs.csv`; spending from
  `site/data/speech_contracts.csv` (export of the survey site, 24 rows, NT$287,695,504).
- Letter: only `research/ADI_REPLY_1150020664_redacted.pdf` is used. Do not type the redacted
  details anywhere, including alt text.
- Privacy: no author name, email or byline on the site. The only personal-looking string in
  `dist` is the survey site hostname, which the coordinator asked to cite.

## Verify

    cd $AUDIT_WORK/work/site
    VERIFY_CHROME=/usr/bin/google-chrome python3 <repo>/site/verify.py <repo>/site/dist \
        --results prov --shots shots            # add --url https://taiwan-tongues-asr-audit.pages.dev for live

Run it with the system `python3` (playwright lives there, not in the site venv). It checks five
pages at 1280 and 375 px: console/HTTP errors, images, audio metadata, sideways scroll, and
`#bench-main` cells against `summary.json` (keep that table id and `tr[data-model]` rows, or
update `verify.py`). `tools/shot.py <dist> <outprefix> <page> <width> 'selector@height'...`
takes section screenshots. Port 8765 was unusable on this machine during testing.

## Deploy

    cd site && wrangler pages deploy dist --project-name taiwan-tongues-asr-audit \
        --branch main --commit-dirty=true --commit-message "site build"

Pages serves `/explorer.html` as a 308 to `/explorer`; links still work.

## Open items

- `content/reproduce.md` does not mention the explorer page or the interim scoring step.
- No `.gitignore` for `site/dist` (42 MB, 2,000 files); a running autopush script does
  `git add -A` every 10 minutes.
- `design/DESIGN_REVIEW.md`: P0 text and accessibility fixes were applied; the Codex components
  under `design/components/` were not embedded (their numbers are not regenerated from repo data).
- Wide tables on the benchmark page scroll horizontally inside the 960 px column.

## Redesign (2026-12-20)
- Styles: `static/style.css` (tokens at top; see `DESIGN_NOTES.md`). `static/site.js` adds table-scroll labelling,
  the TOC active-section marker and one-audio-at-a-time. Charts are inline SVG built by `charts.py` from data
  (no fixed positions), so re-running `build.py` after the eval finishes redraws them.
- Spectrograms now render with a transparent background; delete `dist/spec` once to regenerate after upgrading.

## Final-data refresh (2026-12-20)

- Built from the final `eval/results` (EVAL.md present, so no interim banner/label; all 48 hyp files complete, so no partial notice). Gallery picks are identical to the interim build (selection uses the three main models only).
- New `findings.py` reads every number for §2.1–2.6 (`content/sec_benchmark_reading.md`) and §7.2–7.3 (`content/sec_training_data.md`) from `eval/results/*` and `training-data-inference/results/*`; `render()` now expands placeholders inside inserted sections. Grades written as `**強**` etc. in those sections become chips (`提示性` added to the grade map).
- Streaming-module file counts in the verdict table come from `research/scripts/similarity_results.txt`.
