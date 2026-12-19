#!/usr/bin/env python
"""Figures as plain SVG (no plotting library needed). Writes results/fig_*.svg.

fig_calibration.svg    documented sum of learning rates vs weight displacement, public fine-tunes + ministry
fig_positions.svg      per-row change of the decoder position embedding
fig_loss_<set>.svg     distribution of the calibrated score (NLL_target - NLL_reference), train vs non-member
"""
from __future__ import annotations

import json
import math

import common as C

W, H, M = 560, 340, 54
INK, GRID, A, B, T = "#222", "#ddd", "#2b6cb0", "#c05621", "#b7791f"


class Fig:
    def __init__(self, title, xlab, ylab, xr, yr, logx=False, logy=False):
        self.xr, self.yr, self.logx, self.logy = xr, yr, logx, logy
        self.el = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
                   f'<rect width="{W}" height="{H}" fill="white"/>',
                   f'<text x="{W/2}" y="16" text-anchor="middle" font-size="13" fill="{INK}">{title}</text>',
                   f'<text x="{W/2}" y="{H-6}" text-anchor="middle" fill="{INK}">{xlab}</text>',
                   f'<text x="12" y="{H/2}" text-anchor="middle" transform="rotate(-90 12 {H/2})" fill="{INK}">{ylab}</text>',
                   f'<rect x="{M}" y="26" width="{W-M-14}" height="{H-26-M+16}" fill="none" stroke="{INK}"/>']

    def _t(self, v, r, log):
        if log:
            v, r = math.log10(v), (math.log10(r[0]), math.log10(r[1]))
        return (v - r[0]) / (r[1] - r[0])

    def x(self, v):
        return M + self._t(v, self.xr, self.logx) * (W - M - 14)

    def y(self, v):
        return H - M + 16 - self._t(v, self.yr, self.logy) * (H - 26 - M + 16)

    def ticks(self, xs, ys, fmt="{:g}"):
        for v in xs:
            self.el.append(f'<line x1="{self.x(v)}" y1="26" x2="{self.x(v)}" y2="{H-M+16}" stroke="{GRID}"/>')
            self.el.append(f'<text x="{self.x(v)}" y="{H-M+30}" text-anchor="middle" fill="{INK}">{fmt.format(v)}</text>')
        for v in ys:
            self.el.append(f'<line x1="{M}" y1="{self.y(v)}" x2="{W-14}" y2="{self.y(v)}" stroke="{GRID}"/>')
            self.el.append(f'<text x="{M-4}" y="{self.y(v)+4}" text-anchor="end" fill="{INK}">{fmt.format(v)}</text>')

    def dot(self, x, y, c, r=3.5, label=None):
        self.el.append(f'<circle cx="{self.x(x):.1f}" cy="{self.y(y):.1f}" r="{r}" fill="{c}" fill-opacity="0.8"/>')
        if label:
            self.el.append(f'<text x="{self.x(x)+5:.1f}" y="{self.y(y)-4:.1f}" fill="{INK}" font-size="9">{label}</text>')

    def line(self, pts, c, w=1.5, dash=""):
        d = " ".join(f"{self.x(a):.1f},{self.y(b):.1f}" for a, b in pts)
        self.el.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

    def text(self, x, y, s, c=INK):
        self.el.append(f'<text x="{x}" y="{y}" fill="{c}">{s}</text>')

    def save(self, name):
        (C.RESULTS / name).write_text("\n".join(self.el + ["</svg>"]))


def calibration():
    p = C.RESULTS / "extent_calibration.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    for key, yr, name, ylab in (("body_rel_delta", (0.001, 0.2), "fig_calibration_body.svg", "relative change of two mid-depth MLP matrices"),
                                ("drift_median", (0.00003, 0.02), "fig_calibration_tokens.svg", "median RMS displacement of unused-token rows")):
        f = Fig(f"Public large-v2 fine-tunes with documented steps (n={d['fit'][key]['n_models']})",
                "sum of learning rate over optimiser steps (documented)", ylab, (0.0001, 1), yr, True, True)
        f.ticks([0.0001, 0.001, 0.01, 0.1, 1], [v for v in (0.0001, 0.001, 0.01, 0.1) if yr[0] <= v <= yr[1]])
        for m in d["models"].values():
            if "error" not in m:
                f.dot(m["sum_lr"], m[key], A, label=str(m["steps"]))
        ft = d["fit"][key]
        f.line([(x, 10 ** (ft["intercept"] + ft["slope"] * math.log10(x))) for x in (0.0001, 1)], A, 1, "4 3")
        f.line([(0.0001, ft["target_value"]), (1, ft["target_value"])], B, 1.5)
        f.text(M + 8, 42, f"orange line: ministry checkpoint ({ft['target_value']:.4g}); labels: training steps", B)
        f.text(M + 8, 56, f"dashed: log-log fit, residual sd {ft['resid_sd_log10']:.2f} log10 units", A)
        f.save(name)


def positions():
    p = C.RESULTS / "weights_summary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["models"]
    f = Fig("Decoder position embedding: relative change of each row vs large-v2", "decoder position (row)", "relative change", (0, 448), (0, 0.26))
    f.ticks([0, 100, 200, 300, 400], [0, 0.05, 0.1, 0.15, 0.2, 0.25])
    for name, c in (("ministry", B), ("thomas_nan_tw_only_char", A)):
        if name in d and "positions" in d[name]:
            f.line(list(enumerate(d[name]["positions"]["rel_delta_by_row"])), c, 1)
    f.text(M + 8, 42, "orange: ministry checkpoint (all 448 rows changed)", B)
    f.text(M + 8, 56, "blue: public fine-tune on short Common Voice labels (rows 27-447 bit-identical)", A)
    f.save("fig_positions.svg")


def losses():
    def get(tag, model, prompt="zh"):
        p = C.RESULTS / "scores" / f"{tag}__{model}__{prompt}.jsonl.gz"
        return {r["id"]: r["nll_mean"] for r in C.read_jsonl(p) if "error" not in r} if p.exists() else None

    jobs = [("zhtw", "samples_zhtw.jsonl", "zhtw", "ministry", "large-v2", ("train", "test")),
            ("hokkien", "samples_hokkien.jsonl", "hokkien", "ministry", "large-v2", ("train", "test")),
            ("zhtw_other", "samples_zhtw_other.jsonl", "zhtw_other", "ministry", "large-v2", ("train", "test")),
            ("posctl_ep1", "positive_control_zhtw_eval.jsonl", "pc_zhtw", "small-ep1", "small", ("member_A", "test_A")),
            ("negctl_ep1", "positive_control_zhtw_eval.jsonl", "pc_zhtw", "small-ep1", "small", ("heldout_B", "test_B"))]
    for name, sfile, tag, tgt, ref, groups in jobs:
        sp = C.RESULTS / sfile
        a, b = get(tag, tgt), get(tag, ref)
        if not sp.exists() or not a or not b:
            continue
        vals = {g: [] for g in groups}
        for r in C.read_jsonl(sp):
            g = r.get("group") if "role" not in r else r["role"]
            if g in vals and r["id"] in a and r["id"] in b:
                vals[g].append(a[r["id"]] - b[r["id"]])
        lo, hi, nb = -2.0, 2.0, 40
        f = Fig(f"{name}: NLL({tgt}) - NLL({ref}) per clip", "calibrated score (nats per token; lower = more member-like)", "share of clips", (lo, hi), (0, 0.5))
        f.ticks([-2, -1, 0, 1, 2], [0, 0.1, 0.2, 0.3, 0.4, 0.5])
        for g, c in zip(groups, (B, A)):
            h = [0] * nb
            for v in vals[g]:
                h[min(nb - 1, max(0, int((v - lo) / (hi - lo) * nb)))] += 1
            n = max(1, len(vals[g]))
            f.line([(lo + (i + 0.5) * (hi - lo) / nb, h[i] / n) for i in range(nb)], c, 1.6)
        f.text(M + 8, 42, f"orange: {groups[0]} (n={len(vals[groups[0]])})", B)
        f.text(M + 8, 56, f"blue: {groups[1]} (n={len(vals[groups[1]])}); values outside the axis are clipped to the end bins", A)
        f.save(f"fig_loss_{name}.svg")


if __name__ == "__main__":
    calibration()
    positions()
    losses()
    print(sorted(p.name for p in C.RESULTS.glob("fig_*.svg")))
