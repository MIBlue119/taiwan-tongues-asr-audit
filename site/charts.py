"""Inline charts for the report pages.

Every chart is a stack of HTML rows (label | SVG track | value). The SVG tracks use
percentage x coordinates, so they stretch to any width while the text stays at
reading size and stays real, selectable text. Markers are nested <svg x="..%">
elements so circles and diamonds keep their shape. All scales and positions are
computed from the data passed in; nothing here knows today's values.

Colours come from CSS: `.m-<model>` sets --m on a row (static/style.css).
"""
from __future__ import annotations

import html
import math

ROW_H = 30  # px, track height
MID = ROW_H / 2


def nice_step(top: float, max_ticks: int = 5) -> float:
    """Smallest 1/2/2.5/5 x 10^k step that covers [0, top] in at most max_ticks intervals."""
    if top <= 0:
        return 1.0
    k = 10 ** math.floor(math.log10(top / max_ticks))
    for m in (1, 2, 2.5, 5, 10, 20, 25, 50):
        if top / (m * k) <= max_ticks:
            return m * k
    return 100 * k


def scale(top: float, max_ticks: int = 5) -> tuple[float, list[float]]:
    step = nice_step(top, max_ticks)
    n = max(1, math.ceil(top / step - 1e-9))
    return step * n, [step * i for i in range(n + 1)]


def _x(v: float, xmax: float) -> str:
    return f"{max(0.0, min(v, xmax)) / xmax * 100:.3f}%"


def grid(ticks: list[float], xmax: float, h: int = ROW_H) -> str:
    return "".join(f'<line class="g" x1="{_x(t, xmax)}" x2="{_x(t, xmax)}" y1="0" y2="{h}"/>' for t in ticks)


def marker(v: float, xmax: float, shape: str = "dot", cls: str = "mk") -> str:
    if shape == "diamond":
        mark = f'<path class="{cls}" d="M0,{MID - 6.5}L6.5,{MID}L0,{MID + 6.5}L-6.5,{MID}Z"/>'
    elif shape == "ring":
        mark = f'<circle class="{cls} ring" cx="0" cy="{MID}" r="4.5"/>'
    else:
        mark = f'<circle class="{cls}" cx="0" cy="{MID}" r="5.5"/>'
    return f'<svg x="{_x(v, xmax)}" y="0" overflow="visible">{mark}</svg>'


def interval(lo: float, hi: float, xmax: float) -> str:
    a, b = _x(lo, xmax), _x(hi, xmax)
    return (f'<line class="ci" x1="{a}" x2="{b}" y1="{MID}" y2="{MID}"/>'
            f'<line class="ci" x1="{a}" x2="{a}" y1="{MID - 4}" y2="{MID + 4}"/>'
            f'<line class="ci" x1="{b}" x2="{b}" y1="{MID - 4}" y2="{MID + 4}"/>')


def track(inner: str, h: int = ROW_H) -> str:
    return f'<svg class="trk" width="100%" height="{h}" aria-hidden="true" focusable="false">{inner}</svg>'


def axis(ticks: list[float], xmax: float, fmt) -> str:
    labels = []
    for i, t in enumerate(ticks):
        anchor = "start" if i == 0 else "end" if i == len(ticks) - 1 else "middle"
        mn = ' class="mn"' if i % 2 == 1 and i != len(ticks) - 1 else ""
        labels.append(f'<text x="{_x(t, xmax)}" y="13" text-anchor="{anchor}"{mn}>{html.escape(fmt(t))}</text>')
    return (f'<div class="prow axis"><span></span><svg class="trk" width="100%" height="18" aria-hidden="true" '
            f'focusable="false">{"".join(labels)}</svg><span></span></div>')


def row(label: str, inner: str, value: str, cls: str = "", tip: str = "") -> str:
    t = f' title="{html.escape(tip)}"' if tip else ""
    return (f'<div class="prow{(" " + cls) if cls else ""}"{t}><div class="plab">{label}</div>'
            f'{track(inner)}<div class="pval">{value}</div></div>')
