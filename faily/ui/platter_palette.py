"""Drawing for the sample platter: the per-setup score glyph and the painter's-palette layout.

The glyph is a weighted radial chart: every score part (sample_platter.FIT_WEIGHTS) owns a
slice whose ANGLE is its weight in the overall fit, and the slice is filled out from the
centre so that its filled AREA is proportional to its 0-100 score. So the filled share of
the ring is exactly the overall fit, and a missing bite shows which part costs the most.
It is an overview mark — exact values are read from the bar list beside the palette.

Colours: the eight part colours are the dataviz reference categorical palette, dark steps,
in its fixed slot order (validated on the dialog's #0f0f0f surface: every check passes;
the closest adjacent pair is at the CVD floor band, so each part is also named in the
legend and the bar list — never colour alone).
"""
from __future__ import annotations

import html
import math

from faily.modules.sample_platter import FIT_LABELS, FIT_WEIGHTS

SURFACE = "#0f0f0f"
TEXT_PRIMARY = "#f0efec"
TEXT_SECONDARY = "#c3c2b7"
TEXT_MUTED = "#8a8980"
PART_COLORS = dict(zip(FIT_WEIGHTS, (
    "#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767",
)))


def _wedge(cx: float, cy: float, r0: float, r1: float, a0: float, a1: float) -> str:
    """SVG path of an annular wedge, angles in degrees clockwise from 12 o'clock."""
    def pt(r, a):
        t = math.radians(a - 90)
        return cx + r * math.cos(t), cy + r * math.sin(t)
    large = 1 if (a1 - a0) > 180 else 0
    (x0, y0), (x1, y1) = pt(r1, a0), pt(r1, a1)
    (x2, y2), (x3, y3) = pt(r0, a1), pt(r0, a0)
    return (f"M{x0:.2f},{y0:.2f} A{r1:.2f},{r1:.2f} 0 {large} 1 {x1:.2f},{y1:.2f} "
            f"L{x2:.2f},{y2:.2f} A{r0:.2f},{r0:.2f} 0 {large} 0 {x3:.2f},{y3:.2f} Z")


def fill_radius(score: float, r0: float, r1: float) -> float:
    """Radius whose annulus r0..r has `score`% of the area of r0..r1."""
    s = max(0.0, min(100.0, score)) / 100
    return math.sqrt(r0 * r0 + (r1 * r1 - r0 * r0) * s)


def rose_svg(fit: dict, size: int = 96, *, pending: str | None = None, dashed: bool = False) -> str:
    """The glyph for one setup's fit parts. pending ("waiting" / "sampling…") draws an empty dab."""
    c = size / 2
    r1, r0 = c - 3, size * 0.2
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">']
    if pending:
        out.append(f'<circle cx="{c}" cy="{c}" r="{r1}" fill="#151515" stroke="#333" stroke-width="1.5" '
                   f'stroke-dasharray="4 3"/>'
                   f'<text x="{c}" y="{c + 3}" text-anchor="middle" font-size="{size * 0.1:.0f}" '
                   f'font-family="monospace" fill="{TEXT_MUTED}">{html.escape(pending)}</text></svg>')
        return "".join(out)
    a = 0.0
    for key, w in FIT_WEIGHTS.items():
        span = w * 360
        col = PART_COLORS[key]
        v = fit.get(key)
        tip = f"{FIT_LABELS[key]}: {v if v is not None else 'not measured'} / 100 · counts {round(w * 100)}% of the overall"
        out.append(f'<g><title>{html.escape(tip)}</title>'
                   f'<path d="{_wedge(c, c, r0, r1, a, a + span)}" fill="{col}" fill-opacity="0.16" '
                   f'stroke="{SURFACE}" stroke-width="2"/>')
        if v is not None and v > 0:
            out.append(f'<path d="{_wedge(c, c, r0, fill_radius(v, r0, r1), a, a + span)}" fill="{col}" '
                       f'stroke="{SURFACE}" stroke-width="2"/>')
        out.append("</g>")
        a += span
    overall = fit.get("overall")
    ring = 'stroke="#555" stroke-width="1" stroke-dasharray="3 2"' if dashed else 'stroke="none"'
    out.append(f'<circle cx="{c}" cy="{c}" r="{r0 - 1.5:.2f}" fill="{SURFACE}" {ring}/>'
               f'<text x="{c}" y="{c + size * 0.055:.1f}" text-anchor="middle" font-size="{size * 0.17:.0f}" '
               f'font-weight="700" font-family="monospace" fill="{TEXT_PRIMARY}">'
               f'{"–" if overall is None else f"{overall:.0f}"}</text></svg>')
    return "".join(out)


# ── the palette ──────────────────────────────────────────────────────────────
THUMB_ANGLE = 225.0                # degrees clockwise from 12 o'clock: the thumb hole, lower left
THUMB_GAP = 64.0                   # no dabs within this arc around the thumb hole


def ring_positions(n: int, *, rx: float = 37.0, ry: float = 35.0) -> list[tuple[float, float]]:
    """(left %, top %) for n dabs around the palette, evenly spaced, skipping the thumb hole.
    More than 14 dabs use two rings (outer gets the larger share)."""
    if n <= 0:
        return []
    rings = [(n, rx, ry)] if n <= 14 else [(n - n * 2 // 5, rx, ry), (n * 2 // 5, rx * 0.58, ry * 0.58)]
    out = []
    for count, a_rx, a_ry in rings:
        start = THUMB_ANGLE + THUMB_GAP / 2
        span = 360 - THUMB_GAP
        for i in range(count):
            ang = math.radians(start + span * (i + 0.5) / count - 90)
            out.append((50 + a_rx * math.cos(ang), 50 + a_ry * math.sin(ang)))
    return out


def palette_svg() -> str:
    """The palette board: a rounded, slightly kidney-shaped board with a thumb hole."""
    t = math.radians(THUMB_ANGLE - 90)
    hx, hy = 50 + 33 * math.cos(t), 50 + 31 * math.sin(t)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none" '
        'style="position:absolute;inset:0;width:100%;height:100%;">'
        '<defs><radialGradient id="pboard" cx="45%" cy="40%" r="70%">'
        '<stop offset="0%" stop-color="#1d1913"/><stop offset="100%" stop-color="#14110d"/></radialGradient></defs>'
        '<path d="M50,2 C78,2 98,20 98,48 C98,74 82,98 54,98 C40,98 34,90 26,90 C14,90 2,78 2,58 '
        'C2,40 8,30 16,22 C26,10 36,2 50,2 Z" fill="url(#pboard)" stroke="#2c251b" stroke-width="0.6"/>'
        f'<ellipse cx="{hx:.1f}" cy="{hy:.1f}" rx="6.5" ry="6" fill="{SURFACE}" stroke="#2c251b" stroke-width="0.6"/>'
        '</svg>'
    )


# ── clusters: one per backend ────────────────────────────────────────────────
ASPECT = 1.2                       # the palette box is 1.2 x as wide as it is tall

# (cluster centres..., base voice) in % of the palette box, by how many backends are shown;
# kept clear of the thumb hole (lower left)
_LAYOUTS = {
    0: ([], (50.0, 50.0)),
    1: ([(54.0, 46.0)], (22.0, 30.0)),
    2: ([(30.0, 38.0), (70.0, 42.0)], (55.0, 80.0)),
    3: ([(27.0, 30.0), (73.0, 30.0), (71.0, 73.0)], (47.0, 58.0)),
}


def cluster_layout(k: int) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """Centres for k backend clusters and the spot for the base voice's bowl."""
    if k in _LAYOUTS:
        return _LAYOUTS[k]
    pts = ring_positions(k, rx=30.0, ry=28.0)          # more backends than layouts: just a ring
    return pts, (50.0, 50.0)


def ring_around(cx: float, cy: float, n: int, radius: float) -> list[tuple[float, float]]:
    """n child positions evenly around (cx, cy); radius in % of the palette's WIDTH (made round
    on screen by correcting for the box's aspect). An odd count starts at 12 o'clock; an even one is
    turned half a step, so two children sit left and right instead of stacking into a neighbour."""
    out = []
    start = -90 + (180 / n if n and n % 2 == 0 else 0)
    for i in range(n):
        a = math.radians(start + 360 * i / max(n, 1))
        out.append((cx + radius * math.cos(a), cy + radius * ASPECT * math.sin(a)))
    return out


def ring_radius(k: int, n: int) -> float:
    """How far children sit from their centre: roomier with fewer clusters, wider with more children."""
    base = {1: 21.0, 2: 15.0, 3: 13.0}.get(k, 11.0)
    return base + max(0, n - 5) * 1.2
