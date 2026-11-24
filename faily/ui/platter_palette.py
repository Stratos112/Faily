"""Drawing for the sample platter: the per-configuration score glyph and the graph layout
(Obsidian-graph style: round nodes joined by thin edges on a plain dark canvas, positions
settled by a small force layout).

The glyph is a weighted radial chart: every score part (sample_platter.FIT_WEIGHTS) owns a
slice whose ANGLE is its weight in the overall fit, and the slice is filled out from the
centre on a contrast-stretched scale (CONTRAST: reach = score^2), so weak parts shrink toward
the middle and strong ones stay near the edge — differences between configurations jump out.
The number in the middle is the true overall; exact values are read from the bar list beside
the graph.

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


CONTRAST = 2.0                     # how far a slice reaches = (score / 100) ** CONTRAST of the ring's depth


def fill_radius(score: float, r0: float, r1: float) -> float:
    """Where a slice's fill ends between the inner radius r0 and the outer r1. Stretched for contrast:
    50 reaches a quarter of the way out, 90 four fifths, 100 the edge (an area-true fill made a 60
    look ~70% full, so configurations looked alike)."""
    s = max(0.0, min(100.0, score)) / 100
    return r0 + (r1 - r0) * s ** CONTRAST


UNCOUNTED_SHARE = 0.04             # a category with no lights still gets this much of the ring (dimmed)


def slice_spans(weights: dict) -> dict[str, float]:
    """Degrees per category: its share of the weights, but never less than UNCOUNTED_SHARE, so every
    score stays visible even when the user gave it no lights (it's drawn dimmed, as not counting)."""
    raw = {k: max(0.0, weights.get(k, 0.0)) for k in FIT_WEIGHTS}
    total = sum(raw.values())
    shares = {k: (v / total if total else 1 / len(raw)) for k, v in raw.items()}
    zero = [k for k, v in raw.items() if v <= 0] if total else []
    room = 1.0 - UNCOUNTED_SHARE * len(zero)
    return {k: 360 * (UNCOUNTED_SHARE if k in zero else shares[k] * room) for k in FIT_WEIGHTS}


EQUAL_WEIGHTS = {k: 1 / len(FIT_WEIGHTS) for k in FIT_WEIGHTS}   # the qualify wizard's rose: every score an equal slice


def rose_svg(fit: dict, size: int = 96, *, pending: str | None = None, dashed: bool = False,
             weights: dict | None = None) -> str:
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
    W = weights or FIT_WEIGHTS
    for key, span in slice_spans(W).items():
        w = W.get(key, 0.0)
        col = PART_COLORS[key]
        v = fit.get(key)
        counted = w > 0
        tip = (f"{FIT_LABELS[key]}: {v if v is not None else 'not measured'} / 100 · "
               + (f"counts {round(w * 100)}% of the overall" if counted else "counts 0% (no lights) — shown, not counted"))
        out.append(f'<g><title>{html.escape(tip)}</title>'
                   f'<path d="{_wedge(c, c, r0, r1, a, a + span)}" fill="{col}" fill-opacity="{0.16 if counted else 0.07}" '
                   f'stroke="{SURFACE}" stroke-width="2"/>')
        if v is not None and v > 0:
            out.append(f'<path d="{_wedge(c, c, r0, fill_radius(v, r0, r1), a, a + span)}" fill="{col}" '
                       f'fill-opacity="{1 if counted else 0.4}" stroke="{SURFACE}" stroke-width="2"/>')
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


# ── clusters: one per backend ────────────────────────────────────────────────
ASPECT = 1.2                       # the palette box is 1.2 x as wide as it is tall

# (cluster centres..., base voice) in % of the graph box, by how many backends are shown;
# the base voice sits between them, joined to each
_LAYOUTS = {
    0: ([], (50.0, 50.0)),
    1: ([(58.0, 48.0)], (18.0, 48.0)),
    2: ([(28.0, 45.0), (72.0, 45.0)], (50.0, 82.0)),
    3: ([(28.0, 30.0), (72.0, 30.0), (50.0, 76.0)], (50.0, 50.0)),
}


BUCKET_AT = (89.0, 85.0)           # the BLEND bucket: a corner none of the cluster layouts use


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


# ── the graph: force layout + edges ──────────────────────────────────────────
BOX_W, BOX_H = 840.0, 700.0        # nominal pixel size of the graph box (its aspect is ASPECT) for layout maths
LABEL_ROOM = 22.0                  # px under a node kept clear for its label


def relax(nodes: list[dict], iters: int = 220, margin: float = 6.0) -> None:
    """Settle node positions in place. nodes: {"x", "y" (% of the box), "r" (px radius incl. label room),
    "pinned": bool}; unpinned nodes are pulled back toward where they started ("anchor") and pushed
    apart from every node they overlap — deterministic, so the graph doesn't jump between redraws."""
    px = lambda n: (n["x"] / 100 * BOX_W, n["y"] / 100 * BOX_H)
    pos = [list(px(n)) for n in nodes]
    anchor = [tuple(p) for p in pos]
    m = margin / 100

    def separate() -> float:
        moved = 0.0
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                b = nodes[j]
                if a.get("pinned") and b.get("pinned"):
                    continue
                dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
                d = math.hypot(dx, dy)
                need = a["r"] + b["r"] + 8
                if d >= need:
                    continue
                if d < 0.01:                       # exactly on top of each other: split along a fixed slant
                    dx, dy, d = math.cos(0.7 + j), math.sin(0.7 + j), 1.0
                ux, uy = dx / d, dy / d
                gap = need - d
                wa = 0.0 if a.get("pinned") else (1.0 if b.get("pinned") else 0.5)
                wb = 0.0 if b.get("pinned") else (1.0 if a.get("pinned") else 0.5)
                pos[i][0] -= ux * gap * wa; pos[i][1] -= uy * gap * wa
                pos[j][0] += ux * gap * wb; pos[j][1] += uy * gap * wb
                moved += gap
        for i, n in enumerate(nodes):
            if not n.get("pinned"):
                pos[i][0] = min(max(pos[i][0], n["r"] + m * BOX_W), BOX_W - n["r"] - m * BOX_W)
                pos[i][1] = min(max(pos[i][1], n["r"] + m * BOX_H), BOX_H - n["r"] - m * BOX_H)
        return moved

    for _ in range(iters):
        for i, n in enumerate(nodes):                # gentle pull home, then push overlaps apart
            if not n.get("pinned"):
                pos[i][0] += (anchor[i][0] - pos[i][0]) * 0.04
                pos[i][1] += (anchor[i][1] - pos[i][1]) * 0.04
        if separate() < 0.05:
            break
    for _ in range(60):                              # finish with overlaps only, so none survive the pull
        if separate() < 0.05:
            break
    for n, (x, y) in zip(nodes, pos):
        n["x"], n["y"] = x / BOX_W * 100, y / BOX_H * 100


def edges_svg(edges: list[tuple[tuple[float, float], tuple[float, float], str]]) -> str:
    """Lines between node centres (in % of the box). Kinds: "lit" (touches the selected node),
    "child" (a backend / configuration to its children), "base" (the base voice to each backend, dashed)."""
    style = {
        "lit": 'stroke="#c9c8c0" stroke-opacity="0.85" stroke-width="1.6"',
        "child": 'stroke="#6b6a64" stroke-opacity="0.55" stroke-width="1.1"',
        "base": 'stroke="#55546e" stroke-opacity="0.5" stroke-width="1" stroke-dasharray="4 4"',
        "add": 'stroke="#4a4a46" stroke-opacity="0.5" stroke-width="1" stroke-dasharray="2 4"',
        "blend": 'stroke="#d9a400" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="5 4"',
    }
    lines = "".join(
        f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" {style[k]} '
        'vector-effect="non-scaling-stroke" stroke-linecap="round"/>'
        for a, b, k in sorted(edges, key=lambda e: e[2] == "lit")          # lit edges on top
    )
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none" '
            f'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">{lines}</svg>')
