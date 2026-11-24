"""A clip's waveform with a draggable kept region, for the review dialogs.

Same look as the Edit tab's trim view (filled RMS waveform, amber kept region), but the
region is set with one two-handled slider directly under the waveform, and optional
red marks show where noises were found.
"""
from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from nicegui import ui

_H = 72            # waveform height, px
_COLS = 500        # RMS columns


@lru_cache(maxsize=64)
def _peaks(path: str, mtime: float) -> tuple[tuple[float, ...], float]:
    """(normalised RMS per column, duration in seconds). mtime keys the cache so an
    edited clip redraws."""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    n = min(_COLS, max(1, len(data)))
    peaks = np.array([float(np.sqrt(np.mean(c ** 2))) if len(c) else 0.0 for c in np.array_split(data, n)])
    if peaks.max() > 0:
        peaks = peaks / peaks.max()
    return tuple(peaks.tolist()), len(data) / sr


def waveform_svg(path: Path) -> tuple[str, float]:
    """(svg markup, duration)."""
    peaks, dur = _peaks(str(path), Path(path).stat().st_mtime)
    n = len(peaks)
    W, mid, margin = 500, _H / 2, 4
    top = [(i * W / n + W / n / 2, mid - max(1.0, p * (mid - margin))) for i, p in enumerate(peaks)]
    bot = [(i * W / n + W / n / 2, mid + max(1.0, p * (mid - margin))) for i, p in enumerate(peaks)]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in top + list(reversed(bot)))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {_H}" preserveAspectRatio="none" '
        f'width="100%" height="{_H}" style="position:absolute;top:0;left:0;">'
        f'<line x1="0" y1="{mid:.1f}" x2="{W}" y2="{mid:.1f}" stroke="rgba(80,80,80,0.25)" stroke-width="0.5"/>'
        f'<polygon points="{pts}" fill="rgba(160,120,40,0.55)"/></svg>'
    )
    return svg, dur


def region_picker(
    path: Path, start: float, end: float, *, marks: list[tuple[float, float]] | None = None,
    on_change=None,
):
    """Waveform + range slider. `marks` are (start, end) seconds drawn in red (noises).
    Returns an object with .start, .end (seconds) and .set(start, end).

    The shaded overlay is updated in the browser as the handles move; on_change(start, end)
    fires on the server side too."""
    svg, dur = waveform_svg(path)
    uid = "wf" + uuid.uuid4().hex[:8]
    dur = max(dur, 0.01)
    start, end = max(0.0, min(start, dur)), max(0.0, min(end, dur))
    pct = lambda t: max(0.0, min(100.0, t / dur * 100))
    mark_html = "".join(
        f'<div title="noise {a:.2f}–{b:.2f} s" style="position:absolute;top:0;height:100%;'
        f'left:{pct(a):.2f}%;width:{max(pct(b) - pct(a), 0.4):.2f}%;background:rgba(239,68,68,0.38);'
        f'border-left:1px solid rgba(239,68,68,0.7);pointer-events:none;"></div>'
        for a, b in (marks or [])
    )
    dim = "position:absolute;top:0;height:100%;background:rgba(0,0,0,0.62);pointer-events:none;"
    html = (
        f'<div style="position:relative;height:{_H}px;background:#0d0d0d;border-radius:3px;overflow:hidden;'
        f'border:1px solid #1a1a1a;">{svg}{mark_html}'
        f'<div id="{uid}-l" style="{dim}left:0;width:{pct(start):.2f}%;"></div>'
        f'<div id="{uid}-r" style="{dim}right:0;width:{100 - pct(end):.2f}%;"></div>'
        f'<div id="{uid}-k" style="position:absolute;top:0;height:100%;left:{pct(start):.2f}%;'
        f'width:{pct(end) - pct(start):.2f}%;border-left:2px solid rgba(245,158,11,0.8);'
        f'border-right:2px solid rgba(245,158,11,0.8);pointer-events:none;"></div></div>'
    )
    ui.html(html, sanitize=False).classes("w-full")
    label = ui.label("").classes("text-[#c9a227] font-mono text-[10px]")
    slider = ui.range(min=0, max=round(dur, 2), step=0.01, value={"min": round(start, 2), "max": round(end, 2)}).props(
        "color=amber dense"
    ).classes("w-full")

    def refresh(e=None, js: bool = True):
        v = slider.value
        a, b = float(v["min"]), float(v["max"])
        label.set_text(f"keeping {a:.2f} – {b:.2f} s   ({b - a:.2f} s of {dur:.2f} s;  "
                       f"{a:.2f} s off the start, {dur - b:.2f} s off the end)")
        if not js:              # first draw: the HTML above is already at these positions
            return
        ui.run_javascript(
            f"(()=>{{const l=document.getElementById('{uid}-l'),r=document.getElementById('{uid}-r'),"
            f"k=document.getElementById('{uid}-k');if(!l)return;"
            f"l.style.width='{pct(a):.2f}%';r.style.width='{100 - pct(b):.2f}%';"
            f"k.style.left='{pct(a):.2f}%';k.style.width='{pct(b) - pct(a):.2f}%';}})()"
        )
        if on_change and e is not None:
            on_change(a, b)

    slider.on_value_change(refresh)
    refresh(js=False)

    class _Region:
        @property
        def start(self) -> float:
            return float(slider.value["min"])

        @property
        def end(self) -> float:
            return float(slider.value["max"])

        @property
        def duration(self) -> float:
            return dur

        def set(self, a: float, b: float) -> None:
            slider.set_value({"min": round(a, 2), "max": round(b, 2)})

    return _Region()


# ── mute slices inside a clip ────────────────────────────────────────────────
_SW, _SH = 1000, 72          # slice canvas, in its own units (scaled to the element's width)


def _wave_polygon(path: Path, W: int, H: int) -> str:
    peaks, _ = _peaks(str(path), Path(path).stat().st_mtime)
    n, mid, margin = len(peaks), H / 2, 4
    top = [(i * W / n + W / n / 2, mid - max(1.0, p * (mid - margin))) for i, p in enumerate(peaks)]
    bot = [(i * W / n + W / n / 2, mid + max(1.0, p * (mid - margin))) for i, p in enumerate(peaks)]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in top + list(reversed(bot)))
    return (f'<line x1="0" y1="{mid:.1f}" x2="{W}" y2="{mid:.1f}" stroke="rgba(80,80,80,0.25)" stroke-width="0.5"/>'
            f'<polygon points="{pts}" fill="rgba(160,120,40,0.55)"/>')


def slice_picker(path: Path, slices: list[dict], *, on_change=None):
    """Mute slices in the middle of a clip: the waveform with each slice drawn on it, NEW SLICE
    (then click-drag across the waveform) to add one, and per slice a mute tick, a two-handled
    slider for its edges and a remove button. `slices` are dicts {"start", "end", "on", "label"};
    found ones (noises the checks detected) come in pre-made. Returns an object with
    .ranges() -> [(start, end)] of the ticked slices and .slices (the live list)."""
    _, dur = _peaks(str(path), Path(path).stat().st_mtime)
    dur = max(dur, 0.01)
    items: list[dict] = [dict(s) for s in slices]
    wave = _wave_polygon(path, _SW, _SH)
    drawing = {"on": False, "x0": None}
    x_of = lambda t: max(0.0, min(_SW, t / dur * _SW))

    def overlay() -> str:
        parts = [wave]
        for i, s in enumerate(items):
            a, b = x_of(s["start"]), x_of(s["end"])
            colour = "239,68,68" if s.get("found") else "245,158,11"
            fill = 0.42 if s.get("on") else 0.12
            parts.append(f'<rect x="{a:.1f}" y="0" width="{max(b - a, 2):.1f}" height="{_SH}" '
                         f'fill="rgba({colour},{fill})" stroke="rgba({colour},0.9)" stroke-width="1.5"/>'
                         f'<text x="{a + 3:.1f}" y="12" font-size="11" fill="rgba({colour},1)" font-family="monospace">{i + 1}</text>')
        if drawing["x0"] is not None:
            parts.append(f'<line x1="{drawing["x0"]:.1f}" y1="0" x2="{drawing["x0"]:.1f}" y2="{_SH}" '
                         f'stroke="rgba(245,158,11,1)" stroke-width="2" stroke-dasharray="4 3"/>')
        return "".join(parts)

    def on_mouse(e):
        if not drawing["on"]:
            return
        if e.type == "mousedown":
            drawing["x0"] = e.image_x
            canvas.content = overlay()
        elif e.type == "mouseup" and drawing["x0"] is not None:
            a, b = sorted((drawing["x0"], e.image_x))
            drawing["x0"] = None
            drawing["on"] = False
            new_btn.props("outline")
            hint.set_text("")
            t0, t1 = round(a / _SW * dur, 2), round(b / _SW * dur, 2)
            if t1 - t0 >= 0.03:
                items.append({"start": t0, "end": t1, "on": True, "label": "your slice"})
                changed()
            else:
                canvas.content = overlay()
                ui.notify("Drag across the waveform to mark a slice (it was too short)", type="info")

    canvas = ui.interactive_image(size=(_SW, _SH), content=overlay(), on_mouse=on_mouse,
                                  events=["mousedown", "mouseup"]).classes(
        "w-full rounded border border-[#1a1a1a] bg-[#0d0d0d] cursor-crosshair")

    def start_drawing():
        drawing["on"], drawing["x0"] = True, None
        new_btn.props(remove="outline")
        hint.set_text("Click and drag across the waveform to mark the slice")

    with ui.row().classes("w-full items-center gap-2"):
        new_btn = ui.button("NEW SLICE", icon="add", on_click=start_drawing).props("outline dense color=amber size=sm")
        hint = ui.label("").classes("text-amber-400 font-mono text-[10px]")
    rows = ui.column().classes("w-full gap-1")

    def changed():
        canvas.content = overlay()
        draw_rows()
        if on_change:
            on_change()

    def draw_rows():
        rows.clear()
        with rows:
            if not items:
                ui.label("No slices — NEW SLICE, then drag across the waveform to mute part of the clip.").classes(
                    "text-[#555] font-mono text-[10px]")
            for i, s in enumerate(items):
                with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                    cb = ui.checkbox(f"{i + 1}. {s.get('label', 'slice')}", value=bool(s.get("on"))).props(
                        "dense color=amber").classes("font-mono text-[11px] text-[#bbb] w-56 shrink-0")
                    times = ui.label(f"{s['start']:.2f} – {s['end']:.2f} s").classes(
                        "text-[#888] font-mono text-[10px] w-28 shrink-0")
                    rng = ui.range(min=0, max=round(dur, 2), step=0.01,
                                   value={"min": round(s["start"], 2), "max": round(s["end"], 2)}).props(
                        "color=amber dense").classes("flex-grow")
                    ui.button(icon="close", on_click=lambda i=i: (items.pop(i), changed())).props(
                        "flat dense round size=sm color=grey").tooltip("Remove this slice")

                    def on_tick(e, s=s):
                        s["on"] = bool(e.value)
                        canvas.content = overlay()
                        if on_change:
                            on_change()

                    def on_edges(e, s=s, times=times, cb=cb):
                        s["start"], s["end"] = float(e.value["min"]), float(e.value["max"])
                        if not cb.value:
                            cb.set_value(True)                 # moving a slice means you want it muted
                        times.set_text(f"{s['start']:.2f} – {s['end']:.2f} s")
                        canvas.content = overlay()
                        if on_change:
                            on_change()
                    cb.on_value_change(on_tick)
                    rng.on_value_change(on_edges)

    draw_rows()

    class _Slices:
        slices = items

        @staticmethod
        def ranges() -> list[tuple[float, float]]:
            return [(round(s["start"], 2), round(s["end"], 2)) for s in items if s.get("on") and s["end"] > s["start"]]

        @staticmethod
        def add(start: float, end: float, label: str = "your slice") -> None:
            items.append({"start": start, "end": end, "on": True, "label": label})
            changed()

    return _Slices()
