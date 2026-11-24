"""The score bars shared by the sample platter's detail panel and the qualify screen's SCORES
section: one row per fit category (sample_platter.FIT_WEIGHTS) — colour, name, a 0-100 bar, the
value — with a tooltip saying what the score came from (this audio's measure vs the recordings')."""
from __future__ import annotations

from nicegui import ui

from faily.modules import sample_platter as SP
from faily.ui import platter_palette as PP


def raw_text(part: str, s: dict, t: dict, f: dict) -> str:
    """What a category's score came from: this audio's value vs the recordings'."""
    def pair(key, unit, fmt="{:.1f}"):
        a, b = s.get(key), t.get(key)
        return f"{fmt.format(a) if a is not None else '?'} {unit} (recordings {fmt.format(b) if b is not None else '?'})"
    return {
        "clarity": f"{s.get('cer', '?')}% character errors (recordings {t.get('cer', '?')}% — shown, not a target)",
        "match": f"spectrum match {f.get('voice_match', '?')}% (recordings vs themselves {t.get('match_ceiling', '?')}%)",
        "melody": "pitch range " + pair("pitch_range", "st"),
        "sibilance": "sibilance " + pair("sib", "dB under the vowels"),
        "pitch": "median pitch " + pair("pitch", "Hz", "{:.0f}"),
        "pace": pair("wps", "words/s", "{:.2f}"),
        "creak": "creak " + pair("creak", "% of voiced frames"),
        "accent": "accent markers vs the base voice saying the same words (see ACCENT)",
    }.get(part, "")


def score_bars(fit: dict, summary: dict, target: dict, weights: dict) -> None:
    with ui.grid(columns="14px 92px 1fr 34px").classes("w-full gap-x-2 gap-y-1 items-center"):
        for k in SP.FIT_WEIGHTS:
            w = weights.get(k, 0.0)
            v = fit.get(k)
            ui.element("div").style(f"width:12px;height:12px;border-radius:3px;background:{PP.PART_COLORS[k]};")
            ui.label(SP.FIT_LABELS[k]).classes("text-[#bbb] font-mono text-[10px]").tooltip(SP.FIT_HELP[k])
            with ui.element("div").classes("w-full").style(
                    "height:10px;border-radius:4px;background:#1d1d1d;overflow:hidden;").tooltip(
                    f"{raw_text(k, summary, target, fit)} · counts {round(w * 100)}% of the overall"):
                if v:
                    ui.element("div").style(f"height:100%;width:{max(0, min(100, v)):.0f}%;border-radius:4px;"
                                            f"background:{PP.PART_COLORS[k]};")
            ui.label("–" if v is None else f"{v:.0f}").classes("text-[#f0efec] font-mono text-[11px] text-right")
