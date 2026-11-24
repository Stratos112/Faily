"""The editable sections of one clip on the qualify screen.

Every characteristic that can be changed is always there — VOLUME, TRIM (the ends), MUTE
SLICES (inside the clip), TRANSCRIPT / SCRIPT — as a section you can open:
  * a suggested change -> amber, open, its fix ticked;
  * nothing wrong       -> green, collapsed (open it to edit anyway);
  * not checked         -> grey, collapsed (that pass didn't run), still editable.
Editing anything in a section ticks it; only ticked sections are applied by ACCEPT.
Inflated clips also get DUPLICATES & BACKGROUND (information only).
"""
from __future__ import annotations

import html
from pathlib import Path

from nicegui import ui

from faily.modules import qualify as K
from faily.ui.waveform import region_picker, slice_picker

_LBL = "text-[#444] font-mono text-[10px] tracking-widest"
_DIM = "text-[#666] font-mono text-[10px]"
_STYLE = {   # state -> (border/background, status colour, checkbox colour)
    "issue": ("border-[#3a3217] bg-[#14110a]", "text-[#c9a227]", "amber"),
    "ok": ("border-[#1d3a26] bg-[#0d1a12]", "text-[#6fbf8b]", "green"),
    "unchecked": ("border-[#222] bg-[#0f0f0f]", "text-[#666]", "grey"),
}


def section(title: str, state: str, status: str, *, tickable: bool = True, ticked: bool | None = None,
            open_: bool | None = None):
    """A collapsible section: (expansion, tick box or None). Open when there's an issue unless
    `open_` says otherwise; the tick starts on for an issue unless `ticked` says otherwise."""
    box, colour, cb_colour = _STYLE[state]
    exp = ui.expansion(value=(state == "issue") if open_ is None else open_).props(
        "dense expand-icon-class='text-[#666]'").classes(f"w-full rounded border {box}")
    cb = None
    with exp.add_slot("header"):
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            if tickable:
                cb = ui.checkbox(title, value=(state == "issue") if ticked is None else ticked).props(
                    f"dense color={cb_colour}").classes("font-mono text-[11px] text-[#bbb]")
                cb.on("click", js_handler="(e) => e.stopPropagation()")      # ticking doesn't open/close it
            else:
                ui.label(title).classes("font-mono text-[11px] text-[#bbb]")
            text = {"ok": "✓ no issue", "unchecked": "not checked"}.get(state, status)
            ui.label(text).classes(f"{colour} font-mono text-[10px] flex-grow")
    return exp, cb


class ClipEditor:
    """Builds the sections for one clip and reads back what's ticked."""

    def __init__(self, clip: K.Clip, sug: dict, *, staging: bool = False):
        self.clip, self.sug = clip, sug
        self.audit = sug.get("artifacts")
        self.generated = clip.source == "inflated"
        self.staging = staging
        self.use: dict = {}           # section -> tick box
        self.ctl: dict = {}
        self._build()

    # ── building ─────────────────────────────────────────────────────────────
    def _tick_on_edit(self, widget, name: str):
        widget.on_value_change(lambda e: self.use[name].set_value(True))

    def _build(self):
        self._volume()
        self._trim()
        self._slices()
        self._transcript()
        if self.generated and self.audit is not None:
            self._duplicates()
        if "scores" in self.sug:
            self._scores()

    def _volume(self):
        r = self.sug.get("volume")
        state = "unchecked" if r is None else ("ok" if not r["issues"] else "issue")
        exp, self.use["volume"] = section("VOLUME", state, "; ".join((r or {}).get("issues", [])))
        with exp:
            if r:
                ui.label(f"Speech level {r['level_db']:.0f} dBFS (typical for this set {r['target_db']:.0f}) · "
                         f"peak {r['peak']:.2f}" + (f"  —  {r['note']}" if r.get("note") else "")).classes(_DIM)
            self.ctl["gain"] = ui.number(value=(r or {}).get("gain_db", 0.0), format="%.1f", step=0.5, min=-24, max=24,
                                         label="change").props("dense outlined dark suffix=dB").classes("w-32 font-mono")
            self._tick_on_edit(self.ctl["gain"], "volume")

    def _trim(self):
        r = self.sug.get("trim")
        state = "unchecked" if r is None else ("ok" if not r["issues"] else "issue")
        exp, self.use["trim"] = section("TRIM (ENDS)", state, "; ".join((r or {}).get("issues", [])))
        with exp:
            if r:
                lead, tail = r["speech_start"], r["duration"] - r["speech_end"]
                ui.label(f"{r['duration']:.1f} s long · {lead:.1f} s before the speech, {tail:.1f} s after").classes(_DIM)
                if r.get("caution"):
                    ui.label("⚠ " + r["caution"]).classes("text-amber-500 font-mono text-[10px]")
                if r.get("note"):
                    ui.label(r["note"]).classes("text-[#7a9a7a] font-mono text-[10px]")
            marks = [(e.start, e.end) for e in (self.audit["events"] if self.audit else [])]
            start, end = (r["trim_start"], r["trim_end"]) if r else (0.0, 10**6)
            self.ctl["region"] = region_picker(self.clip.audio, start, end, marks=marks,
                                               on_change=lambda a, b: self.use["trim"].set_value(True))
            if marks:
                ui.label("red = a noise that was found").classes("text-[#a55] font-mono text-[9px]")

    def _slices(self):
        """Inside the clip: detected noises between words come in as slices; NEW SLICE adds your own."""
        found = [e for e in (self.audit["events"] if self.audit else []) if e.where == "inside"]
        state = "unchecked" if self.audit is None else ("issue" if self.audit.get("mute") else "ok")
        status = "ticked slices are muted — the timing doesn't change" if state == "issue" else ""
        exp, self.use["slices"] = section("MUTE SLICES (INSIDE)", state, status)
        with exp:
            if state == "ok":
                skipped = self.audit.get("skipped")
                ui.label("No breaths, hiss or stray noises found between the words."
                         + (f"  ({skipped} possible one{'s' if skipped != 1 else ''} left alone: removing it would "
                            "change the words.)" if skipped else "")).classes(_DIM)
            elif state == "issue" and not self.generated:
                ui.label("Natural breaths in a recording start unticked.").classes(_DIM)
            pre = [{"start": e.start, "end": e.end, "found": True,
                    "on": not (not self.generated and e.kind == "breath"),       # a person breathing is normal
                    "label": f"{e.kind} ({e.level_db:+.0f} dB)"} for e in found]
            self.ctl["slices"] = slice_picker(self.clip.audio, pre, on_change=lambda: self.use["slices"].set_value(True))

    def _transcript(self):
        clip, r = self.clip, self.sug.get("transcript")
        words = (self.audit or {}).get("words") if self.generated else None
        title = "SCRIPT" if self.generated else "TRANSCRIPT"
        if self.generated and words and words["kind"] == "mismatch":
            exp, self.use["transcript"] = section("USE WHAT WAS SAID", "issue", "the audio doesn't match its script",
                                                  ticked=False)
            with exp:
                ui.label("SCRIPT").classes(_LBL)
                ui.label(clip.transcript).classes("text-[#999] font-mono text-[11px] [overflow-wrap:anywhere]")
                ui.label("HEARD").classes(_LBL)
                self._diff(clip.transcript, words["heard"])
                self.ctl["text"] = self._textarea(words["heard"])
                ui.label("Tick to keep the clip with a transcript that matches what is really said; "
                         "otherwise delete it.").classes(_DIM)
            return
        if r is not None and r["issues"]:                     # a recording whose transcript differs
            suggestion = r.get("suggested", "")
            exp, self.use["transcript"] = section(title, "issue", "; ".join(r["issues"]))
            with exp:
                if self.staging or not clip.transcript.strip():
                    ui.label("Suggested by Whisper — adjust anything it got wrong").classes(_LBL)
                else:
                    ui.label("YOURS").classes(_LBL)
                    ui.label(clip.transcript).classes("text-[#999] font-mono text-[11px] [overflow-wrap:anywhere]")
                    ui.label("WHISPER HEARS — edit before accepting").classes(_LBL)
                    self._diff(clip.transcript, suggestion)
                self.ctl["text"] = self._textarea(suggestion)
                self._filler_note()
            return
        checked = r is not None or (self.generated and words is not None)
        exp, self.use["transcript"] = section(title, "ok" if checked else "unchecked", "")
        with exp:
            if r is not None:
                ui.label(f"Matches what Whisper hears ({r['wer']:.0%} of words differ).").classes(_DIM)
            elif self.generated and words is not None:
                ui.label("Says exactly its script.").classes(_DIM)
            self.ctl["text"] = self._textarea(clip.transcript)
            self._tick_on_edit(self.ctl["text"], "transcript")
            self._filler_note()

    def _duplicates(self):
        other = [i for i in self.audit["issues"] if i.startswith(("duplicate", "noisy"))]
        exp, _ = section("DUPLICATES & BACKGROUND", "issue" if other else "ok", "; ".join(other), tickable=False)
        with exp:
            if not other:
                ui.label(f"Not a repeat of another script · speech is {self.audit['snr_db']:.0f} dB above the "
                         "background.").classes(_DIM)
            else:
                ui.label("Nothing to apply here — delete the clip if it's a repeat or too noisy.").classes(_DIM)

    def _scores(self):
        """Information only: the sample platter's score rose for this one clip, against the recordings."""
        from faily.modules import sample_platter as SP
        from faily.ui import platter_palette as PP
        from faily.ui.score_view import score_bars

        r = self.sug["scores"] or {}
        if r.get("skipped"):
            exp, _ = section("SCORES", "unchecked", "", tickable=False)
            with exp:
                ui.label(f"Not scored: {r['skipped']}.").classes(_DIM)
            return
        f, acc = r.get("fit") or {}, r.get("accent") or {}
        flags = acc.get("flags") or []
        overall = f.get("overall")
        low = r.get("inflated") and overall is not None and overall < SP.CLIP_ATTENTION
        bits = ([f"overall {overall:.0f}"] if overall is not None else []) + (
            [f"accent: {len(flags)} flagged"] if flags else [])
        exp, _ = section("SCORES", "issue" if (r.get("inflated") and (low or flags)) else "ok",
                         " · ".join(bits), tickable=False)
        with exp:
            W = SP.current_weights()
            with ui.row().classes("w-full items-start gap-4 flex-nowrap"):
                ui.html(PP.rose_svg(f, 116, weights=PP.EQUAL_WEIGHTS), sanitize=False).style("line-height:0").tooltip(
                    "Every score as an equal slice; the middle number is the overall, weighted by your score lights")
                with ui.column().classes("flex-grow min-w-0 gap-1"):
                    score_bars(f, r.get("summary") or {}, r.get("target") or {}, W)
            if r.get("issues"):
                ui.label("⚠ " + "; ".join(r["issues"])).classes("text-amber-400 font-mono text-[10px]")
            if r.get("inflated"):
                self._accent_rows(acc)
            else:
                ui.label("A recording: scored for information — the recordings are the yardstick, so this shows how "
                         "typical the clip is of them (no accent check: their accent is the target).").classes(_DIM + " leading-snug")
            ui.label("The same scores as a sample platter node, measured on this one clip with your current weights. One "
                     "clip is a small sample — melody, pace and accent swing more than over a platter's lines.").classes(
                "text-[#555] font-mono text-[9px] leading-snug")

    def _accent_rows(self, r: dict):
        from faily.modules.accent import MARKERS
        if r.get("skipped"):
            ui.label(f"Accent not checked: {r['skipped']}.").classes(_DIM)
            return
        for f in r.get("flags") or []:
            ui.label("⚠ " + f).classes("text-amber-300 font-mono text-[10px] leading-snug")
        with ui.grid(columns="96px 60px 60px").classes("gap-x-2 gap-y-0 items-center"):
            for h in ("ACCENT", "THIS CLIP", (r.get("ref_label") or "BASE").upper()[:8]):
                ui.label(h).classes("text-[#555] font-mono text-[9px] tracking-widest")
            for k, m in MARKERS.items():
                row = (r.get("rows") or {}).get(k) or {}
                if row.get("value") is None and row.get("ref") is None:
                    continue
                ui.label(m["label"]).classes(("text-amber-300" if row.get("flag") else "text-[#aaa]")
                                             + " font-mono text-[10px]").tooltip(m["what"])
                for v in (row.get("value"), row.get("ref")):
                    ui.label("–" if v is None else f"{v:.0f}").classes("text-[#ddd] font-mono text-[10px]")
        ui.label(f"Marker words in this line: {', '.join(w.lower() for w in r.get('words', []))} — compared with "
                 f"{r.get('ref_label', 'the base voice')} saying the same line (General American).").classes(
            _DIM + " leading-snug")

    @staticmethod
    def _diff(a: str, b: str):
        ui.html("&nbsp;".join(
            f'<span style="color:{"#aaa" if kind == "same" else "#f59e0b"}">{html.escape(w)}</span>'
            for w, kind in K.diff_words(a, b)
        ), sanitize=False).classes("font-mono text-[11px] [overflow-wrap:anywhere]")

    @staticmethod
    def _textarea(value: str):
        return ui.textarea(value=value).props("outlined dense dark autogrow").classes("w-full font-mono text-[12px]")

    def _filler_note(self):
        if K.has_filler(self.clip.transcript):
            ui.label("Your text has “um”/“uh” that Whisper leaves out — keep them if they're real.").classes(_DIM)

    # ── reading back ─────────────────────────────────────────────────────────
    def audio_args(self) -> tuple[float, float, float | None, tuple]:
        """(gain_db, trim_start, trim_end or None, mute ranges) from the ticked sections."""
        gain = (self.ctl["gain"].value or 0.0) if self.use["volume"].value else 0.0
        mute = tuple(self.ctl["slices"].ranges()) if self.use["slices"].value else ()
        if self.use["trim"].value:
            reg = self.ctl["region"]
            if reg.start > 0.005 or reg.end < reg.duration - 0.005:      # the whole clip is not a trim
                return gain, reg.start, reg.end, mute
        return gain, 0.0, None, mute

    def transcript(self) -> str | None:
        """The text to save if TRANSCRIPT is ticked (may be ""), else None."""
        if not self.use["transcript"].value:
            return None
        return (self.ctl["text"].value or "").strip()

    def fade_for(self, t1: float | None):
        """Smooth edges for an inflated clip's cut, only inside the cushion past the words."""
        tr = (self.audit or {}).get("trim") or self.sug.get("trim") or {}
        if not self.generated or "speech_start" not in tr:
            return None
        fin = tr["fade"][0] if tr.get("fade") else 0.015
        fout = tr["fade"][1] if tr.get("fade") else 0.06
        end = t1 if t1 is not None else tr["duration"]
        return (fin, max(min(fout, end - tr["speech_end"]), 0.005))
