"""Sample platter dialog — opened from the Data Inflation wizard's backend step.

Samples a grid of zero-shot setups (modules/sample_platter.py) on the same few lines, scores
each against the character's real recordings, and lists them best-first with play buttons,
every score part, USE THESE SETTINGS (loads the setup into the wizard) and REFINE (samples
the settings around a setup). Runs keep going if the dialog is closed; the last platter is
saved and reopens as it was.
"""
from __future__ import annotations

import asyncio
from typing import Callable

from nicegui import background_tasks, ui

from faily.core.characters import CHARACTERS_DIR
from faily.modules import sample_platter as SP
from faily.modules.inflation import load_script_bank
from faily.modules.vc import BACKENDS
from faily.ui.components import bind_play, output_url, overlay_host, show_error

_LBL = "text-[#444] font-mono text-[10px] tracking-widest"
_RUNS: dict[str, dict] = {}            # char -> {"cancel": [bool], "listeners": set(), "state": dict}  while a run is going


def _tone(v: float | None) -> str:
    if v is None:
        return "text-[#444]"
    return "text-emerald-400" if v >= 75 else "text-amber-400" if v >= 50 else "text-red-400"


def _fmt_eta(sec: float) -> str:
    m = round(sec / 60)
    return f"~{m} min" if m >= 1 else "<1 min"


def _raw(part: str, s: dict, t: dict, f: dict) -> str:
    """What a part's score came from, for its tooltip: this setup's value vs. the recordings'."""
    def pair(key, unit, fmt="{:.1f}"):
        a, b = s.get(key), t.get(key)
        fa = fmt.format(a) if a is not None else "?"
        fb = fmt.format(b) if b is not None else "?"
        return f"{fa} {unit} (recordings {fb} {unit})"
    return {
        "clarity": f"{s.get('cer', '?')}% character errors (recordings {t.get('cer', '?')}% — shown, not a target)",
        "match": f"spectrum match {f.get('voice_match', '?')}% (recordings vs themselves {t.get('match_ceiling', '?')}%)",
        "melody": "pitch range " + pair("pitch_range", "semitones"),
        "sibilance": "s-sounds " + pair("sib", "dB under the vowels"),
        "pitch": "median pitch " + pair("pitch", "Hz", "{:.0f}"),
        "pace": pair("wps", "words/s", "{:.2f}"),
        "creak": "creak " + pair("creak", "% of voiced frames"),
        "reliability": "clips usable as training data (hover a clip for what went wrong with it)",
    }.get(part, "")


def open_sample_platter(char_name: str, has_transcripts: bool,
                        on_use: Callable[[str, float, float], None]) -> None:
    """on_use(backend, param1, param2) — load a setup into the wizard (the dialog closes)."""
    # while a run is going, share its live state (the copy on disk lags a setup behind)
    state: dict = _RUNS[char_name]["state"] if char_name in _RUNS else (SP.load_state(char_name) or {})
    host = overlay_host() or ui.context.slot.parent
    backends = SP.available_backends(has_transcripts)
    _size = [state.get("size") or "quick"]
    _picked = {b: [True] for b in backends}
    _sort = ["overall"]

    with host, ui.dialog().props("maximized=false").classes("w-full max-w-6xl") as dlg, ui.card().classes(
        "bg-[#0d0d0d] border border-[#252525] w-full gap-3 p-5"
    ):
        with ui.row().classes("w-full items-center gap-2"):
            ui.label(f"SAMPLE PLATTER — {char_name}").classes("text-white font-mono text-xs tracking-widest flex-grow")
            ui.button(icon="close", on_click=dlg.close).props("flat dense round color=grey").tooltip(
                "Close — a running platter keeps going; reopen it from the backend step")
        ui.label(
            "Every setup speaks the same few lines in this character's voice and is scored against the "
            "character's REAL recordings. Clips that each sound fine can still train a flat, hissy or "
            "mumbly voice, so this shows where they differ. Sample QUICK, then REFINE around the best."
        ).classes("text-[#555] font-mono text-[10px] leading-snug")

        # ── controls ────────────────────────────────────────────────────────
        with ui.row().classes("w-full items-center gap-4 flex-wrap"):
            size_toggle = ui.toggle({k: v["label"] for k, v in SP.SIZES.items()}, value=_size[0]).props(
                "dense no-caps unelevated toggle-color=amber text-color=grey-6")
            for b in backends:
                ui.checkbox(BACKENDS[b]["label"], value=True,
                            on_change=lambda e, b=b: (_picked[b].__setitem__(0, bool(e.value)), _update_eta())
                            ).props("dense color=amber").classes("text-[#888] font-mono text-[10px]")
            eta_lbl = ui.label("").classes("text-[#666] font-mono text-[10px] flex-grow")
            start_btn = ui.button("SAMPLE", icon="restaurant", on_click=lambda: _start()).props(
                "color=amber unelevated dense").classes("font-mono tracking-widest")
            stop_btn = ui.button("STOP", on_click=lambda: _stop()).props("flat dense color=negative")
        status_lbl = ui.label("").classes("text-[#888] font-mono text-[10px]")
        bar = ui.linear_progress(value=0, show_value=False).props("color=amber track-color=grey-10")

        target_box = ui.column().classes("w-full gap-1")
        with ui.row().classes("w-full items-center gap-2"):
            ui.label("SORT BY").classes(_LBL)
            ui.select({"overall": "OVERALL", **SP.FIT_LABELS}, value="overall",
                      on_change=lambda e: (_sort.__setitem__(0, e.value), _render())).props(
                "dense outlined dark options-dense").classes("w-40 font-mono text-[10px]")
            lines_lbl = ui.label("").classes("text-[#555] font-mono text-[10px] flex-grow")
        rows = ui.column().classes("w-full gap-2 flex-nowrap overflow-y-auto pr-1").style("max-height:58vh")

    # ── rendering ───────────────────────────────────────────────────────────
    def _update_eta():
        configs = SP.grid_configs(_size[0], [b for b in backends if _picked[b][0]])
        n = SP.SIZES[_size[0]]["lines"]
        eta_lbl.set_text(f"{len(configs)} setups × {n} lines · {_fmt_eta(SP.estimate_seconds(configs, n, state))}")

    size_toggle.on_value_change(lambda e: (_size.__setitem__(0, e.value), _update_eta()))

    def _render_target():
        target_box.clear()
        t = state.get("target") or {}
        if not t:
            return
        with target_box, ui.row().classes("w-full items-center gap-3 px-3 py-2 rounded border border-[#1e2a1e] bg-[#0b120b] flex-wrap"):
            ui.label(f"THE RECORDINGS ({t.get('n_clips', '?')} clips)").classes("text-emerald-500 font-mono text-[10px] tracking-widest")
            for txt in (f"pitch {t.get('pitch') or '?'} Hz", f"range {t.get('pitch_range') or '?'} st",
                        f"{t.get('wps') or '?'} words/s", f"s-sounds {t.get('sib') if t.get('sib') is not None else '?'} dB",
                        f"creak {t.get('creak') if t.get('creak') is not None else '?'}%",
                        f"clarity {t.get('cer') if t.get('cer') is not None else '?'}% errors"):
                ui.label(txt).classes("text-[#9a9] font-mono text-[10px]")

    def _render():
        rows.clear()
        lines = state.get("lines") or []
        lines_lbl.set_text(" · ".join(f"{i + 1}: “{l['text']}”" for i, l in enumerate(lines)))
        configs = SP.ranked(state)
        if _sort[0] != "overall":
            done = [c for c in configs if c.get("status") == "done"]
            done.sort(key=lambda c: -((c.get("fit") or {}).get(_sort[0]) or -1))
            configs = done + [c for c in configs if c.get("status") != "done"]
        t = state.get("target") or {}
        with rows:
            if not configs:
                ui.label("No platter yet — pick a size and SAMPLE.").classes("text-[#555] font-mono text-[10px]")
            for rank, c in enumerate(configs, 1):
                f, s = c.get("fit") or {}, c.get("summary") or {}
                done = c.get("status") == "done"
                with ui.column().classes("w-full gap-1 px-3 py-2 rounded border border-[#1e1e1e] bg-[#0f0f0f]"):
                    with ui.row().classes("w-full items-center gap-3 flex-nowrap"):
                        ui.label(f"#{rank}" if done else "·").classes("text-[#555] font-mono text-[10px] w-6 shrink-0")
                        ui.label(c["label"]).classes("text-[#ccc] font-mono text-[11px] flex-grow")
                        if c.get("origin", "").startswith("refine"):
                            ui.label("refined").classes("text-[#666] font-mono text-[9px]")
                        if done:
                            ui.label(f"{f.get('overall', '?')}").classes(
                                f"{_tone(f.get('overall'))} font-mono text-sm font-bold").tooltip(
                                "Overall fit, 0-100: weighted " + ", ".join(
                                    f"{SP.FIT_LABELS[k].lower()} {int(w * 100)}%" for k, w in SP.FIT_WEIGHTS.items()))
                            if c.get("gen_seconds_per_clip"):
                                ui.label(f"{c['gen_seconds_per_clip']} s/clip").classes("text-[#555] font-mono text-[9px]")
                            ui.button("REFINE", on_click=lambda c=c: _refine(c)).props(
                                "flat dense color=grey-5 size=sm").tooltip(
                                "Sample the settings just around this one (each nudged down and up)")
                            ui.button("USE THESE SETTINGS", on_click=lambda c=c: _use(c)).props(
                                "unelevated dense color=amber size=sm")
                        else:
                            ui.label({"pending": "waiting", "running": "sampling…"}.get(c.get("status"), c.get("status", ""))).classes(
                                "text-[#666] font-mono text-[10px]")
                    if c.get("status") == "error":
                        ui.label(c.get("error", "")[-200:]).classes("text-red-400 font-mono text-[9px]")
                    if done:
                        with ui.row().classes("w-full gap-3 flex-wrap"):
                            for k in SP.FIT_WEIGHTS:
                                v = f.get(k)
                                ui.label(f"{SP.FIT_LABELS[k]} {v if v is not None else '–'}").classes(
                                    f"{_tone(v)} font-mono text-[10px]").tooltip(f"{_raw(k, s, t, f)} — {SP.FIT_HELP[k]}")
                    clips = c.get("clips") or []
                    if clips:
                        with ui.row().classes("w-full gap-1 items-center flex-wrap"):
                            for cl in clips:
                                if not cl.get("path"):
                                    ui.label(f"{cl['line'] + 1}: failed").classes("text-red-400 font-mono text-[9px]")
                                    continue
                                p = CHARACTERS_DIR / char_name / cl["path"]
                                b = ui.button(f"{cl['line'] + 1}", icon="play_arrow").props(
                                    "flat dense size=sm color=grey-5 no-caps")
                                tip = f"“{lines[cl['line']]['text']}”" if cl["line"] < len(lines) else ""
                                if cl.get("cer") is not None:
                                    tip += f" · {cl['cer']}% character errors"
                                if cl.get("issues"):
                                    tip += " · ⚠ " + "; ".join(cl["issues"])
                                b.tooltip(tip)
                                if p.exists():
                                    bind_play(b, url=output_url(p))

    def _refresh_status(text: str = "", frac: float | None = None):
        running = char_name in _RUNS
        start_btn.set_enabled(not running)
        stop_btn.set_visibility(running)
        if text:
            status_lbl.set_text(text)
        if frac is not None:
            bar.set_value(frac)
        bar.set_visibility(running)

    # ── running ─────────────────────────────────────────────────────────────
    def _listener(kind: str, info: dict):
        try:
            if kind == "target":
                _render_target()
                _refresh_status("Sampling…")
            elif kind == "clip":
                _refresh_status(f"Sampling {info['config']['label']} — {info['done']}/{info['total']} clips",
                                info["done"] / max(info["total"], 1))
            elif kind in ("config", "error", "end"):
                _render()
                _refresh_status("Done." if kind == "end" else "", None)
        except RuntimeError:
            pass                                   # this dialog's page is gone; the run continues

    def _launch():
        run = {"cancel": [False], "listeners": {_listener}, "state": state}
        _RUNS[char_name] = run

        def emit(kind, info):
            for fn in list(run["listeners"]):
                fn(kind, info)

        async def go():
            try:
                await SP.run(char_name, state, run["cancel"], emit)
            except Exception as exc:            # noqa: BLE001
                try:
                    show_error(exc)
                except RuntimeError:
                    pass
            finally:
                _RUNS.pop(char_name, None)
                stopped = run["cancel"][0]
                emit("end", {})
                try:
                    _refresh_status("Stopped — SAMPLE again to finish the rest." if stopped else "Done.")
                except RuntimeError:
                    pass
        background_tasks.create(go())
        _refresh_status("Measuring the recordings…", 0.0)
        _render()

    def _start():
        if char_name in _RUNS:
            return
        chosen = [b for b in backends if _picked[b][0]]
        if not chosen:
            ui.notify("Pick at least one backend", type="warning")
            return
        try:
            lines = SP.pick_lines(load_script_bank(), SP.SIZES[_size[0]]["lines"])
        except FileNotFoundError as exc:
            show_error(exc)
            return
        SP.clear(char_name)
        state.clear()
        state.update(SP.new_state(char_name, _size[0], SP.grid_configs(_size[0], chosen), lines))
        SP.save_state(char_name, state)
        _render_target()
        _launch()

    def _refine(cfg: dict):
        if char_name in _RUNS:
            ui.notify("Wait for the current sampling to finish (or STOP it)", type="warning")
            return
        new = SP.refine_configs(cfg, {c["id"] for c in state.get("configs", [])})
        if not new:
            ui.notify("Its neighbours are already on the platter", type="info")
            return
        state["configs"].extend(new)
        SP.save_state(char_name, state)
        ui.notify(f"Sampling {len(new)} setups around {cfg['label']}", timeout=3000)
        _launch()

    def _stop():
        run = _RUNS.get(char_name)
        if run:
            run["cancel"][0] = True
            _refresh_status("Stopping after the current clip…")

    def _use(cfg: dict):
        on_use(cfg["backend"], cfg["p1"], cfg["p2"])
        ui.notify(f"Wizard set to {cfg['label']}", type="positive", timeout=3000)
        dlg.close()

    # an unfinished platter (closed mid-run, or the server restarted) continues where it stopped
    if char_name in _RUNS:
        _RUNS[char_name]["listeners"].add(_listener)

    def _on_hide():
        run = _RUNS.get(char_name)
        if run:
            run["listeners"].discard(_listener)     # the run goes on; this dialog stops drawing it
        dlg.delete()
    dlg.on("hide", _on_hide)
    _update_eta()
    _render_target()
    _render()
    _refresh_status("Sampling…" if char_name in _RUNS else (
        "Last platter: " + state.get("created", "").replace("T", " ") if state else ""))
    if state and char_name not in _RUNS and any(c.get("status") == "pending" for c in state.get("configs", [])):
        with target_box:
            ui.button("FINISH THE UNSAMPLED SETUPS", on_click=lambda: _launch()).props(
                "flat dense color=amber size=sm")
    dlg.open()
