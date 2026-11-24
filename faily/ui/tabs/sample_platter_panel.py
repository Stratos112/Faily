"""Sample platter panel — the Data Inflation wizard's first step.

Samples a grid of zero-shot setups (modules/sample_platter.py) on the same few lines, scores
each against the character's real recordings, and lists them best-first. For each setup it
says what a Piper model trained on those clips would inherit, which source should teach each
lockable part of the model (these clips / the base voice / the recordings), and a staged
training recipe built from that. USE THESE SETTINGS loads the setup into the wizard and moves
on; REFINE samples the settings around a setup. A run keeps going if the wizard is minimized
or closed; the last platter is saved and shows again next time.
"""
from __future__ import annotations

from typing import Callable

from nicegui import background_tasks, ui

from faily.core.characters import CHARACTERS_DIR
from faily.modules import sample_platter as SP
from faily.modules.inflation import load_script_bank
from faily.modules.vc import BACKENDS
from faily.ui.components import bind_play, output_url, show_error

_LBL = "text-[#444] font-mono text-[10px] tracking-widest"
_RUNS: dict[str, dict] = {}            # char -> {"cancel": [bool], "listeners": set(), "state": dict}  while a run is going
_ASPECT_LABEL = {"pronunciation": "PRONUNCIATION", "rhythm": "RHYTHM", "timbre": "TIMBRE"}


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


def _match_text(v: str, base_label: str) -> str:
    return "learn it" if v == "reference" else f"lock to {base_label}"


def build_platter_panel(char_name: str, has_transcripts: bool,
                        on_use: Callable[[str, float, float], None]) -> Callable[[], None]:
    """Draws the platter into the current container. on_use(backend, param1, param2) loads a setup
    into the wizard. Returns detach(): stop drawing a running platter into this panel (call it when
    the wizard closes; the run itself goes on and saves its results)."""
    # while a run is going, share its live state (the copy on disk lags a setup behind)
    state: dict = _RUNS[char_name]["state"] if char_name in _RUNS else (SP.load_state(char_name) or {})
    backends = SP.available_backends(has_transcripts)
    _size = [state.get("size") or "quick"]
    _picked = {b: [True] for b in backends}
    _sort = ["overall"]

    ui.label(
        "Each setup speaks the same few lines in this character's voice and is scored against the "
        "character's REAL recordings. One clip can sound fine and still train a flat, hissy or mumbly "
        "voice — a model learns the habits shared by hundreds of clips — so each setup also says what a "
        "model trained on it would inherit, and how to train around that. Sample QUICK, REFINE around the "
        "best, then USE it."
    ).classes("text-[#666] font-mono text-[10px] leading-snug")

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
    finish_box = ui.row().classes("w-full")
    target_box = ui.column().classes("w-full gap-1")
    with ui.row().classes("w-full items-center gap-2"):
        ui.label("SORT BY").classes(_LBL)
        ui.select({"overall": "OVERALL", **SP.FIT_LABELS}, value="overall",
                  on_change=lambda e: (_sort.__setitem__(0, e.value), _render())).props(
            "dense outlined dark options-dense").classes("w-40 font-mono text-[10px]")
        lines_lbl = ui.label("").classes("text-[#555] font-mono text-[10px] flex-grow")
    rows = ui.column().classes("w-full gap-2 flex-nowrap overflow-y-auto pr-1").style("max-height:52vh")

    # ── rendering ───────────────────────────────────────────────────────────
    def _update_eta():
        configs = SP.grid_configs(_size[0], [b for b in backends if _picked[b][0]])
        n = SP.SIZES[_size[0]]["lines"]
        eta_lbl.set_text(f"{len(configs)} setups × {n} lines · {_fmt_eta(SP.estimate_seconds(configs, n, state))}")

    size_toggle.on_value_change(lambda e: (_size.__setitem__(0, e.value), _update_eta()))

    def _play_buttons(clips: list[dict]):
        lines = state.get("lines") or []
        with ui.row().classes("gap-1 items-center flex-wrap"):
            for cl in clips:
                if not cl.get("path"):
                    ui.label(f"{cl['line'] + 1}: failed").classes("text-red-400 font-mono text-[9px]").tooltip(
                        cl.get("error", ""))
                    continue
                p = CHARACTERS_DIR / char_name / cl["path"]
                b = ui.button(f"{cl['line'] + 1}", icon="play_arrow").props("flat dense size=sm color=grey-5 no-caps")
                tip = f"“{lines[cl['line']]['text']}”" if cl["line"] < len(lines) else ""
                if cl.get("cer") is not None:
                    tip += f" · {cl['cer']}% character errors"
                if cl.get("issues"):
                    tip += " · ⚠ " + "; ".join(cl["issues"])
                b.tooltip(tip)
                if p.exists():
                    bind_play(b, url=output_url(p))

    def _render_target():
        target_box.clear()
        t = state.get("target") or {}
        if not t:
            return
        rec = state.get("recordings") or {}
        with target_box:
            with ui.row().classes("w-full items-center gap-3 px-3 py-2 rounded border border-[#1e2a1e] bg-[#0b120b] flex-wrap"):
                mins = f", {rec['minutes']} min" if rec.get("minutes") is not None else ""
                ui.label(f"THE RECORDINGS ({t.get('n_clips', '?')} clips{mins})").classes(
                    "text-emerald-500 font-mono text-[10px] tracking-widest")
                for txt in (f"pitch {t.get('pitch') or '?'} Hz", f"range {t.get('pitch_range') or '?'} st",
                            f"{t.get('wps') or '?'} words/s", f"s-sounds {t.get('sib') if t.get('sib') is not None else '?'} dB",
                            f"creak {t.get('creak') if t.get('creak') is not None else '?'}%",
                            f"clarity {t.get('cer') if t.get('cer') is not None else '?'}% errors"):
                    ui.label(txt).classes("text-[#9a9] font-mono text-[10px]")
                if rec and not (rec.get("clear") and rec.get("enough")):
                    why = []
                    if not rec.get("clear"):
                        why.append(f"mumbly ({rec.get('cer')}% errors; clear is ≤{SP.RECORDINGS_CLEAR_CER:.0f}%)")
                    if not rec.get("enough"):
                        why.append(f"short (under {SP.RECORDINGS_ENOUGH_MIN:.0f} min)")
                    ui.label("→ too " + " and ".join(why) + " to teach a model directly").classes(
                        "text-amber-500 font-mono text-[10px]")
            base = state.get("base")
            if base and base.get("status") == "done":
                bf = base.get("fit") or {}
                with ui.row().classes("w-full items-center gap-3 px-3 py-2 rounded border border-[#1e1e2a] bg-[#0b0b12] flex-wrap"):
                    ui.label(f"BASE VOICE — {base['label']}").classes("text-indigo-300 font-mono text-[10px] tracking-widest")
                    ui.label("what locking a part keeps").classes("text-[#557] font-mono text-[9px]")
                    for k in ("clarity", "melody", "pace", "creak"):
                        v = bf.get(k)
                        ui.label(f"{SP.FIT_LABELS[k]} {v if v is not None else '–'}").classes(
                            f"{_tone(v)} font-mono text-[10px]").tooltip(_raw(k, base.get("summary") or {}, t, bf))
                    _play_buttons(base.get("clips") or [])

    def _render_strategy(c: dict):
        t, base = state.get("target") or {}, state.get("base")
        rec = state.get("recordings") or {"clear": True, "enough": True}
        base_label = (base or {}).get("label") or "the base voice"
        inh = SP.inherits(c.get("summary") or {}, c.get("fit") or {}, t)
        ui.label("A MODEL TRAINED MOSTLY ON THESE CLIPS WOULD…").classes(_LBL)
        if not inh:
            ui.label("…sound like the recordings on every measure here — nothing stands out.").classes(
                "text-emerald-400 font-mono text-[10px]")
        for x in inh:
            with ui.row().classes("items-start gap-2 flex-nowrap"):
                ui.label("●").classes(("text-red-400" if x["severity"] == "strong" else "text-amber-400") + " text-[10px]")
                ui.label(x["text"]).classes("text-[#aaa] font-mono text-[10px] leading-snug")
        teach = SP.teachers(c, base, rec)
        ui.label("WHO SHOULD TEACH EACH PART OF THE MODEL").classes(_LBL + " mt-2")
        with ui.grid(columns="120px 90px 90px 110px 1fr").classes("w-full gap-x-3 gap-y-1 items-center"):
            for h in ("PART", "THESE CLIPS", base_label.upper()[:12], "RECORDINGS", "→ BEST TEACHER"):
                ui.label(h).classes("text-[#555] font-mono text-[9px] tracking-widest")
            for a, v in teach.items():
                ui.label(_ASPECT_LABEL[a]).classes("text-[#999] font-mono text-[10px]")
                ui.label("–" if v["setup"] is None else f"{v['setup']:.0f}").classes(f"{_tone(v['setup'])} font-mono text-[10px]")
                ui.label("–" if v["base"] is None else f"{v['base']:.0f}").classes(f"{_tone(v['base'])} font-mono text-[10px]")
                ui.label(v["recordings"]).classes(
                    ("text-emerald-400" if v["recordings"] == "ok" else "text-amber-500") + " font-mono text-[10px]")
                best = {"setup": "these clips", "base": f"lock to {base_label}", "recordings": "the recordings"}[v["best"]]
                ui.label(best + ("  (weak)" if v.get("weak") else "")).classes(
                    ("text-red-400" if v.get("weak") else "text-white") + " font-mono text-[10px] font-bold").tooltip(v["why"])
        ui.label("SUGGESTED TRAINING").classes(_LBL + " mt-2")
        for st in SP.recipe(c, base, rec, base_label):
            with ui.column().classes("w-full gap-0 pl-2 border-l border-[#2a2a2a]"):
                ui.label(st["title"]).classes("text-[#ddd] font-mono text-[10px] font-bold")
                ui.label(f"data: {st['data']}  ·  learning rate {st['lr']:.0e}  ·  ~{st['epochs']} epochs").classes(
                    "text-[#999] font-mono text-[10px]")
                ui.label("  ·  ".join(f"{_ASPECT_LABEL[a].lower()}: {_match_text(m, base_label)}"
                                      for a, m in st["match"].items())).classes("text-[#999] font-mono text-[10px]")
                ui.label(st["why"]).classes("text-[#666] font-mono text-[10px] leading-snug")
                for w in st.get("warnings", []):
                    ui.label("⚠ " + w).classes("text-red-400 font-mono text-[10px] leading-snug")
        ui.label("These rules come from one character's experiments (eg2); treat them as a starting point.").classes(
            "text-[#444] font-mono text-[9px] mt-1")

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
        finish_box.clear()
        if state and char_name not in _RUNS and any(c.get("status") == "pending" for c in state.get("configs", [])):
            with finish_box:
                ui.button("FINISH THE UNSAMPLED SETUPS", on_click=lambda: _launch()).props("flat dense color=amber size=sm")
        with rows:
            if not configs:
                ui.label("No platter yet — pick a size and SAMPLE (or skip this step and choose by hand).").classes(
                    "text-[#555] font-mono text-[10px]")
            first = True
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
                        with ui.row().classes("w-full gap-3 flex-wrap items-center"):
                            for k in SP.FIT_WEIGHTS:
                                v = f.get(k)
                                ui.label(f"{SP.FIT_LABELS[k]} {v if v is not None else '–'}").classes(
                                    f"{_tone(v)} font-mono text-[10px]").tooltip(f"{_raw(k, s, t, f)} — {SP.FIT_HELP[k]}")
                    if c.get("clips"):
                        _play_buttons(c["clips"])
                    if done and t:
                        with ui.expansion("WHAT IT WOULD TEACH · HOW TO TRAIN ON IT", value=first).props(
                                "dense header-class='text-[#888] font-mono text-[10px] px-0'").classes("w-full"):
                            _render_strategy(c)
                        first = False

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
            if kind in ("target", "base"):
                _render_target()
                _refresh_status("Sampling…")
            elif kind == "clip":
                _refresh_status(f"Sampling {info['config']['label']} — {info['done']}/{info['total']} clips",
                                info["done"] / max(info["total"], 1))
            elif kind in ("config", "error", "end"):
                _render()
                _refresh_status("Done." if kind == "end" else "", None)
        except RuntimeError:
            pass                                   # this panel's page is gone; the run continues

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
                    _refresh_status("Stopped — FINISH THE UNSAMPLED SETUPS to carry on." if stopped else "Done.")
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
        ui.notify(f"Using {cfg['label']}", type="positive", timeout=3000)

    if char_name in _RUNS:                       # a run started earlier (wizard closed and reopened): follow it
        _RUNS[char_name]["listeners"].add(_listener)

    def detach():
        run = _RUNS.get(char_name)
        if run:
            run["listeners"].discard(_listener)

    _update_eta()
    _render_target()
    _render()
    _refresh_status("Sampling…" if char_name in _RUNS else (
        "Last platter: " + state.get("created", "").replace("T", " ") if state else ""))
    return detach
