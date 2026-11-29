"""Data Inflation wizard — a 5-step dialog (Sample Platter, Timbral Direction, Zero-Shot
Backend, Generate, Review & Commit) that bulk-generates zero-shot clips of a
character's own voice to inflate their reference pool before Piper training.
"""
import asyncio
import shutil
import time
from pathlib import Path
from typing import Callable

from nicegui import run as ni_run, ui

from faily.core.characters import get_ref_chain, add_ref_clip
from faily.core.model_manager import manager
from faily.modules.vc import BACKENDS
from faily.modules.inflation import (
    CATEGORIES, ScriptLine, InflatedCandidate,
    load_script_bank, sample_lines, generate_batch, used_inflated_lines,
    session_dir, save_session, load_session, clear_session, discard_session,
)
from faily.modules.importer import stage_inflated
from faily.modules import autoqualify as AQ
from faily.ui.components import section_label, show_error, model_picker, bind_play, output_url, overlay_host
from faily.ui.tabs.qualify_dialog import open_qualify_dialog
from faily.ui.tabs.sample_platter_panel import build_platter_panel
from faily.modules import sample_platter as SP

def _section_row(text: str, tip: str):
    with ui.row().classes("items-center gap-1"):
        section_label(text)
        ui.icon("info_outline", size="13px").classes("text-[#3a3a3a] cursor-help").tooltip(tip)


def _fmt_dur(seconds: float) -> str:
    return f"{seconds:.0f}s" if seconds < 60 else f"{seconds / 60:.1f}m"


# One wizard session per character. The dialog is minimized (hidden, still running) instead of
# closed when you click away, and a chip in the app header brings it back.
_SESSIONS: dict[str, dict] = {}


def commit_candidates(char_name: str, candidates: list) -> tuple[int, int]:
    """Add every ticked (accepted) candidate to the character's reference pool as inflated data, keeping
    which script category, engine and wizard run made it. Returns (added, failed)."""
    ok, failed = 0, 0
    for c in candidates:
        if not c.accepted or c.committed:
            continue
        try:
            add_ref_clip(
                char_name, c.path, transcript=" ".join(c.text.split()),
                source="inflated", category=c.category, backend=c.backend, batch=c.batch,
            )
            c.committed = True                  # a restored session must not add it a second time
            ok += 1
        except Exception:
            failed += 1
    return ok, failed


def _session_alive(sess: dict) -> bool:
    """False once the browser page that owns the wizard's dialog has been reloaded or dropped."""
    try:
        sess["dlg"].client
        return True
    except RuntimeError:
        return False


def _reopen(char_name: str) -> None:
    sess = _SESSIONS.get(char_name)
    if sess and not _session_alive(sess):
        _SESSIONS.pop(char_name, None)
        ui.notify("That inflation was lost when the page reloaded — start a new one.", type="warning")
        return
    if sess:
        sess["minimized"][0] = False
        sess["dlg"].open()


def global_inflation_chip() -> None:
    """App-header indicator for a minimized Data Inflation wizard (like the training chip)."""
    target = [None]
    btn = ui.button(on_click=lambda: target[0] and _reopen(target[0])).props(
        "flat dense no-caps icon=science").classes("font-mono text-[10px]")
    btn.set_visibility(False)

    def _refresh():
        mins = [(c, s) for c, s in _SESSIONS.items() if s["minimized"][0]]
        if not mins:
            target[0] = None
            btn.set_visibility(False)
            return
        char, sess = mins[0]
        target[0] = char
        btn.set_text(f"inflating {char}: {sess['label']()}")
        btn.props(f"color={'amber' if sess['phase'][0] == 'generating' else 'positive'}")
        btn.set_visibility(True)

    _refresh()
    ui.timer(1.5, _refresh)


def _ask_resume(host, char_name: str, on_committed: Callable[[], None], preset: dict | None, saved: dict) -> None:
    """An earlier wizard run for this character was saved but never added or discarded: offer to pick it up."""
    n = len(saved["candidates"])
    total = len(saved.get("lines") or [])
    when = time.strftime("%b %d, %H:%M", time.localtime(saved.get("saved", time.time())))
    engine = BACKENDS.get(saved.get("backend", ""), {}).get("label", saved.get("backend", "?"))
    verdicts = sum(1 for c in saved["candidates"] if c.verdict)
    with host, ui.dialog() as ask, ui.card().classes("bg-[#111] border border-[#2a2a2a] min-w-[420px] gap-3"):
        ui.label("UNFINISHED INFLATION").classes("text-amber-400 font-mono text-xs tracking-widest")
        ui.label(
            f"{n} clip{'s' if n != 1 else ''}" + (f" of {total}" if total > n else "") + f" generated with {engine} on {when} "
            f"were never added to {char_name}." + (f" {verdicts} already auto-qualified." if verdicts else "")
        ).classes("text-[#aaa] font-mono text-[11px] max-w-md")

        def go(choice):
            ask.close()
            open_inflation_dialog(char_name, on_committed, preset, resume=choice)

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=ask.close).props("flat dense color=grey")
            ui.button("DISCARD & START NEW", on_click=lambda: go("discard")).props("flat dense color=negative")
            ui.button("RESUME", icon="restore", on_click=lambda: go(saved)).props("color=amber unelevated dense")
    ask.open()


def _ask_review(host, char_name: str, on_committed: Callable[[], None], preset: dict | None, review: dict) -> None:
    """Generated clips were handed to the review screen and the page was lost before it finished: offer to
    pick the review up again (the clips, and every fix already accepted on them, are in the staging folder)."""
    from faily.modules.importer import discard_stage, touch_stage
    when = review["created"][:16].replace("T", " ")
    with host, ui.dialog() as ask, ui.card().classes("bg-[#111] border border-[#2a2a2a] min-w-[440px] gap-3"):
        ui.label("UNFINISHED REVIEW").classes("text-amber-400 font-mono text-xs tracking-widest")
        ui.label(f"{review['clips']} generated clip{'s' if review['clips'] != 1 else ''} for {char_name} (from {when}) "
                 "were being reviewed when the page was lost, and haven't been added yet. Fixes you already accepted "
                 "on them are kept.").classes("text-[#aaa] font-mono text-[11px] max-w-md")

        def resume_review():
            ask.close()
            touch_stage(review["stage"])

            def _committed(result: dict):
                ui.notify(f"{result['added']} inflated clip{'s' if result['added'] != 1 else ''} added to the reference pool",
                          type="positive", timeout=4000)
                on_committed()
            with host:
                open_qualify_dialog(review["stage"], staging={
                    "target": char_name, "is_new": False, "on_commit": _committed, "noun": "clips"})

        def discard():
            ask.close()
            discard_stage(review["stage"])
            open_inflation_dialog(char_name, on_committed, preset)

        def new_run():
            ask.close()
            open_inflation_dialog(char_name, on_committed, preset, check_reviews=False)

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=ask.close).props("flat dense color=grey")
            ui.button("DISCARD THEM", on_click=discard).props("flat dense color=negative")
            ui.button("START A NEW RUN", on_click=new_run).props("flat dense color=grey-5").tooltip(
                "Keep them for later (they're offered again next time) and start a new inflation")
            ui.button("RESUME REVIEW", icon="restore", on_click=resume_review).props("color=amber unelevated dense")
    ask.open()


def open_inflation_dialog(char_name: str, on_committed: Callable[[], None], preset: dict | None = None,
                          resume: "dict | str | None" = None, check_reviews: bool = True) -> None:
    """Open the Data Inflation wizard for char_name. on_committed() fires
    after Step 4 commits at least one candidate into the reference pool.
    preset (optional, for "generate more like this" on the REFERENCES hub):
    {"category": only draw lines from this category, "backend": start on this engine, "count": clips}.
    The wizard saves itself as it goes (see inflation.save_session). If a saved run exists this offers to
    resume it; `resume` is that choice made: a loaded session dict, or "discard"."""
    if char_name in _SESSIONS and not _session_alive(_SESSIONS[char_name]):
        _SESSIONS.pop(char_name, None)     # its page is gone (reload): the old wizard can't be shown again;
                                           # its saved clips stay on disk and are offered for resuming below
    if char_name in _SESSIONS:             # already running / minimized: bring it back, don't start over
        _reopen(char_name)
        return
    chain = get_ref_chain(char_name)
    if not chain:
        ui.notify("No ref clips — add clips in the REFERENCES tab first", type="warning")
        return

    try:
        bank = load_script_bank()
    except FileNotFoundError as exc:
        show_error(exc)
        return

    # Dialogs live under the app's overlay host, not the tab that opened them, so rebuilding a
    # tab can't delete a wizard that is minimized or still generating.
    host = overlay_host() or ui.context.slot.parent

    staging_dir = session_dir(char_name)
    if resume is None and check_reviews:
        from faily.modules.importer import unfinished_reviews
        reviews = unfinished_reviews(char_name)
        if reviews:
            _ask_review(host, char_name, on_committed, preset, reviews[0])
            return
    if resume is None:
        saved = load_session(staging_dir)
        if saved:
            _ask_resume(host, char_name, on_committed, preset, saved)
            return
    if not isinstance(resume, dict):
        discard_session(staging_dir)       # a fresh start (or the old run was thrown away)
    staging_dir.mkdir(parents=True, exist_ok=True)

    has_transcripts = any(c["transcript"].strip() for c in chain)

    # ── dialog state ─────────────────────────────────────────────────────
    preset = preset or {}
    only_cat = preset.get("category") if preset.get("category") in CATEGORIES else None
    first_backend = preset.get("backend") if preset.get("backend") in BACKENDS else "chatterbox"
    if first_backend == "f5_tts" and not has_transcripts:
        first_backend = "chatterbox"
    _weights: dict[str, list[float]] = {
        k: [(info.get("default_weight", 1.0) if only_cat is None else 1.0 if k == only_cat else 0.0)]
        for k, info in CATEGORIES.items()
    }
    _count: list[int] = [int(preset.get("count") or 200)]
    _backend: list[str] = [first_backend]
    _param1: list[float] = [BACKENDS[first_backend]["param1"]["default"]]
    _param2: list[float] = [BACKENDS[first_backend]["param2"]["default"]]
    _remembered: dict[str, tuple[float, float]] = {}      # each backend's slider values, kept while you flip between them
    _lines: list[ScriptLine] = []
    _candidates: list[InflatedCandidate] = []
    _cancel: list[bool] = [False]
    _started: list[bool] = [False]
    _minimized: list[bool] = [False]
    _phase: list[str] = ["setup"]          # setup -> generating -> review
    _use_blend: list[bool] = [True]          # generate from the sample platter's BLEND when it has members

    def _blend_members():
        st = SP.load_state(char_name) or {}
        return SP.blend_shares(st)
    if isinstance(resume, dict):           # picking up a saved run: straight to reviewing what it made
        for k, w in (resume.get("weights") or {}).items():
            if k in _weights:
                _weights[k][0] = float(w)
        _count[0] = int(resume.get("count") or _count[0])
        if resume.get("backend") in BACKENDS:
            _backend[0] = resume["backend"]
            _param1[0] = resume.get("param1", BACKENDS[_backend[0]]["param1"]["default"])
            _param2[0] = resume.get("param2", BACKENDS[_backend[0]]["param2"]["default"])
        for k, v in (resume.get("remembered") or {}).items():
            if k in BACKENDS and len(v) == 2:
                _remembered[k] = (float(v[0]), float(v[1]))
        _lines[:] = [ScriptLine(d["category"], d["text"]) for d in resume.get("lines", [])]
        _candidates[:] = resume["candidates"]
        _started[0] = True
        _phase[0] = "review"

    # wider than the other dialogs: the sample platter's palette + detail panel need the room
    with host, ui.dialog().props("persistent").classes("w-full") as dlg, ui.card().classes(
        "bg-[#0d0d0d] border border-[#252525] w-full gap-3 p-5"
    ).style("width: min(96vw, 1680px); max-width: none;"):
        with ui.row().classes("w-full items-center gap-2"):
            ui.label(f"DATA INFLATION — {char_name}").classes(
                "text-white font-mono text-xs tracking-widest flex-grow"
            )
            ui.button(icon="remove", on_click=lambda: _minimize()).props("flat dense round color=grey").tooltip(
                "Minimize — it keeps generating; bring it back from the chip in the top right"
            )
            ui.button(icon="close", on_click=lambda: _request_close()).props("flat dense round color=grey").tooltip(
                "Close and discard"
            )
        ui.label(
            "Bulk-generate zero-shot clips of this character's own voice, across a "
            "diverse script bank, to inflate the reference pool before training."
        ).classes("text-[#444] font-mono text-[10px] leading-snug")
        ui.separator().classes("opacity-20")

        def _ui_safe(fn):
            # Mirrors _do_train's dead-connection guard — a 200-clip batch can
            # run well past ten minutes; a closed browser tab shouldn't abort it.
            try:
                fn()
            except RuntimeError:
                pass

        def _save():
            """Write the run to disk (settings, script lines, every clip, ticks and verdicts)."""
            try:
                save_session(staging_dir, {
                    "phase": _phase[0], "backend": _backend[0], "param1": _param1[0], "param2": _param2[0],
                    "remembered": {k: list(v) for k, v in _remembered.items()},
                    "count": _count[0], "weights": {k: w[0] for k, w in _weights.items()},
                    "lines": [{"category": l.category, "text": l.text} for l in _lines],
                }, _candidates)
            except OSError:
                pass                                        # saving is a safety net, never a reason to stop

        _save_pending = [False]

        def _save_soon(delay: float = 3.0):
            """Save in a few seconds; bursts of changes (ticking a whole category) share one write."""
            if _save_pending[0]:
                return

            def _go():
                _save_pending[0] = False
                _save()
            try:
                _save_pending[0] = True
                asyncio.get_running_loop().call_later(delay, _go)
            except RuntimeError:
                _save_pending[0] = False
                _save()

        _platter_detach: list = [None]
        _use_setup_ref: list = [None]          # set by step 2 (it owns the backend picker and sliders)

        with ui.stepper().props("flat").classes("w-full bg-transparent") as stepper:

            # ══ STEP 0 — SAMPLE PLATTER ═════════════════════════════════
            with ui.step("Sample Platter"):
                def _platter_use(backend: str, p1: float, p2: float):
                    if _use_setup_ref[0]:
                        _use_setup_ref[0](backend, p1, p2)
                    stepper.next()

                def _platter_continue(kind: str):
                    _use_blend[0] = kind == "blend"          # "plain": choose the backend by hand on step 3
                    stepper.next()
                _platter_detach[0] = build_platter_panel(char_name, has_transcripts, _platter_use, _platter_continue)
                with ui.stepper_navigation():
                    ui.button("CONTINUE", icon="arrow_forward", on_click=lambda: _platter_detach[0].do_continue()).props(
                        "color=amber unelevated").classes("font-mono tracking-widest").tooltip(
                        "With the blend if it has members, else the selected configuration — same as the button at the top")
                    ui.button("SKIP — CHOOSE BY HAND", on_click=lambda: _platter_continue("plain")).props(
                        "flat color=grey").tooltip("Go on without the platter; pick the backend and settings yourself in step 3")

            # ══ STEP 1 — TIMBRAL DIRECTION ══════════════════════════════
            with ui.step("Timbral Direction"):
                _section_row(
                    "TOTAL CLIPS",
                    "How many clips to generate this run. Generation time depends on "
                    "the backend — roughly 15-30+ minutes for 200 clips.",
                )
                with ui.row().classes("w-full items-center gap-3"):
                    count_lbl = ui.label(str(_count[0])).classes(
                        "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                    )
                    def _on_count(e):
                        _count[0] = int(e.value)
                        count_lbl.set_text(str(int(e.value)))
                    ui.slider(min=20, max=2000, step=10, value=_count[0], on_change=_on_count).classes(
                        "flex-grow"
                    ).props("color=amber")

                ui.separator().classes("my-1 opacity-10")
                ui.label("CATEGORY WEIGHTS").classes(
                    "text-[#444] font-mono text-[10px] tracking-widest"
                )
                ui.label(
                    "0 excludes a category entirely. Higher values draw more of that "
                    "category's lines relative to the others."
                ).classes("text-[#333] font-mono text-[9px] leading-snug mb-1")

                for key, info in CATEGORIES.items():
                    _section_row(info["label"], info["desc"])
                    with ui.row().classes("w-full items-center gap-3"):
                        w_lbl = ui.label(f"{_weights[key][0]:.2f}").classes(
                            "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                        )
                        def _on_weight(e, k=key, lbl=w_lbl):
                            _weights[k][0] = float(e.value)
                            lbl.set_text(f"{e.value:.2f}")
                        ui.slider(
                            min=0.0, max=2.0, step=0.05, value=_weights[key][0], on_change=_on_weight,
                        ).classes("flex-grow").props("color=amber")

                def _go_step2():
                    if all(w[0] <= 0 for w in _weights.values()):
                        ui.notify("At least one category needs a weight above 0", type="warning")
                        return
                    stepper.next()

                with ui.stepper_navigation():
                    ui.button("NEXT", on_click=_go_step2).props("color=amber unelevated")

            # ══ STEP 2 — ZERO-SHOT BACKEND ══════════════════════════════
            with ui.step("Zero-Shot Backend"):
                _section_row(
                    "BACKEND",
                    "Which zero-shot model generates the clips, using this character's "
                    "own reference audio as the voice to clone.",
                )
                backend_opts = {k: dict(v) for k, v in BACKENDS.items()}
                if not has_transcripts:
                    backend_opts["f5_tts"]["available"] = False
                    backend_opts["f5_tts"]["unavailable_label"] = "no transcripts"
                    backend_opts["f5_tts"]["desc"] += (
                        "  [unavailable — this character has no transcribed reference "
                        "clips, which F5-TTS requires]"
                    )

                with ui.row().classes("w-full items-center gap-2 px-3 py-2 rounded border border-[#2a2410] bg-[#110e05]"):
                    ui.label(
                        "Not sure which backend or settings? The sample platter (first step) compares a spread "
                        "of configurations against this character's recordings and suggests how to train on them."
                    ).classes("text-[#888] font-mono text-[10px] leading-snug flex-grow")
                    ui.button("← SAMPLE PLATTER", icon="restaurant",
                              on_click=lambda: stepper.set_value("Sample Platter")).props(
                        "outline dense color=amber").classes("font-mono shrink-0")

                blend_box = ui.column().classes("w-full gap-1")
                picker_box = ui.column().classes("w-full gap-1")
                params_col = ui.column().classes("w-full gap-4 mt-2")

                def _render_blend_box():
                    """The platter's BLEND, if it has members: generate from it (default) or from one backend."""
                    blend_box.clear()
                    members = _blend_members()
                    if not members:
                        return
                    with blend_box, ui.column().classes(
                            "w-full gap-1 px-3 py-2 rounded border border-[#3a2f10] bg-[#141005]"):
                        with ui.row().classes("w-full items-center gap-2"):
                            ui.switch("GENERATE FROM THE BLEND", value=_use_blend[0],
                                      on_change=lambda e: (_use_blend.__setitem__(0, bool(e.value)), _render_blend_box())
                                      ).props("dense color=amber").classes("font-mono text-[11px] text-amber-300")
                        ui.label("  ·  ".join(f"{c['label']} — {sh * 100:.0f}%" for c, sh in members)).classes(
                            "text-[#ccc] font-mono text-[10px] leading-snug")
                        ui.label("Every script category is split across these by their share (set on the Sample Platter's "
                                 "BLEND bucket)." if _use_blend[0] else
                                 "Off: the single backend and settings below are used instead.").classes(
                            "text-[#777] font-mono text-[10px]")
                    picker_box.set_visibility(not _use_blend[0])
                    params_col.set_visibility(not _use_blend[0])

                def _rebuild_params(values: tuple[float, float] | None = None):
                    params_col.clear()
                    cfg = BACKENDS[_backend[0]]
                    with params_col:
                        for i, (p, pval) in enumerate(((cfg["param1"], _param1), (cfg["param2"], _param2))):
                            pval[0] = values[i] if values else p["default"]
                            _section_row(p["label"], p["tooltip"])
                            with ui.row().classes("w-full items-center gap-3"):
                                lbl = ui.label(f"{pval[0]:.2f}" if p["step"] < 1 else str(int(pval[0]))).classes(
                                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                                )
                                def _on_change(e, pval=pval, lbl=lbl, step=p["step"]):
                                    pval[0] = e.value
                                    _remembered[_backend[0]] = (_param1[0], _param2[0])
                                    _save_soon()
                                    lbl.set_text(f"{e.value:.2f}" if step < 1 else str(int(e.value)))
                                ui.slider(
                                    min=p["min"], max=p["max"], step=p["step"],
                                    value=pval[0], on_change=_on_change,
                                ).classes("flex-grow").props("color=amber")
                    _remembered[_backend[0]] = (_param1[0], _param2[0])

                def _on_backend(key: str):
                    _remembered[_backend[0]] = (_param1[0], _param2[0])      # keep what was set on the one we're leaving
                    _backend[0] = key
                    _rebuild_params(_remembered.get(key))                  # back to its own values, defaults the first time
                    _save_soon()

                def _build_picker():
                    picker_box.clear()
                    with picker_box:
                        model_picker(backend_opts, _backend[0], _on_backend)

                def _use_setup(backend: str, p1: float, p2: float):
                    """USE THESE SETTINGS from the sample platter: select that backend with those values (and use it
                    on its own — a single configuration picked on purpose beats the blend)."""
                    _use_blend[0] = False
                    _backend[0] = backend
                    _build_picker()
                    _rebuild_params((p1, p2))
                    _save_soon()

                _use_setup_ref[0] = _use_setup
                stepper.on_value_change(lambda e: _render_blend_box() if e.value == "Zero-Shot Backend" else None)
                _build_picker()
                _rebuild_params((_param1[0], _param2[0]) if isinstance(resume, dict) else None)

                with ui.stepper_navigation():
                    ui.button("BACK", on_click=stepper.previous).props("flat color=grey")
                    ui.button(
                        "GENERATE", on_click=lambda: _start_generation(),
                    ).props("color=amber unelevated")

            # ══ STEP 3 — GENERATE ═══════════════════════════════════════
            with ui.step("Generate"):
                gen_log = ui.log(max_lines=1000).classes(
                    "w-full font-mono text-[10px] rounded border border-[#1a1a1a]"
                ).style("height:260px; background:#050505")
                with ui.row().classes("w-full justify-between items-center mt-2"):
                    gen_status = ui.label("—").classes("text-[#555] font-mono text-[10px]")
                    stop_btn = ui.button("STOP").props("flat dense color=negative")
                gen_progress = ui.linear_progress(value=0.0).classes("w-full mt-1").props("color=amber")

                async def _start_generation():
                    if _started[0]:
                        return
                    _started[0] = True
                    _phase[0] = "generating"
                    stepper.next()

                    # Never repeat a script line this character's inflated clips already used
                    # (committed in an earlier run), nor within this run.
                    _lines[:] = sample_lines(
                        bank, {k: w[0] for k, w in _weights.items()}, _count[0],
                        exclude=used_inflated_lines(char_name),
                    )
                    if not _lines:
                        _ui_safe(lambda: gen_status.set_text(
                            "Nothing to generate — every script line in the selected "
                            "categories is already used (or all weights are 0)"
                        ))
                        return
                    if len(_lines) < _count[0]:
                        _ui_safe(lambda: gen_log.push(
                            f"Only {len(_lines)} unused script lines remain in the selected "
                            f"categories (asked for {_count[0]}) — generating those."
                        ))

                    _save()                                  # the settings and script lines, before the first clip lands

                    def _on_clip(cand):
                        _candidates.append(cand)
                        _save_soon(5.0)

                    def _stop():
                        _cancel[0] = True
                        stop_btn.set_text("STOPPING…")
                        stop_btn.disable()
                    stop_btn.on_click(_stop)

                    if manager.loaded:
                        _ui_safe(lambda: gen_log.push(f"Freeing GPU memory ({', '.join(manager.loaded)})…"))
                        manager.unload_all()

                    members = _blend_members() if _use_blend[0] else []
                    if members:                               # the platter's blend: split every category across it
                        groups = SP.blend_lines(_lines, [sh for _, sh in members])
                        jobs = [(c["backend"], c["p1"], c["p2"], c["label"], g) for (c, _), g in zip(members, groups) if g]
                        _ui_safe(lambda: gen_log.push(f"Generating {len(_lines)} clips from the blend: " + "; ".join(
                            f"{lbl} — {len(g)}" for _, _, _, lbl, g in jobs)))
                    else:
                        jobs = [(_backend[0], _param1[0], _param2[0], BACKENDS[_backend[0]]["label"], _lines)]
                        _ui_safe(lambda: gen_log.push(f"Generating {len(_lines)} clips with {BACKENDS[_backend[0]]['label']}…"))
                    done_before = [0]
                    total_all = len(_lines)

                    def _on_progress(i, total, line):
                        j = done_before[0] + i
                        _ui_safe(lambda: gen_progress.set_value(j / total_all))
                        _ui_safe(lambda: gen_status.set_text(f"{j}/{total_all} — {CATEGORIES[line.category]['label']}"))
                        _ui_safe(lambda: gen_log.push(f"[{j}/{total_all}] ({line.category}) {line.text[:60]}"))

                    def _on_error(i, line, exc):
                        _ui_safe(lambda: gen_log.push(f"  ✗ failed: {exc}"))

                    try:
                        results = []
                        for backend, p1, p2, label, group in jobs:
                            if _cancel[0]:
                                break
                            if len(jobs) > 1:
                                _ui_safe(lambda label=label, group=group: gen_log.push(f"— {label}: {len(group)} clips"))
                                if manager.loaded:
                                    manager.unload_all()          # one zero-shot model at a time
                            results += await generate_batch(
                                char_name, group, backend, p1, p2,
                                staging_dir, _cancel, _on_progress, _on_error, _on_clip,
                            )
                            done_before[0] += len(group)
                        _candidates[:] = results
                    except Exception as exc:
                        _ui_safe(lambda: show_error(exc))
                        _ui_safe(lambda: gen_status.set_text("error"))
                        _phase[0] = "review"
                        return

                    _phase[0] = "review"
                    _save()
                    if _cancel[0]:
                        _ui_safe(lambda: gen_status.set_text(
                            f"{len(_candidates)}/{len(_lines)} generated — stopped early, reviewing what we have"
                        ))
                    else:
                        _ui_safe(lambda: gen_status.set_text(f"✓  {len(_candidates)} clips generated"))
                    _ui_safe(_render_review)
                    _ui_safe(stepper.next)

            # ══ STEP 4 — REVIEW & COMMIT ════════════════════════════════
            with ui.step("Review & Commit"):
                review_header = ui.label("").classes("text-[#888] font-mono text-[10px] tracking-widest")
                with ui.row().classes("w-full items-center gap-2 mt-1"):
                    auto_status = ui.label("").classes("text-amber-400 font-mono text-[10px] flex-grow")
                auto_bar = ui.linear_progress(value=0, show_value=False).props("color=amber track-color=grey-10")
                auto_bar.set_visibility(False)
                review_col = ui.column().classes("w-full gap-1 mt-1")

                _dur_cache: dict[Path, float] = {}

                def _clip_dur(path: Path) -> float:
                    # read each file's length once: ticking a whole category fires this per clip,
                    # which with thousands of clips would otherwise reread every file every time
                    if path not in _dur_cache:
                        import soundfile as sf
                        try:
                            _dur_cache[path] = sf.info(str(path)).duration
                        except Exception:
                            _dur_cache[path] = 0.0
                    return _dur_cache[path]

                def _refresh_header():
                    selected = [c for c in _candidates if c.accepted]
                    total_dur = sum(_clip_dur(c.path) for c in selected)
                    review_header.set_text(
                        f"{len(selected)} / {len(_candidates)} selected  ·  {_fmt_dur(total_dur)}"
                    )
                    n_review = sum(1 for c in _candidates if c.verdict == "review")
                    review_btn.set_visibility(n_review > 0)
                    n_kept = sum(1 for c in _candidates if c.accepted)
                    review_btn.set_text(f"ADD {n_kept} KEPT & REVIEW {n_review} FLAGGED")

                def _render_review():
                    review_col.clear()
                    if not _candidates:
                        with review_col:
                            ui.label("No clips generated.").classes("text-[#444] font-mono text-[10px] py-2")
                        _refresh_header()
                        return
                    groups: dict[str, list[InflatedCandidate]] = {}
                    for c in _candidates:
                        groups.setdefault(c.category, []).append(c)

                    with review_col:
                        with ui.scroll_area().classes("w-full").style("height: 360px"):
                            with ui.column().classes("w-full gap-1"):
                                for cat, items in groups.items():
                                    checkboxes: list[ui.checkbox] = []

                                    def _select_all(checkboxes=checkboxes):
                                        # set_value fires each checkbox's own on_value_change,
                                        # which updates .accepted and calls _refresh_header().
                                        for cb in checkboxes:
                                            cb.set_value(True)

                                    def _select_none(checkboxes=checkboxes):
                                        for cb in checkboxes:
                                            cb.set_value(False)

                                    with ui.row().classes("w-full items-center gap-2 mt-2"):
                                        ui.label(
                                            f"{CATEGORIES[cat]['label']}  ({len(items)})"
                                        ).classes("text-amber-500 font-mono text-[10px] tracking-widest flex-grow")
                                        ui.button("all", on_click=_select_all).props(
                                            "flat dense color=grey"
                                        ).classes("font-mono text-[9px]")
                                        ui.button("none", on_click=_select_none).props(
                                            "flat dense color=grey"
                                        ).classes("font-mono text-[9px]")

                                    for c in items:
                                        rel = c.path.relative_to(Path("outputs"))
                                        url = output_url(c.path)
                                        with ui.row().classes(
                                            "w-full items-center gap-1 px-2 py-1 rounded "
                                            "hover:bg-[#1a1a1a] border border-transparent hover:border-[#2a2a2a]"
                                        ):
                                            cb = ui.checkbox(value=c.accepted)
                                            def _on_toggle(e, c=c):
                                                c.accepted = bool(e.value)
                                                _refresh_header()
                                                _save_soon()
                                            cb.on_value_change(_on_toggle)
                                            checkboxes.append(cb)
                                            bind_play(
                                                ui.button(icon="play_arrow").props(
                                                    "flat dense color=amber"
                                                ).classes("shrink-0"),
                                                url=url,
                                            )
                                            if c.verdict == "reject":
                                                ui.icon("block", size="12px").classes("text-red-400 shrink-0").tooltip(c.note)
                                            elif c.verdict == "review":
                                                ui.icon("help_outline", size="12px").classes(
                                                    "text-amber-500 shrink-0").tooltip(c.note)
                                            elif c.verdict == "ok":
                                                ui.icon("check_circle", size="12px").classes(
                                                    "text-[#6fbf8b] shrink-0").tooltip(c.note or "auto-qualified")
                                            elif c.issues:
                                                ui.icon("warning", size="12px").classes(
                                                    "text-amber-500 shrink-0"
                                                ).tooltip(", ".join(c.issues))
                                            with ui.column().classes("gap-0 flex-grow min-w-0"):
                                                ui.label(c.text).classes(
                                                    "text-[#aaa] font-mono text-[10px] truncate"
                                                )
                                                if c.note and c.verdict:
                                                    ui.label(c.note).classes(
                                                        ("text-red-400" if c.verdict == "reject" else
                                                         "text-amber-500" if c.verdict == "review" else "text-[#555]")
                                                        + " font-mono text-[9px] truncate")
                    _refresh_header()

                async def _auto_qualify():
                    """Align every clip's script to its audio, cut to the words, mute short gap
                    sounds, and have Whisper confirm — no stepping. Clips that pass stay selected;
                    unsure ones (review) and bad ones (reject) are unticked with the reason shown."""
                    if not _candidates:
                        return
                    for b in (auto_btn, qualify_btn, commit_btn, review_btn):
                        b.disable()
                    auto_bar.set_visibility(True); auto_bar.set_value(0)
                    prog = {"i": 0, "n": len(_candidates)}
                    timer = ui.timer(0.3, lambda: (
                        auto_bar.set_value(prog["i"] / max(prog["n"], 1)),
                        auto_status.set_text(f"auto-qualifying {prog['i'] + 1}/{prog['n']}"
                                             + ("  (first clip loads the models — ~30 s)" if prog["i"] == 0 else ""))))
                    cancel = [False]

                    def _run():
                        return AQ.qualify_batch(
                            [(c.path, c.text) for c in _candidates],
                            progress=lambda i, n: prog.update(i=i, n=n), cancel=cancel,
                        )
                    try:
                        results = await ni_run.io_bound(_run)
                    except Exception as exc:
                        _ui_safe(lambda: show_error(exc))
                        results = []
                    finally:
                        # This runs for minutes. If the browser page was reloaded or dropped meanwhile, its
                        # elements are gone: the work below must still finish and keep its results.
                        _ui_safe(timer.cancel)
                        _ui_safe(lambda: auto_bar.set_visibility(False))
                    _dur_cache.clear()              # auto-qualify rewrote the clips: lengths changed
                    counts = {"ok": 0, "review": 0, "reject": 0}
                    trimmed = 0
                    for c, r in zip(_candidates, results):
                        c.verdict, c.note = r.status, r.summary()
                        c.accepted = r.status == "ok"
                        counts[r.status] += 1
                        trimmed += r.status == "ok" and (r.trimmed_start + r.trimmed_end > 0.05)

                    _save()                         # the verdicts are kept even if nobody is looking

                    def _show():
                        auto_status.set_text(
                            f"auto-qualified: {counts['ok']} kept ({trimmed} trimmed), "
                            f"{counts['review']} need a person, {counts['reject']} rejected"
                        )
                        for b in (auto_btn, qualify_btn, commit_btn, review_btn):
                            b.enable()
                        _render_review()
                    _ui_safe(_show)

                async def _qualify():
                    await _qualify_clips()

                def _add_selected() -> tuple[int, int]:
                    return commit_candidates(char_name, _candidates)

                async def _commit():
                    commit_btn.disable()
                    ok, failed = _add_selected()
                    _save()
                    if ok:
                        clear_session(staging_dir)                      # nothing left to resume
                        msg = f"{ok} clip{'s' if ok != 1 else ''} added to the reference pool"
                        if failed:
                            msg += f"  ({failed} failed)"
                        ui.notify(msg, type="warning" if failed else "positive", timeout=4000)
                        on_committed()
                    else:
                        ui.notify("Nothing selected to commit" if not failed else f"All {failed} commits failed", type="warning")
                    dlg.close()

                async def _add_and_review():
                    """Add the ticked (kept) clips to the pool right now, then step through the
                    flagged ones by hand; only the flagged ones the person accepts are added."""
                    flagged = [c for c in _candidates if c.verdict == "review"]
                    if not flagged:
                        await _commit()
                        return
                    for b in (auto_btn, qualify_btn, commit_btn, review_btn):
                        b.disable()
                    ok, failed = _add_selected()
                    _save()                                             # the added ones are marked, so a restore skips them
                    if ok:
                        ui.notify(f"{ok} kept clip{'s' if ok != 1 else ''} added — now reviewing "
                                  f"{len(flagged)} flagged", type="positive", timeout=4000)
                        on_committed()
                    try:
                        stage = await ni_run.io_bound(stage_inflated, flagged)
                    except Exception as exc:
                        show_error(exc)
                        dlg.close()
                        return

                    def _committed(result: dict):
                        clear_session(staging_dir)
                        ui.notify(f"{result['added']} reviewed clip{'s' if result['added'] != 1 else ''} "
                                  f"added to the reference pool", type="positive", timeout=4000)
                        on_committed()

                    dlg.close()
                    with host:
                        open_qualify_dialog(stage, staging={
                            "target": char_name, "is_new": False, "on_commit": _committed, "noun": "clips",
                        })

                async def _qualify_clips(picked: list | None = None):
                    """Stage the selected clips and run the full qualification on them (volume,
                    trim, noises, script words, duplicates); ADD at the end puts the survivors
                    in the pool as inflated data."""
                    picked = picked if picked is not None else [c for c in _candidates if c.accepted and not c.committed]
                    if not picked:
                        ui.notify("Nothing selected to check", type="warning")
                        return
                    qualify_btn.disable(); commit_btn.disable()
                    try:
                        stage = await ni_run.io_bound(stage_inflated, picked, "", char_name, True)   # by hand: show every clip
                    except Exception as exc:
                        show_error(exc)
                        qualify_btn.enable(); commit_btn.enable()
                        return

                    def _committed(result: dict):
                        clear_session(staging_dir)
                        ui.notify(
                            f"{result['added']} inflated clip{'s' if result['added'] != 1 else ''} "
                            f"added to the reference pool",
                            type="positive", timeout=4000,
                        )
                        on_committed()

                    dlg.close()
                    with host:
                        open_qualify_dialog(stage, staging={
                            "target": char_name, "is_new": False, "on_commit": _committed, "noun": "clips",
                        })

                with ui.stepper_navigation():
                    auto_btn = ui.button("AUTO-QUALIFY", icon="auto_fix_high", on_click=_auto_qualify).props(
                        "color=amber unelevated"
                    ).classes("font-mono tracking-widest").tooltip(
                        "No stepping: aligns each script to its audio, trims everything outside the words "
                        "(breaths, vocalizations, long silences), mutes short sounds between words, and has "
                        "Whisper confirm the result. Unsure and bad clips are unticked with the reason shown."
                    )
                    qualify_btn = ui.button("QUALIFY BY HAND & ADD", icon="spellcheck", on_click=_qualify).props(
                        "outline color=amber"
                    ).classes("font-mono tracking-widest").tooltip(
                        "Step through the selected clips one at a time before they join the pool"
                    )
                    review_btn = ui.button("ADD KEPT & REVIEW FLAGGED", icon="playlist_add_check", on_click=_add_and_review).props(
                        "color=amber unelevated"
                    ).classes("font-mono tracking-widest").tooltip(
                        "Adds the clips that passed to the reference pool now, then steps through the flagged "
                        "(unsure) ones by hand. Only the flagged clips you accept are added; clearly bad "
                        "(rejected) clips are left out."
                    )
                    review_btn.set_visibility(False)
                    commit_btn = ui.button("ADD SELECTED", on_click=_commit).props("flat color=grey")
                    ui.button("DISCARD & CLOSE", on_click=dlg.close).props("flat color=grey")

        def _on_hide():
            if _minimized[0]:              # only tucked away: keep generating, keep every clip
                return
            if _platter_detach[0]:
                _platter_detach[0]()       # a running platter goes on (its results are saved); stop drawing it here
            _cancel[0] = True
            _SESSIONS.pop(char_name, None)
            shutil.rmtree(staging_dir, ignore_errors=True)
        dlg.on("hide", _on_hide)

    def _minimize():
        _minimized[0] = True
        dlg.close()

    def _request_close():
        if not (_candidates or _started[0]):
            dlg.close()
            return
        with host, ui.dialog() as ask, ui.card().classes("bg-[#1a1a1a] border border-[#333] gap-3"):
            ui.label("DISCARD THIS INFLATION?").classes("text-white font-mono text-xs tracking-widest")
            ui.label(
                "Generation stops and the clips made so far are thrown away. "
                "Use minimize (–) to keep it running in the background."
            ).classes("text-[#888] font-mono text-[11px] max-w-sm")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("KEEP IT", on_click=ask.close).props("flat dense color=grey")
                ui.button("DISCARD", on_click=lambda: (ask.close(), dlg.close())).props("color=negative unelevated dense")
        ask.open()

    def _chip_label() -> str:
        if _phase[0] == "generating":
            return f"{len(_candidates)}/{len(_lines)} clips"
        if _phase[0] == "review":
            return f"{len(_candidates)} clips ready to review"
        return "set up"

    _SESSIONS[char_name] = {"dlg": dlg, "minimized": _minimized, "phase": _phase, "label": _chip_label}
    if isinstance(resume, dict):
        _render_review()
        auto_status.set_text(f"restored {len(_candidates)} clips from "
                             f"{time.strftime('%b %d, %H:%M', time.localtime(resume.get('saved', time.time())))}")
        stepper.set_value("Review & Commit")
    dlg.open()
