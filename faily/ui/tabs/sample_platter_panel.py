"""Sample platter panel — the Data Inflation wizard's first step.

Samples a grid of zero-shot configurations (modules/sample_platter.py) on the same few lines and
scores each against the character's real recordings. Layout:
  * two choice blocks — 1 WHAT TO SAMPLE (a card per backend) and 2 HOW THOROUGH (QUICK / BROAD) —
    folded under NEW PLATTER once a platter exists;
  * left: the nested CONFIGURATIONS list (backend -> configurations -> their refinements), ticks = on the graph;
  * middle: an Obsidian-style graph — per backend a centre node (its average, or the configuration REFINE
    centred it on) joined to its child configurations, the base voice joined to every backend; each node
    is the weighted radial score glyph (ui/platter_palette.py: slice angle = how much a part counts,
    fill = its score, stretched for contrast);
  * right: the selected node's exact score bars, clips, USE THESE SETTINGS / REFINE AROUND IT and strategy.
A run keeps going if the wizard is minimized or closed; the last platter is saved and shows again.
"""
from __future__ import annotations

from typing import Callable

from nicegui import background_tasks, ui

from faily.core.characters import CHARACTERS_DIR
from faily.modules import sample_platter as SP
from faily.modules.inflation import load_script_bank
from faily.modules.vc import BACKENDS
from faily.ui import platter_palette as PP
from faily.ui.components import bind_play, output_url, show_error
from faily.ui.score_view import raw_text as _raw, score_bars

_LBL = "text-[#555] font-mono text-[10px] tracking-widest"
_DIM = "text-[#777] font-mono text-[10px]"
_RUNS: dict[str, dict] = {}            # char -> {"cancel": [bool], "listeners": set(), "state": dict}  while a run is going
_ASPECT_LABEL = {"pronunciation": "PRONUNCIATION", "rhythm": "RHYTHM", "timbre": "TIMBRE"}
_SHORT = {"EXAGGERATION": "exag", "CFG WEIGHT": "cfg", "TEMPERATURE": "temp", "SPEED": "speed", "STEPS": "steps"}
_BACKEND_BLURB = {
    "chatterbox": "Expressive; exaggeration = emotional intensity, CFG = how tightly it follows the voice.",
    "xtts_v2": "All-rounder; temperature = flat ↔ lively, plus speaking speed.",
    "f5_tts": "Closest timbre per clip; steps = quality, plus speaking speed. Needs transcripts.",
}


def _fmt_eta(sec: float) -> str:
    m = round(sec / 60)
    return f"~{m} min" if m >= 1 else "<1 min"


def _settings_text(cfg: dict) -> str:
    spec = BACKENDS[cfg["backend"]]
    def one(p, v):
        name = _SHORT.get(p["label"], p["label"].lower()[:5])
        return f"{name} {int(v) if p['step'] >= 1 else f'{v:g}'}"
    return f"{one(spec['param1'], cfg['p1'])} · {one(spec['param2'], cfg['p2'])}"


def _match_text(v: str, base_label: str) -> str:
    return "learn it" if v == "reference" else f"lock to {base_label}"


def build_platter_panel(char_name: str, has_transcripts: bool,
                        on_use: Callable[[str, float, float], None],
                        on_continue: Callable[[str], None] | None = None) -> Callable[[], None]:
    """Draws the platter into the current container. on_use(backend, param1, param2) loads a setup
    into the wizard. Returns detach(): stop drawing a running platter into this panel (call it when
    the wizard closes; the run itself goes on and saves its results)."""
    # while a run is going, share its live state (the copy on disk lags a setup behind)
    state: dict = _RUNS[char_name]["state"] if char_name in _RUNS else (SP.load_state(char_name) or {})
    backends = SP.available_backends(has_transcripts)
    _size = [state.get("size") or "quick"]
    _picked = {b: [True] for b in backends}
    _selected: list[str | None] = [None]          # a config id, or "base"
    _W = [SP.current_weights()]                      # the category weights in use (fractions summing to 1)
    if state:
        SP.refit(state, _W[0])

    go_bar = ui.row().classes("w-full items-center gap-3 px-3 py-2 rounded-lg border border-[#3a2f10] bg-[#141005]")
    ui.label(
        "Each configuration speaks the same few lines in this character's voice and is scored against the character's "
        "REAL recordings. One clip can sound fine and still train a flat, hissy or mumbly voice — a model learns "
        "the habits shared by hundreds of clips — so each configuration also says what a model trained on it would inherit."
    ).classes("text-[#777] font-mono text-[11px] leading-snug")

    # ── 1 · what to sample   2 · how thorough ───────────────────────────────
    setup_exp = ui.expansion(value=not state).props("dense").classes(
        "w-full rounded-lg border border-[#262626] bg-[#111]")
    with setup_exp.add_slot("header"):
        ui.label("NEW PLATTER — choose what to sample").classes("text-[#bbb] font-mono text-[11px] tracking-widest")
    with setup_exp:
        with ui.row().classes("w-full gap-6 flex-wrap items-stretch p-2"):
            with ui.column().classes("gap-2 flex-[3] min-w-[420px]"):
                ui.label("1 · WHAT TO SAMPLE").classes("text-amber-400 font-mono text-[11px] tracking-widest")
                backend_row = ui.row().classes("w-full gap-3 flex-wrap items-stretch")
            with ui.column().classes("gap-2 flex-[2] min-w-[320px]"):
                ui.label("2 · HOW THOROUGH").classes("text-amber-400 font-mono text-[11px] tracking-widest")
                size_row = ui.row().classes("w-full gap-3 flex-nowrap items-stretch")
        with ui.row().classes("w-full items-center gap-3 px-2 pb-2"):
            start_btn = ui.button("SAMPLE THESE", icon="palette", on_click=lambda: _start()).props(
                "color=amber unelevated").classes("font-mono tracking-widest")
            eta_lbl = ui.label("").classes("text-[#999] font-mono text-[11px]")

    with ui.row().classes("w-full items-center gap-3"):
        stop_btn = ui.button("STOP", on_click=lambda: _stop()).props("flat dense color=negative")
        status_lbl = ui.label("").classes("text-[#999] font-mono text-[11px] flex-grow")
        finish_box = ui.row()
    bar = ui.linear_progress(value=0, show_value=False).props("color=amber track-color=grey-10")
    target_box = ui.row().classes("w-full gap-3 items-stretch")
    with ui.row().classes("w-full gap-4 items-start flex-nowrap"):
        tree_box = ui.column().classes("w-[300px] shrink-0 gap-0 rounded-lg border border-[#262626] bg-[#111] p-3 "
                                       "overflow-y-auto").style("max-height: 78vh;")
        with ui.column().classes("gap-2 flex-[3] min-w-0 items-center"):
            palette_box = ui.element("div").classes(
                "relative w-full max-w-[880px] rounded-lg border border-[#1f1f1f] overflow-hidden").style(
                "aspect-ratio: 1.2 / 1; background: radial-gradient(ellipse at 50% 45%, #151515 0%, #0c0c0c 70%);")
            legend_box = ui.column().classes("w-full max-w-[860px] gap-1")
        detail_box = ui.column().classes("flex-[2] min-w-[360px] gap-2 rounded-lg border border-[#262626] bg-[#111] p-4")
    lines_lbl = ui.label("").classes("text-[#666] font-mono text-[10px] leading-snug")

    # ── choice cards ─────────────────────────────────────────────────────────
    def _card(selected: bool):
        return ("cursor-pointer rounded-lg border p-3 gap-1 transition-colors "
                + ("border-amber-500/70 bg-[#1a1500]" if selected else "border-[#2a2a2a] bg-[#141414] hover:border-[#444]"))

    def _draw_choices():
        backend_row.clear()
        with backend_row:
            for b in backends:
                on = _picked[b][0]
                n = len(SP.GRIDS[_size[0]].get(b, []))
                with ui.column().classes(_card(on) + " w-[210px]").on(
                        "click", lambda b=b: (_picked[b].__setitem__(0, not _picked[b][0]), _draw_choices())):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("check_box" if on else "check_box_outline_blank", size="18px").classes(
                            "text-amber-400" if on else "text-[#555]")
                        ui.label(BACKENDS[b]["label"]).classes("text-white font-mono text-[12px]")
                    ui.label(_BACKEND_BLURB.get(b, "")).classes("text-[#888] font-mono text-[10px] leading-snug")
                    ui.label(f"{n} configurations").classes("text-[#bbb] font-mono text-[10px] mt-1")
            if not has_transcripts:
                with ui.column().classes("rounded-lg border border-[#222] bg-[#101010] p-3 w-[210px] opacity-60"):
                    ui.label(BACKENDS["f5_tts"]["label"]).classes("text-[#777] font-mono text-[12px]")
                    ui.label("Unavailable — needs transcribed recordings.").classes("text-[#666] font-mono text-[10px]")
        size_row.clear()
        with size_row:
            chosen = [b for b in backends if _picked[b][0]]
            for k, v in SP.SIZES.items():
                cfgs = SP.grid_configs(k, chosen)
                on = _size[0] == k
                with ui.column().classes(_card(on) + " flex-1").on(
                        "click", lambda k=k: (_size.__setitem__(0, k), _draw_choices())):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("radio_button_checked" if on else "radio_button_unchecked", size="18px").classes(
                            "text-amber-400" if on else "text-[#555]")
                        ui.label(v["label"]).classes("text-white font-mono text-[12px]")
                    ui.label(f"{len(cfgs)} configurations × {v['lines']} lines + 1 accent line").classes("text-[#bbb] font-mono text-[11px]")
                    ui.label(_fmt_eta(SP.estimate_seconds(cfgs, v["lines"], state))).classes("text-[#888] font-mono text-[10px]")
                    ui.label("A first look — then REFINE the best." if k == "quick" else
                             "More settings and lines; steadier scores.").classes("text-[#777] font-mono text-[10px] leading-snug")
        chosen = [b for b in backends if _picked[b][0]]
        cfgs = SP.grid_configs(_size[0], chosen)
        n = SP.SIZES[_size[0]]["lines"]
        eta_lbl.set_text(f"{len(cfgs)} configurations × {n} lines · {_fmt_eta(SP.estimate_seconds(cfgs, n, state))}"
                         if cfgs else "pick at least one backend")
        start_btn.set_enabled(bool(cfgs) and char_name not in _RUNS)

    # ── the recordings / base strip ─────────────────────────────────────────
    def _render_target():
        target_box.clear()
        t = state.get("target") or {}
        if not t:
            return
        rec = state.get("recordings") or {}
        with target_box, ui.column().classes("flex-1 gap-1 rounded-lg border border-[#1e2a1e] bg-[#0b120b] px-4 py-2"):
            mins = f" · {rec['minutes']} min" if rec.get("minutes") is not None else ""
            ui.label(f"THE TARGET — the real recordings ({t.get('n_clips', '?')} clips{mins})").classes(
                "text-emerald-400 font-mono text-[11px] tracking-widest")
            with ui.row().classes("gap-5 flex-wrap"):
                for name, val in (("pitch", f"{t.get('pitch') or '?'} Hz"), ("melody", f"{t.get('pitch_range') or '?'} st range"),
                                  ("pace", f"{t.get('wps') or '?'} words/s"),
                                  ("sibilance", f"{t['sib']} dB" if t.get("sib") is not None else "?"),
                                  ("creak", f"{t['creak']}%" if t.get("creak") is not None else "?"),
                                  ("clarity", f"{t['cer']}% errors" if t.get("cer") is not None else "?")):
                    with ui.column().classes("gap-0"):
                        ui.label(name).classes("text-[#6a8a6a] font-mono text-[9px] tracking-widest")
                        ui.label(val).classes("text-[#cfe0cf] font-mono text-[12px]")
            if rec and not (rec.get("clear") and rec.get("enough")):
                why = []
                if not rec.get("clear"):
                    why.append(f"mumbly ({rec.get('cer')}% errors; clear is ≤{SP.RECORDINGS_CLEAR_CER:.0f}%)")
                if not rec.get("enough"):
                    why.append(f"short (under {SP.RECORDINGS_ENOUGH_MIN:.0f} min)")
                ui.label("Too " + " and ".join(why) + " to teach a model directly — the zero-shot clips have to.").classes(
                    "text-amber-400 font-mono text-[10px]")

    # ── the graph: one cluster per backend ───────────────────────────────────
    def _ranks() -> dict:
        return {c["id"]: i for i, c in enumerate(SP.ranked(state), 1) if c.get("status") == "done"}

    def _best_id() -> str | None:
        r = SP.ranked(state)
        return r[0]["id"] if r and r[0].get("status") == "done" else None

    def _on_palette(cid: str) -> bool:
        cfg = next((c for c in state.get("configs", []) if c["id"] == cid), None)
        if cfg is None or not SP.is_visible(state, cfg["backend"]):
            return False
        centre, kids = SP.cluster(state, cfg["backend"])
        return (centre is not None and centre["id"] == cid) or any(k["id"] == cid for k in kids)

    def _save_view():
        try:
            SP.save_state(char_name, state)
        except OSError:
            pass

    def _render_palette():
        """The graph: per backend a centre node (its average, or the configuration it's centred on) joined to
        its child configurations; the base voice joined to every backend; positions settled by PP.relax."""
        palette_box.clear()
        ranks = _ranks()
        shown = [b for b in SP.backends_in(state) if SP.is_visible(state, b)]
        centres, base_pt = PP.cluster_layout(len(shown))
        nodes: list[dict] = []
        links: list[tuple[str, str, str]] = []                     # (from id, to id, kind)
        for b, (cx, cy) in zip(shown, centres):
            centre, kids = SP.cluster(state, b)
            n = len(kids)
            kid_px = max(52, min(74, 92 - 4 * n - 6 * len(shown)))
            if centre is None:
                avg = SP.backend_average(state, b)
                cnode = {"id": f"avg:{b}", "c": {"id": f"avg:{b}", "fit": avg, "status": "done" if avg["n"] else "pending"},
                         "label": f"{BACKENDS[b]['label']} · average of {avg['n']}", "size": kid_px + 22, "kind": "centre"}
            else:
                cnode = {"id": centre["id"], "c": centre, "label": f"{BACKENDS[b]['label']} · {_settings_text(centre)}",
                         "size": kid_px + 22, "kind": "centre", "rank": ranks.get(centre["id"]),
                         "up": (lambda b=b, c=centre: _step_out(b, c))}
            nodes.append({**cnode, "x": cx, "y": cy, "pinned": True})
            ring = PP.ring_around(cx, cy, n + 1, PP.ring_radius(len(shown), n + 1))      # + the "add" bubble
            for (x, y), c in zip(ring, kids):
                nodes.append({"id": c["id"], "c": c, "label": _settings_text(c) + (" · custom" if SP.is_custom(c) else ""),
                              "size": kid_px, "kind": "child", "rank": ranks.get(c["id"]), "x": x, "y": y,
                              "remove": (lambda cid=c["id"]: _toggle(cid, False))})
                links.append((cnode["id"], c["id"], "child"))
            ax, ay = ring[-1]
            nodes.append({"id": f"add:{b}", "kind": "add", "size": 38, "x": ax, "y": ay, "backend": b,
                          "parent": centre["id"] if centre else None, "label": ""})
            links.append((cnode["id"], f"add:{b}", "add"))
        base = state.get("base")
        if base and base.get("status") == "done":
            nodes.append({"id": "base", "c": {"id": "base", "fit": base.get("fit") or {}, "status": "done"},
                          "label": f"BASE · {base['label']}", "size": 62, "kind": "base", "x": base_pt[0], "y": base_pt[1],
                          "pinned": True})
            links += [("base", nd["id"], "base") for nd in nodes if nd["kind"] == "centre"]
        if state.get("configs"):
            nodes.append({"id": "blend", "kind": "bucket", "size": 104, "x": PP.BUCKET_AT[0], "y": PP.BUCKET_AT[1],
                          "pinned": True, "label": ""})
            links += [("blend", cid, "blend") for cid in SP.blend(state)]
        for nd in nodes:
            nd["r"] = nd["size"] / 2 + PP.LABEL_ROOM
        PP.relax(nodes)
        at = {nd["id"]: (nd["x"], nd["y"]) for nd in nodes}
        sel = _selected[0]
        edges = [(at[a], at[b], "lit" if sel in (a, b) else kind) for a, b, kind in links if a in at and b in at]
        with palette_box:
            ui.html(PP.edges_svg(edges), sanitize=False).classes("absolute inset-0 w-full h-full")
            if not state.get("configs"):
                ui.label("Nothing sampled yet — choose what to sample above.").classes(
                    "absolute font-mono text-[12px] text-[#777]").style("left:50%;top:50%;transform:translate(-50%,-50%);")
            for nd in nodes:
                if nd["kind"] == "add":
                    _add_bubble(nd)
                    continue
                if nd["kind"] == "bucket":
                    _bucket(nd)
                    continue
                _dab(nd["c"], nd["x"], nd["y"], nd["size"], nd.get("rank"), label=nd["label"],
                     centre=nd["kind"] == "centre", base=nd["kind"] == "base", up=nd.get("up"), remove=nd.get("remove"))

    def _bucket(nd: dict):
        """The BLEND bucket: drop configuration nodes on it; the inflation wizard splits every script category
        across what's in it. Click it to adjust the blend."""
        members = SP.blend_shares(state)
        sel = _selected[0] == "blend"
        size = nd["size"]
        with ui.element("div").classes(
                "absolute flex flex-col items-center justify-center rounded-full cursor-pointer select-none "
                "transition-all").style(
                f"left:{nd['x']:.2f}%;top:{nd['y']:.2f}%;width:{size}px;height:{size}px;transform:translate(-50%,-50%);"
                f"z-index:2;border:2px dashed {'#d9a400' if members else '#555'};"
                f"background:{'rgba(217,164,0,0.08)' if members else '#121212'};"
                + ("box-shadow:0 0 0 2px #f0efec, 0 0 22px rgba(240,239,236,0.3);" if sel else "")) as bucket:
            ui.label("BLEND").classes("font-mono text-[10px] tracking-widest " + ("text-amber-300" if members else "text-[#888]"))
            if members:
                with ui.row().classes("gap-[2px] justify-center flex-wrap").style(f"max-width:{size - 18}px"):
                    for c, share in members[:6]:
                        with ui.column().classes("items-center gap-0"):
                            ui.html(PP.rose_svg(c.get("fit") or {}, 26, weights=_W[0]), sanitize=False).style("line-height:0")
                            ui.label(f"{share * 100:.0f}%").classes("font-mono text-[8px] text-[#ccc]")
            else:
                ui.label("drop nodes here").classes("font-mono text-[9px] text-[#666]")
        bucket.on("click", lambda: _select("blend"))
        bucket.on("dragover", js_handler="(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; "
                                         "e.currentTarget.style.background = 'rgba(217,164,0,0.22)'; }")
        bucket.on("dragleave", js_handler="(e) => { e.currentTarget.style.background = ''; }")
        bucket.on("drop", lambda e: _add_blend(e.args),
                  js_handler="(e) => { e.preventDefault(); emit(e.dataTransfer.getData('text/plain')); }")
        bucket.tooltip("Drag configuration nodes here to generate the inflation data as a blend of them. Click to adjust.")

    def _add_blend(cid):
        cid = cid if isinstance(cid, str) else (cid or {}).get("value") if isinstance(cid, dict) else None
        if not cid:
            return
        if SP.add_to_blend(state, cid):
            _save_view()
            ui.notify("Added to the blend — the lights are split evenly again", timeout=2000)
        elif cid in SP.blend(state):
            ui.notify("Already in the blend", type="info", timeout=1500)
        else:
            ui.notify("Only sampled configurations can go in the blend", type="warning", timeout=2000)
        _selected[0] = "blend"
        _render()

    def _add_bubble(nd: dict):
        b = nd["backend"]
        with ui.element("div").classes(
                "absolute flex items-center justify-center rounded-full cursor-pointer select-none "
                "border border-dashed border-[#555] bg-[#121212] text-[#888] hover:text-[#f0efec] "
                "hover:border-[#aaa] transition-colors").style(
                f"left:{nd['x']:.2f}%;top:{nd['y']:.2f}%;width:{nd['size']}px;height:{nd['size']}px;"
                "transform:translate(-50%,-50%);z-index:1;font-size:22px;line-height:1;").on(
                "click", lambda b=b, par=nd["parent"]: _open_add(b, par)).tooltip(
                f"Add a {BACKENDS[b]['label']} configuration with settings you choose"):
            ui.label("+").classes("font-mono")

    def _dab(c: dict, x: float, y: float, size: int, rank: int | None, *, label: str = "",
             centre: bool = False, base: bool = False, up=None, remove=None):
        """One node: the score glyph, its label under it, a #rank badge, ↑ on a re-centred cluster."""
        done = c.get("status") == "done"
        sel = _selected[0] == c["id"]
        pending = None if done else {"running": "sampling…", "error": "failed"}.get(c.get("status"), "waiting")
        with ui.column().classes("absolute items-center gap-0 cursor-pointer select-none group").style(
                f"left:{x:.2f}%;top:{y:.2f}%;transform:translate(-50%,-{size / 2:.0f}px);width:{size + 60}px;"
                + ("z-index:3;" if sel else "z-index:2;" if centre else "z-index:1;")).on(
                "click", lambda cid=c["id"]: _select(cid)) as dab:
            if c.get("status") == "done" and any(x["id"] == c["id"] for x in state.get("configs", [])):
                dab.props("draggable=true")                   # drag onto the BLEND bucket (the browser shows a see-through copy)
                dab.on("dragstart", js_handler=f"(e) => {{ e.dataTransfer.setData('text/plain', {c['id']!r}); "
                                               "e.dataTransfer.effectAllowed = 'copy'; }")
            glow = ("box-shadow:0 0 0 2px #f0efec, 0 0 22px rgba(240,239,236,0.35);" if sel else
                    "box-shadow:0 0 0 1px #3d3d3a, 0 0 14px rgba(160,160,150,0.10);" if centre else "")
            ui.html(PP.rose_svg(c.get("fit") or {}, size, pending=pending, dashed=base, weights=_W[0]),
                    sanitize=False).classes(
                "rounded-full transition-[filter] duration-150 group-hover:brightness-125").style(f"line-height:0;{glow}")
            ui.label(label).classes(("text-[#e8e7e2] text-[11px]" if (centre or sel) else "text-[#9a9990] text-[10px]")
                                    + " font-mono mt-1 text-center leading-tight group-hover:text-[#f0efec]")
        with dab:
            if rank:
                ui.label(f"#{rank}").classes(
                    "absolute font-mono text-[10px] font-bold px-1 rounded "
                    + ("bg-amber-500 text-black" if rank == 1 else "bg-[#222] text-[#bbb]")).style(
                    f"top:-2px;left:{max(6, 30 - size / 10):.0f}px;")
            corner = f"position:absolute;top:-6px;right:{max(6, 30 - size / 10):.0f}px;"
            if up:
                btn = ui.button(icon="arrow_upward", on_click=up).props("round dense size=xs color=grey-8").style(
                    corner).tooltip("Step out — back to the level above")
                btn.on("click", js_handler="(e) => e.stopPropagation()")      # don't also select the node
            if remove:
                btn = ui.button(icon="close", on_click=remove).props("round dense size=xs color=grey-9").classes(
                    "opacity-60 hover:opacity-100").style(corner).tooltip(
                    "Take it off the graph (tick it in the list to bring it back)")
                btn.on("click", js_handler="(e) => e.stopPropagation()")

    def _render_tree():
        tree_box.clear()
        ranks = _ranks()
        best = _best_id()
        with tree_box:
            ui.label("CONFIGURATIONS").classes(_LBL + " mb-1")
            if not state.get("configs"):
                ui.label("Nothing sampled yet.").classes(_DIM)
            ui.label("Ticked = on the graph. Click a name for its details.").classes("text-[#555] font-mono text-[9px] mb-2")
            for b in SP.backends_in(state):
                avg = SP.backend_average(state, b)
                with ui.row().classes("w-full items-center gap-1 flex-nowrap mt-2"):
                    ui.checkbox(value=SP.is_visible(state, b),
                                on_change=lambda e, b=b: _toggle(b, e.value)).props("dense size=xs color=amber")
                    ui.label(BACKENDS[b]["label"]).classes(
                        "text-white font-mono text-[12px] flex-grow cursor-pointer").on(
                        "click", lambda b=b: _select(f"avg:{b}"))
                    ui.label("–" if avg["overall"] is None else f"avg {avg['overall']:.0f}").classes("text-[#999] font-mono text-[10px]")
                    ui.button(icon="add", on_click=lambda b=b: _open_add(b, SP.focus_of(state, b))).props(
                        "flat round dense size=xs color=grey-5").tooltip("Add a configuration with settings you choose")
                _tree_level(b, None, 1, ranks, best)

    def _tree_level(backend: str, node: str | None, depth: int, ranks: dict, best: str | None):
        focus = SP.focus_of(state, backend)
        kids = SP.children_of(state, backend, node)
        kids.sort(key=lambda c: (c.get("status") != "done", -((c.get("fit") or {}).get("overall") or 0)))
        for c in kids:
            sel = _selected[0] == c["id"]
            with ui.row().classes("w-full items-center gap-1 flex-nowrap rounded "
                                  + ("bg-[#1f1f1f]" if sel else "hover:bg-[#161616]")).style(f"padding-left:{depth * 14}px;"):
                ui.checkbox(value=_on_palette(c["id"]),
                            on_change=lambda e, cid=c["id"]: _toggle(cid, e.value)).props("dense size=xs color=amber")
                ui.label(("◎ " if focus == c["id"] else "") + _settings_text(c) + (" · custom" if SP.is_custom(c) else "")).classes(
                    "text-[#ccc] font-mono text-[10px] flex-grow cursor-pointer truncate").on(
                    "click", lambda cid=c["id"]: _select(cid)).tooltip(
                    "◎ = this backend's cluster is centred here" if focus == c["id"] else c["label"])
                if c.get("status") == "done":
                    if c["id"] == best:
                        ui.label("#1").classes("bg-amber-500 text-black font-mono text-[9px] font-bold px-1 rounded")
                    ui.label(f"{c['fit'].get('overall', 0):.0f}").classes("text-[#f0efec] font-mono text-[10px] w-6 text-right")
                else:
                    ui.label({"running": "…", "error": "✕"}.get(c.get("status"), "·")).classes("text-[#777] font-mono text-[10px]")
            _tree_level(backend, c["id"], depth + 1, ranks, best)

    def _toggle(node_id: str, on: bool):
        SP.set_visible(state, node_id, bool(on))
        _save_view()
        _render_palette()
        _render_tree()

    def _step_out(backend: str, centre: dict):
        SP.set_focus(state, backend, SP.parent_id(centre))
        _save_view()
        _render_palette()
        _render_tree()

    def _render_legend():
        """The weights as lights: LIGHTS (20) lights of LIGHT (5) points to hand out. Each category has a row;
        clicking an unlit light lights the row up to it (only as far as the unassigned lights allow), clicking a
        lit one turns it and the ones above it off. Every click re-scores, re-ranks and redraws at once."""
        legend_box.clear()
        lights = {k: v // SP.LIGHT for k, v in SP.current_points().items()}
        free = SP.LIGHTS - sum(lights.values())
        with legend_box:
            with ui.row().classes("w-full items-center gap-3"):
                ui.label("SCORE WEIGHTS").classes(_LBL)
                ui.label(f"{free} of {SP.LIGHTS} lights left" if free else f"all {SP.LIGHTS} lights assigned").classes(
                    ("text-amber-400" if free else "text-[#888]") + " font-mono text-[10px]")
                ui.label(f"each light = {SP.LIGHT} points of the overall fit").classes(
                    "text-[#555] font-mono text-[9px] flex-grow")
                changed = lights != SP.to_lights(SP.DEFAULT_WEIGHTS)
                if not any(lights.values()):
                    ui.label("no lights on — light some to rank the configurations").classes(
                        "text-amber-400 font-mono text-[10px]")
                ui.button("RESET", on_click=lambda: _set_points(None)).props(
                    f"flat dense size=sm color={'amber' if changed else 'grey-7'}").tooltip("Back to the default split")
            with ui.element("div").classes("w-full flex rounded overflow-hidden").style("height:20px;background:#1a1a1a;"):
                for k in SP.FIT_WEIGHTS:
                    if lights[k] <= 0:
                        continue
                    pts = lights[k] * SP.LIGHT
                    with ui.element("div").classes("flex items-center justify-center overflow-hidden").style(
                            f"width:{pts}%;background:{PP.PART_COLORS[k]};border-right:2px solid {PP.SURFACE};").tooltip(
                            f"{SP.FIT_LABELS[k]}: {pts} points"):
                        if pts >= 10:
                            ui.label(f"{SP.FIT_LABELS[k].lower()} {pts}").classes(
                                "font-mono text-[9px] text-[#0b0b0b] font-bold whitespace-nowrap")
            with ui.grid(columns="14px 84px auto 28px").classes("w-full gap-x-2 gap-y-1 items-center mt-1"):
                for k in SP.FIT_WEIGHTS:
                    col = PP.PART_COLORS[k]
                    ui.element("div").style(f"width:12px;height:12px;border-radius:3px;background:{col};")
                    ui.label(SP.FIT_LABELS[k]).classes("text-[#bbb] font-mono text-[10px]").tooltip(SP.FIT_HELP[k])
                    with ui.row().classes("gap-[3px] flex-nowrap items-center"):
                        for n in range(SP.LIGHTS):
                            lit = n < lights[k]
                            reachable = lit or n < lights[k] + free
                            ui.element("div").classes("cursor-pointer rounded-full transition-all").style(
                                f"width:11px;height:11px;"
                                + (f"background:{col};box-shadow:0 0 6px {col}aa;" if lit else
                                   "background:#1c1c1c;border:1px solid " + ("#3a3a3a;" if reachable else "#232323;"))
                            ).on("click", lambda k=k, n=n: _light(k, n)).tooltip(
                                f"{SP.FIT_LABELS[k]}: {(n + 1) * SP.LIGHT} points" if not lit else
                                f"turn off from here ({n * SP.LIGHT} points left on {SP.FIT_LABELS[k].lower()})")
                    ui.label(str(lights[k] * SP.LIGHT)).classes("text-[#f0efec] font-mono text-[10px] text-right")
            ui.label("How to read a node: each slice is one category; its width is its share of the lights, and how far "
                     "it reaches out is the score — stretched so weak scores sit close to the middle and strong ones near "
                     "the edge (50 reaches a quarter of the way, 90 four fifths). The middle number is the overall fit. "
                     "Click a node for the exact numbers.").classes(
                "text-[#777] font-mono text-[10px] leading-snug text-center mt-1")

    def _light(key: str, n: int):
        lights = {k: v // SP.LIGHT for k, v in SP.current_points().items()}
        if n < lights[key]:
            new, capped = SP.set_level(lights, key, n)            # a lit light: it and the ones above go off
        else:
            new, capped = SP.set_level(lights, key, n + 1)        # an unlit one: light up to it
            if capped:
                left = SP.LIGHTS - sum(lights.values())
                ui.notify(f"All {SP.LIGHTS} lights are assigned — turn some off on another category first"
                          if not left else f"Only {left} light{'s' if left != 1 else ''} left — lit as far as they go",
                          type="warning", timeout=2500)
        if new != lights:
            _set_points({k: v * SP.LIGHT for k, v in new.items()})

    def _set_points(points: dict | None):
        """Save a new split (None = defaults), re-score everything with it and redraw."""
        try:
            from faily.core.settings import set_platter_weights
            set_platter_weights(points)
        except OSError:
            pass
        _W[0] = SP.current_weights()
        if state:
            SP.refit(state, _W[0])
            _save_view()
        _render()

    # ── the detail panel ─────────────────────────────────────────────────────
    def _play_buttons(clips: list[dict]):
        lines = state.get("lines") or []
        with ui.row().classes("gap-1 items-center flex-wrap"):
            for cl in clips:
                if not cl.get("path"):
                    ui.label(f"line {cl['line'] + 1}: failed").classes("text-red-400 font-mono text-[10px]").tooltip(
                        cl.get("error", ""))
                    continue
                p = CHARACTERS_DIR / char_name / cl["path"]
                b = ui.button(f"line {cl['line'] + 1}", icon="play_arrow").props("outline dense size=sm color=grey-5 no-caps")
                tip = f"“{lines[cl['line']]['text']}”" if cl["line"] < len(lines) else ""
                if cl.get("cer") is not None:
                    tip += f" · {cl['cer']}% character errors"
                if cl.get("issues"):
                    tip += " · ⚠ " + "; ".join(cl["issues"])
                b.tooltip(tip)
                if p.exists():
                    bind_play(b, url=output_url(p))

    def _bars(fit: dict, summary: dict):
        score_bars(fit, summary, state.get("target") or {}, _W[0])

    def _render_detail():
        detail_box.clear()
        sid = _selected[0]
        with detail_box:
            if sid == "base":
                base = state.get("base") or {}
                ui.label(f"BASE VOICE — {base.get('label', '')}").classes("text-[#c8c7ff] font-mono text-[13px]")
                ui.label("The voice training starts from. Where it beats the zero-shot clips on a part, locking that part "
                         "keeps the base voice's version of it.").classes(_DIM + " leading-snug")
                _bars(base.get("fit") or {}, base.get("summary") or {})
                _play_buttons(base.get("clips") or [])
                _source_accent()
                if base.get("accent"):
                    from faily.modules import accent as A
                    ui.label("ACCENT REFERENCE — every configuration's accent markers are compared with these").classes(_LBL + " mt-1")
                    for k, m in A.MARKERS.items():
                        v = (base["accent"].get(k) or {}).get("value")
                        ui.label(f"{m['label']}: {'–' if v is None else f'{v:.0f} Hz'}").classes(_DIM).tooltip(m["what"])
                return
            if sid == "blend":
                _blend_editor()
                return
            if sid and sid.startswith("avg:"):
                b = sid[4:]
                avg = SP.backend_average(state, b)
                ui.label(BACKENDS[b]["label"]).classes("text-white font-mono text-[15px]")
                ui.label(f"Average of its {avg['n']} sampled configuration{'s' if avg['n'] != 1 else ''} — click one of the nodes "
                         "around it for a single configuration, its clips and how to train on it.").classes(_DIM + " leading-snug")
                with ui.row().classes("items-end gap-2"):
                    ui.label("–" if avg["overall"] is None else f"{avg['overall']:.0f}").classes(
                        "text-[#f0efec] font-mono text-[28px] font-bold leading-none")
                    ui.label("average overall fit").classes("text-[#777] font-mono text-[9px]")
                _bars(avg, {})
                return
            c = next((x for x in state.get("configs") or [] if x["id"] == sid), None)
            if c is None:
                ui.label("Click a node on the graph to see its scores, hear its clips and see how to train on it.").classes(
                    _DIM + " leading-snug")
                return
            f, s = c.get("fit") or {}, c.get("summary") or {}
            with ui.row().classes("w-full items-start gap-3 flex-nowrap"):
                with ui.column().classes("gap-0 flex-grow min-w-0"):
                    ui.label(BACKENDS[c["backend"]]["label"]).classes("text-white font-mono text-[15px]")
                    ui.label(_settings_text(c)).classes("text-[#aaa] font-mono text-[11px]")
                    if c.get("gen_seconds_per_clip"):
                        ui.label(f"{c['gen_seconds_per_clip']} s per clip").classes("text-[#777] font-mono text-[10px]")
                if c.get("status") == "done":
                    with ui.column().classes("gap-0 items-end"):
                        ui.label(f"{f.get('overall', 0):.0f}").classes("text-[#f0efec] font-mono text-[28px] font-bold leading-none")
                        ui.label("overall fit").classes("text-[#777] font-mono text-[9px]")
                        if f.get("usable") is not None:
                            ok, total = SP._usable(c)
                            ui.label(f"{ok}/{total} clips usable").classes(
                                ("text-[#777]" if ok == total else "text-amber-400") + " font-mono text-[9px]").tooltip(
                                "Clips fit for training: generated, said the line, sane pace, no real clipping")
            if c.get("status") != "done":
                ui.label({"pending": "Waiting to be sampled.", "running": "Sampling now…"}.get(
                    c.get("status"), c.get("error", "Failed."))).classes(_DIM)
                return
            _bars(f, s)
            _play_buttons(c.get("clips") or [])
            with ui.row().classes("w-full gap-2 mt-1"):
                ui.button("USE THESE SETTINGS", icon="check", on_click=lambda c=c: _use(c)).props(
                    "color=amber unelevated").classes("font-mono tracking-widest")
                ui.button("REFINE AROUND IT", icon="tune", on_click=lambda c=c: _refine(c)).props(
                    "outline color=grey-5").classes("font-mono").tooltip(
                    "Sample the settings just around this configuration (each nudged down and up)")
                if c["id"] in SP.blend(state):
                    ui.button("IN THE BLEND", icon="blender", on_click=lambda: _select("blend")).props(
                        "flat color=amber").classes("font-mono").tooltip("Open the blend")
                else:
                    ui.button("ADD TO BLEND", icon="add", on_click=lambda c=c: _add_blend(c["id"])).props(
                        "outline color=amber").classes("font-mono").tooltip(
                        "Generate the inflation data as a blend that includes this configuration (or drag its node "
                        "onto the BLEND bucket)")
            _accent_block(c)
            if state.get("target"):
                with ui.expansion("WHAT IT WOULD TEACH · HOW TO TRAIN ON IT", value=True).props(
                        "dense header-class='text-[#aaa] font-mono text-[11px] px-0'").classes("w-full"):
                    _render_strategy(c)

    def _source_accent():
        """The accent analysis of the SOURCE voice (the recordings) on the word markers (vowels, r and the s -> th lisp): what the ACCENT score
        measures every configuration's clips against."""
        from faily.modules import accent as A
        src = ((state.get("target") or {}).get("accent")) or {}
        base_acc = (state.get("base") or {}).get("accent")
        if not src:
            return
        tgt = A.targets(src, base_acc)
        with ui.column().classes("w-full gap-1 mt-1"):
            ui.label("SOURCE VOICE ACCENT — the target every configuration's accent is measured against").classes(_LBL)
            with ui.grid(columns="96px 76px 44px 80px").classes("gap-x-2 gap-y-0 items-center"):
                for h in ("MARKER", "VALUE ± SPREAD", "WORDS", "TARGET FROM"):
                    ui.label(h).classes("text-[#555] font-mono text-[9px] tracking-widest")
                for k, m in A.MARKERS.items():
                    e = src.get(k) or {}
                    v, sp, n = e.get("value"), e.get("spread"), e.get("n") or 0
                    ui.label(m["label"]).classes("text-[#aaa] font-mono text-[10px]").tooltip(m["what"])
                    ui.label("–" if v is None else f"{v:.0f}" + (f" ± {sp:.0f}" if sp else "")).classes(
                        "text-[#f0efec] font-mono text-[10px]")
                    ui.label(str(n)).classes("text-[#f0efec] font-mono text-[10px]")
                    t = tgt.get(k)
                    ui.label("none" if t is None else t["from"]).classes(
                        ("text-amber-300" if t and t["from"] != "recordings" else "text-[#cfe0cf]") + " font-mono text-[10px]")
            rec_space = (state.get("target") or {}).get("space")
            if rec_space:
                from faily.modules import accent_space as AS
                by = AS._by_class(rec_space)
                ui.label("VOWEL SPACE — stressed vowels found in the recordings (tokens per class; a class under "
                         f"{AS.MIN_TARGET} is scored against the base voice instead)").classes(_LBL + " mt-1")
                ui.label("  ".join(f"{c} {len(by.get(c, ()))}" for c in AS.CLASSES)).classes(
                    "text-[#aaa] font-mono text-[9px] leading-snug")
            ui.label(f"Hz, over the recordings' marker words. A marker the recordings show too rarely (under "
                     f"{A.MIN_TARGET_WORDS} words) or implausibly is scored against the base voice instead.").classes(
                "text-[#555] font-mono text-[9px] leading-snug")

    def _accent_block(c: dict):
        """Five vowel / r markers vs the base voice saying the same sentence (modules/accent.py)."""
        from faily.modules import accent as A
        base = state.get("base") or {}
        rec = ((state.get("target") or {}).get("accent")) or {}
        acc = SP.accent_check(c, state)
        with ui.column().classes("w-full gap-1 mt-1"):
            with ui.row().classes("w-full items-center gap-2"):
                ui.label("ACCENT").classes(_LBL)
                if acc is not None:
                    ui.label(f"{len(acc['flags'])} of {acc['measured']} markers flagged" if acc["flags"] else
                             f"no drift on {acc['measured']} markers").classes(
                        ("text-amber-400" if acc["flags"] else "text-[#cfe0cf]") + " font-mono text-[10px]")
            if acc is None:
                ui.label("Not measured — platters sampled before the accent check don't have the marker sentence. "
                         "Sample a new platter.").classes(_DIM + " leading-snug")
                return
            base_name = base.get("label") or "base"
            ds = SP.config_accent(c, state) or {}
            if ds.get("id"):
                from faily.modules import accent_id as AI
                i = ds["id"]
                ui.label(f"ACCENT ID {i['score']:.0f}: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in AI.top(i["mean"], 3))
                         + f" — the clips disagree by {i['spread'] * 100:.0f}%").classes(
                    ("text-amber-300" if i["score"] < 70 else "text-[#cfe0cf]") + " font-mono text-[10px] leading-snug").tooltip(
                    "A pretrained accent classifier (16 English accents) run on every clip. Score = each clip's distance "
                    "from how it hears the recordings, so takes that land on different accents score low. It has no "
                    "Southern / Appalachian class; those show up as us / england / australia.")
            if ds.get("groups"):
                from faily.modules import accent_space as AS
                with ui.row().classes("w-full gap-x-3 gap-y-0 items-center"):
                    for g, v in ds["groups"].items():
                        ui.label(f"{AS.LABELS[g]} {v:.0f}").classes(
                            ("text-amber-300" if v < 60 else "text-[#cfe0cf]") + " font-mono text-[10px]")
                worst = sorted(list(ds.get("classes", {}).items()) + list(ds.get("timing", {}).items()), key=lambda kv: kv[1])[:4]
                if worst:
                    ui.label("furthest from the target: " + ", ".join(f"{k} {v:.0f}" for k, v in worst)).classes(
                        "text-[#777] font-mono text-[9px] leading-snug").tooltip(
                        "Vowel classes are the lexical sets (KIT, TRAP, GOOSE…; +n = before n), measured on every "
                        "stressed vowel of every clip with each voice's formants normalised to its own vowel space; "
                        "rhythm / reduction / flap / contour are timing measures. Each token is scored against the target.")
            with ui.grid(columns="96px 52px 52px 56px 48px").classes("gap-x-2 gap-y-0 items-center"):
                for h in ("MARKER", "CLIPS", base_name.upper()[:7], "RECORD.", "SCORE"):
                    ui.label(h).classes("text-[#555] font-mono text-[9px] tracking-widest")
                for k, m in A.MARKERS.items():
                    row = acc["rows"][k]
                    ui.label(m["label"]).classes(("text-amber-300" if row["flag"] else "text-[#aaa]")
                                                 + " font-mono text-[10px]").tooltip(m["what"])
                    for v in (row["value"], row["ref"], (rec.get(k) or {}).get("value")):
                        ui.label("–" if v is None else f"{v:.0f}").classes("text-[#f0efec] font-mono text-[10px]")
                    sc = (ds.get("markers") or {}).get(k)
                    ui.label("–" if sc is None else f"{sc:.0f}").classes(
                        ("text-amber-300" if sc is not None and sc < 60 else "text-[#cfe0cf]") + " font-mono text-[10px]").tooltip(
                        "Mean over this configuration's clips of the distance from the target (either direction); "
                        "a low score with the CLIPS value near the target means the takes disagree with each other.")
            for f in acc["flags"]:
                ui.label("⚠ " + f).classes("text-amber-300 font-mono text-[10px] leading-snug")
            ui.label(f"Hz, measured on the accent sentence (“{A.MARKER_LINE}”) against {base_name} saying it — a "
                     "General American reference (the flags above). SCORE is each clip's distance from the TARGET — the "
                     "recordings where they show the marker, else the base voice — averaged over the clips, so takes "
                     "that each drift a different way score low. A rough check of six markers, not an accent "
                     "classifier.").classes("text-[#555] font-mono text-[9px] leading-snug")

    def _blend_editor():
        members = SP.blend(state)
        shares = dict((c["id"], sh) for c, sh in SP.blend_shares(state))
        by_id = {c["id"]: c for c in state.get("configs", [])}
        ui.label("BLEND").classes("text-white font-mono text-[15px]")
        if not members:
            ui.label("Empty. Drag configuration nodes onto the BLEND bucket (or use ADD TO BLEND on one) and the "
                     "inflation wizard will generate from all of them: every script category is split across them by "
                     "their shares.").classes(_DIM + " leading-snug")
            return
        free = SP.LIGHTS - sum(v // SP.LIGHT for v in members.values())
        ui.label(f"Every script category is split across these by their share — e.g. 40 conversation lines at 50/50 "
                 f"give 20 to each. {free} of {SP.LIGHTS} lights free; turn lights off on one to give them to "
                 "another.").classes(_DIM + " leading-snug")
        for cid, pts in members.items():
            c = by_id[cid]
            lit = pts // SP.LIGHT
            with ui.row().classes("w-full items-center gap-2 flex-nowrap mt-1"):
                ui.html(PP.rose_svg(c.get("fit") or {}, 34, weights=_W[0]), sanitize=False).style("line-height:0").classes(
                    "cursor-pointer").on("click", lambda cid=cid: _select(cid))
                with ui.column().classes("gap-0 min-w-0 flex-grow"):
                    ui.label(f"{BACKENDS[c['backend']]['label']} · {_settings_text(c)}").classes(
                        "text-[#ddd] font-mono text-[10px] truncate")
                    with ui.row().classes("gap-[3px] flex-nowrap items-center"):
                        for n in range(SP.LIGHTS):
                            on = n < lit
                            ui.element("div").classes("cursor-pointer rounded-full").style(
                                "width:9px;height:9px;" + ("background:#d9a400;box-shadow:0 0 5px #d9a400aa;" if on else
                                                           "background:#1c1c1c;border:1px solid " +
                                                           ("#3a3a3a;" if n < lit + free else "#232323;"))
                            ).on("click", lambda cid=cid, n=n, lit=lit: _blend_light(cid, n, lit))
                ui.label(f"{shares.get(cid, 0) * 100:.0f}%").classes("text-[#f0efec] font-mono text-[12px] w-10 text-right")
                ui.button(icon="close", on_click=lambda cid=cid: _remove_blend(cid)).props(
                    "flat round dense size=xs color=grey-6").tooltip("Take it out of the blend")
        with ui.row().classes("w-full gap-2 mt-2"):
            ui.button("EVEN SPLIT", on_click=_even_blend).props("flat dense color=grey-5").classes("font-mono")
            ui.button("CLEAR", on_click=lambda: (state.__setitem__("blend", {}), _save_view(), _render())).props(
                "flat dense color=grey-6").classes("font-mono")

    def _blend_light(cid: str, n: int, lit: int):
        capped = SP.set_blend_level(state, cid, n if n < lit else n + 1)
        if capped:
            ui.notify("No free lights — turn some off on another member first", type="warning", timeout=2000)
        _save_view()
        _render()

    def _remove_blend(cid: str):
        SP.remove_from_blend(state, cid)
        _save_view()
        _render()

    def _even_blend():
        state["blend"] = SP._even(list(SP.blend(state)))
        _save_view()
        _render()

    def _render_strategy(c: dict):
        t, base = state.get("target") or {}, state.get("base")
        rec = state.get("recordings") or {"clear": True, "enough": True}
        base_label = (base or {}).get("label") or "the base voice"
        inh = SP.inherits(c.get("summary") or {}, c.get("fit") or {}, t)
        acc = SP.accent_check(c, state)
        inh = [{"severity": "strong", "text": f"Pick up an accent: {f}."} for f in (acc or {}).get("flags", [])] + inh
        ui.label("A MODEL TRAINED MOSTLY ON THESE CLIPS WOULD…").classes(_LBL)
        if not inh:
            ui.label("…sound like the recordings on every measure here — nothing stands out.").classes(
                "text-[#cfe0cf] font-mono text-[10px]")
        for x in inh:
            with ui.row().classes("items-start gap-2 flex-nowrap"):
                ui.label("strong" if x["severity"] == "strong" else "mild").classes(
                    ("text-red-400" if x["severity"] == "strong" else "text-amber-400")
                    + " font-mono text-[9px] w-10 shrink-0 mt-[1px]")
                ui.label(x["text"]).classes("text-[#bbb] font-mono text-[10px] leading-snug")
        teach = SP.teachers(c, base, rec)
        ui.label("WHO SHOULD TEACH EACH PART OF THE MODEL").classes(_LBL + " mt-2")
        with ui.grid(columns="104px 54px 54px 1fr").classes("w-full gap-x-2 gap-y-1 items-center"):
            for h in ("PART", "CLIPS", base_label.upper()[:8], "→ BEST TEACHER"):
                ui.label(h).classes("text-[#555] font-mono text-[9px] tracking-widest")
            for a, v in teach.items():
                ui.label(_ASPECT_LABEL[a]).classes("text-[#aaa] font-mono text-[10px]")
                ui.label("–" if v["setup"] is None else f"{v['setup']:.0f}").classes("text-[#f0efec] font-mono text-[10px]")
                ui.label("–" if v["base"] is None else f"{v['base']:.0f}").classes("text-[#f0efec] font-mono text-[10px]")
                best = {"setup": "these clips", "base": f"lock to {base_label}", "recordings": "the recordings"}[v["best"]]
                ui.label(best + ("  (weak)" if v.get("weak") else "")).classes(
                    ("text-red-400" if v.get("weak") else "text-white") + " font-mono text-[10px] font-bold").tooltip(v["why"])
        ui.label("SUGGESTED TRAINING").classes(_LBL + " mt-2")
        for st in SP.recipe(c, base, rec, base_label):
            with ui.column().classes("w-full gap-0 pl-2 border-l-2 border-[#333]"):
                ui.label(st["title"]).classes("text-[#eee] font-mono text-[11px] font-bold")
                ui.label(f"data: {st['data']}  ·  LR {st['lr']:.0e}  ·  ~{st['epochs']} epochs").classes(
                    "text-[#aaa] font-mono text-[10px]")
                ui.label("  ·  ".join(f"{_ASPECT_LABEL[a].lower()}: {_match_text(m, base_label)}"
                                      for a, m in st["match"].items())).classes("text-[#aaa] font-mono text-[10px]")
                ui.label(st["why"]).classes("text-[#777] font-mono text-[10px] leading-snug")
                for w in st.get("warnings", []):
                    ui.label("⚠ " + w).classes("text-red-400 font-mono text-[10px] leading-snug")
        ui.label("These rules come from one character's experiments (eg2); treat them as a starting point.").classes(
            "text-[#555] font-mono text-[9px] mt-1")

    # ── everything ───────────────────────────────────────────────────────────
    def _select(cid: str):
        _selected[0] = cid
        _render_palette()
        _render_tree()
        _render_detail()
        _render_go()

    def _render():
        sel = _selected[0]
        if sel is None or (sel not in ("base", "blend") and not (sel.startswith("avg:") and sel[4:] in SP.backends_in(state))
                           and not any(c["id"] == sel for c in state.get("configs") or [])):
            _selected[0] = _best_id()
        lines = state.get("lines") or []
        lines_lbl.set_text("Lines every configuration speaks — " + " · ".join(
            f"{i + 1}{' (accent check)' if l.get('marker') else ''}: “{l['text']}”" for i, l in enumerate(lines))
            if lines else "")
        finish_box.clear()
        if state and char_name not in _RUNS and any(c.get("status") == "pending" for c in state.get("configs", [])):
            with finish_box:
                ui.button("FINISH THE UNSAMPLED CONFIGURATIONS", on_click=lambda: _launch()).props("flat dense color=amber size=sm")
        _render_palette()
        _render_tree()
        _render_legend()
        _render_detail()
        _render_go()

    def continue_choice() -> tuple[str, str]:
        """(what CONTINUE does, its label): the blend if it has members, else the selected configuration, else plain."""
        members = SP.blend_shares(state)
        if members:
            return "blend", f"CONTINUE WITH THE BLEND ({len(members)} configuration{'s' if len(members) != 1 else ''})"
        c = next((x for x in state.get("configs", []) if x["id"] == _selected[0] and x.get("status") == "done"), None)
        if c is not None:
            return "config", f"CONTINUE WITH {BACKENDS[c['backend']]['label'].upper()} · {_settings_text(c)}"
        return "plain", "CONTINUE"

    def _continue():
        kind, _ = continue_choice()
        if kind == "config":
            c = next(x for x in state.get("configs", []) if x["id"] == _selected[0])
            on_use(c["backend"], c["p1"], c["p2"])        # same as USE THESE SETTINGS
        elif on_continue:
            on_continue(kind)

    def _render_go():
        go_bar.clear()
        kind, label = continue_choice()
        with go_bar:
            with ui.column().classes("gap-0 flex-grow min-w-0"):
                ui.label({"blend": "Ready: the inflation data will be generated from the blend.",
                          "config": "Ready: the inflation data will be generated with the selected configuration.",
                          "plain": "Pick a configuration (or build a BLEND), or continue and choose a backend by hand."}[kind]
                         ).classes("text-[#ddd] font-mono text-[11px]")
                ui.label("Next: script categories and clip count → check the backend → GENERATE").classes(
                    "text-[#777] font-mono text-[10px]")
            ui.button(label, icon="arrow_forward", on_click=_continue).props(
                "color=amber unelevated" if kind != "plain" else "outline color=amber").classes(
                "font-mono tracking-widest")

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
                _render()
                _refresh_status("Sampling…")
            elif kind == "clip":
                _refresh_status(f"Sampling {info['config']['label']} — {info['done']}/{info['total']} clips",
                                info["done"] / max(info["total"], 1))
            elif kind in ("config", "error", "end"):
                _render()
                _refresh_status("Done." if kind == "end" else "", None)
        except RuntimeError:
            pass                                   # this panel's page is gone; the run continues

    def _launch(listeners: set | None = None):
        run = {"cancel": [False], "listeners": set(listeners) if listeners else {_listener}, "state": state}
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
            if not stopped and any(c.get("status") == "pending" for c in state.get("configs", [])):
                try:
                    _launch(run["listeners"])                # added while it ran: sample those too
                except RuntimeError:
                    pass                                     # page gone; they stay pending (FINISH… picks them up)
            else:
                emit("end", {})
                try:
                    _refresh_status("Stopped — FINISH THE UNSAMPLED CONFIGURATIONS to carry on." if stopped else "Done.")
                except RuntimeError:
                    pass
        background_tasks.create(go())
        setup_exp.set_value(False)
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
        _selected[0] = None
        _render_target()
        _launch()

    def _refine(cfg: dict):
        if char_name in _RUNS:
            ui.notify("Wait for the current sampling to finish (or STOP it)", type="warning")
            return
        new = SP.refine_configs(cfg, {c["id"] for c in state.get("configs", [])})
        if not new:
            if SP.children_of(state, cfg["backend"], cfg["id"]):            # refined before: just centre on it
                SP.set_focus(state, cfg["backend"], cfg["id"])
                _selected[0] = cfg["id"]
                _save_view()
                _render()
            else:
                ui.notify("Its neighbours are already on the graph (sampled from another configuration)", type="info")
            return
        state["configs"].extend(new)
        SP.set_focus(state, cfg["backend"], cfg["id"])      # the refined setup becomes its cluster's centre
        SP.set_visible(state, cfg["id"], True)
        _selected[0] = cfg["id"]
        SP.save_state(char_name, state)
        ui.notify(f"Sampling {len(new)} configurations around {cfg['label']}", timeout=3000)
        _launch()

    def _open_add(backend: str, parent: str | None):
        """NEW CONFIGURATION: any settings in the backend's ranges, sampled with the platter's lines."""
        spec = BACKENDS[backend]
        start = next((c for c in state.get("configs", []) if c["id"] == parent), None)
        vals = [start["p1"] if start else spec["param1"]["default"], start["p2"] if start else spec["param2"]["default"]]
        with ui.dialog() as dlg, ui.card().classes("bg-[#111] border border-[#333] gap-3 p-5").style("min-width:420px"):
            ui.label(f"NEW CONFIGURATION — {spec['label']}").classes("text-white font-mono text-xs tracking-widest")
            where = f"under {_settings_text(start)}" if start else "directly under the backend"
            ui.label(f"Sampled with the same {len(state.get('lines') or [])} lines as the rest, then scored like them; "
                     f"it joins the graph {where}.").classes(_DIM + " leading-snug")
            for i, key in enumerate(("param1", "param2")):
                p = spec[key]
                fmt = "%d" if p["step"] >= 1 else "%.2f"
                ui.label(p["label"]).classes("text-[#bbb] font-mono text-[10px] tracking-widest mt-1").tooltip(p["tooltip"])
                with ui.row().classes("w-full items-center gap-3 flex-nowrap"):
                    sl = ui.slider(min=p["min"], max=p["max"], step=p["step"], value=vals[i]).props(
                        "color=amber label").classes("flex-grow")
                    num = ui.number(value=vals[i], min=p["min"], max=p["max"], step=p["step"], format=fmt).props(
                        "dense outlined dark").classes("w-24 font-mono")

                    def from_slider(e, i=i, num=num):
                        vals[i] = e.value
                        if num.value != e.value:
                            num.set_value(e.value)

                    def from_number(e, i=i, sl=sl):
                        if e.value is None:
                            return
                        vals[i] = e.value
                        if sl.value != e.value:
                            sl.set_value(e.value)
                    sl.on_value_change(from_slider)
                    num.on_value_change(from_number)
                ui.label(f"range {p['min']:g} – {p['max']:g}" + (f" · now {vals[i]:g}" if start else "")).classes(
                    "text-[#555] font-mono text-[9px]")

            def go():
                cfg, created = SP.custom_config(state, backend, vals[0], vals[1], parent)
                SP.set_visible(state, cfg["id"], True)
                _selected[0] = cfg["id"]
                _save_view()
                dlg.close()
                if not created:
                    ui.notify(f"Already sampled: {cfg['label']}", type="info")
                    _render()
                    return
                ui.notify(f"Sampling {cfg['label']}", timeout=2500)
                if char_name in _RUNS:
                    _render()                               # the running sampler picks it up when it finishes
                else:
                    _launch()

            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("CANCEL", on_click=dlg.close).props("flat color=grey")
                ui.button("SAMPLE IT", icon="science", on_click=go).props("color=amber unelevated").classes(
                    "font-mono tracking-widest")
        dlg.on("hide", dlg.delete)
        dlg.open()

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
    detach.continue_choice = continue_choice          # the wizard's bottom CONTINUE uses the same choice
    detach.do_continue = _continue

    _draw_choices()
    _render_target()
    _render()
    _refresh_status("Sampling…" if char_name in _RUNS else (
        "Last platter: " + state.get("created", "").replace("T", " ") if state else ""))
    return detach
