"""PALETTE on the SPEAK tab: the character's sample-platter graph (same layout and score glyphs as the
inflation wizard's first step), an info bar about the character, and a NOW node for the settings in use.

Two layers keep it responsive:
  * the PLATTER layer (configurations, backend averages, base voice) is drawn only when the character,
    the platter file, the score weights or the reference mode change;
  * the NOW layer (the amber node and its link) is redrawn on every settings change - a handful of
    elements, so dragging a slider is cheap.

In ZERO SHOT, clicking a configuration loads its backend + settings into the sliders. In EXPRESSION /
CHARACTER (Parler / Piper settings are not platter backends) NOW just shows what is set.

get_char() -> character name | None
get_now()  -> {"label", "sub", "backend": str | None, "p1", "p2", "load": callable | None} | None
"""
from __future__ import annotations

import math

from nicegui import ui

from faily.modules import sample_platter as SP
from faily.modules.vc import BACKENDS
from faily.ui import platter_palette as PP

_MAX_PER_BACKEND = 10
_NODE = 44                       # configuration glyph size (px)
_CENTRE = 58                     # backend-average glyph size (px)
_NOW = 56


def _settings_text(cfg: dict) -> str:
    spec = BACKENDS[cfg["backend"]]

    def one(p, v):
        return f"{p['label'].lower()[:5]} {int(v) if p['step'] >= 1 else f'{v:g}'}"
    return f"{one(spec['param1'], cfg['p1'])} · {one(spec['param2'], cfg['p2'])}"


def _same(cfg: dict, backend: str, p1: float, p2: float) -> bool:
    return cfg["backend"] == backend and abs(cfg["p1"] - p1) < 1e-6 and abs(cfg["p2"] - p2) < 1e-6


def character_facts(char: str | None, live_only: bool) -> dict:
    """What the info bar says about a character. Reads config files only (no audio, no models)."""
    from faily.core import characters as C
    facts: dict = {"name": char}
    cfg = C.get_character(char) if char else None
    if not cfg:
        return facts
    parent = cfg.get("parent")
    chain = []
    cur, seen = parent, set()
    while cur and cur not in seen:                       # ancestry, nearest parent first
        seen.add(cur)
        chain.append(cur)
        cur = (C.get_character(cur) or {}).get("parent")
    facts["base_character"] = chain[-1] if chain else None          # the root everything is inherited from
    facts["parent"] = parent
    allc = C.get_ref_chain(char, include_excluded=True)
    inflated = [c for c in allc if c.get("source") == "inflated"]
    facts["recordings"] = len(allc) - len(inflated)
    facts["inflated"] = len(inflated)
    facts["inflated_active"] = sum(1 for c in inflated if c.get("active", True))
    by_backend: dict[str, int] = {}
    for c in inflated:
        k = c.get("backend") or "unknown"
        by_backend[k] = by_backend.get(k, 0) + 1
    facts["inflated_by_backend"] = by_backend
    used = C.get_ref_chain(char, live_only=live_only)
    facts["cloning_from"] = len(used)
    facts["cloning_inflated"] = sum(1 for c in used if c.get("source") == "inflated")
    try:
        from faily.core import piper_models as PM
        active = next((m for m in PM.list_models(char) if m.get("active")), None)
        if active:
            facts["voice_model"] = active.get("name", active["id"])
            facts["base_voice"] = active.get("base_voice_label") or active.get("base_voice")
    except Exception:                                                    # noqa: BLE001  info only
        pass
    return facts


def build_speak_palette(get_char, get_now):
    """Draws into the current container. Returns update(force=False)."""
    from faily.ui.components import ref_live_only

    with ui.expansion(value=True).props("dense").classes(
            "w-full rounded-lg border border-[#262626] bg-[#111]") as exp:
        with exp.add_slot("header"):
            ui.label("PALETTE — what you are using").classes("text-[#bbb] font-mono text-[11px] tracking-widest")
        facts_row = ui.row().classes("w-full gap-2 px-3 pt-1 items-center flex-wrap")
        note = ui.label("").classes("text-[#777] font-mono text-[10px] leading-snug px-3")
        box = ui.element("div").classes(
            "relative w-full rounded-lg border border-[#1f1f1f] overflow-hidden").style(
            "aspect-ratio: 1.5 / 1; background: radial-gradient(ellipse at 50% 45%, #151515 0%, #0c0c0c 70%);")
        with box:
            static_layer = ui.element("div").classes("absolute inset-0")
            now_layer = ui.element("div").classes("absolute inset-0").style("pointer-events:none;")
        detail = ui.label("").classes("text-[#999] font-mono text-[10px] px-3 pb-2")

    # what the static layer was drawn from; what the NOW layer was drawn from
    drawn: dict = {"static": None, "now": None, "pos": {}, "configs": [], "backends": [], "now_kind": None}
    cache: dict = {"char": None, "stamp": None, "state": None}

    def _platter(char: str | None) -> dict | None:
        """The saved platter, re-read only when its file changes."""
        if not char:
            return None
        try:
            stamp = SP._state_path(char).stat().st_mtime_ns
        except OSError:
            stamp = None
        if cache["char"] == char and cache["stamp"] == stamp:
            return cache["state"]
        st = SP.load_state(char) if stamp else None
        cache.update(char=char, stamp=stamp, state=st)
        return st

    # ── info bar ─────────────────────────────────────────────────────────────
    def _chip(label: str, value: str, tip: str = "", hot: bool = False):
        with ui.element("div").classes(
                "flex items-baseline gap-1 px-2 py-[2px] rounded border "
                + ("border-amber-500/40 bg-[#1a1500]" if hot else "border-[#262626] bg-[#0e0e0e]")) as el:
            ui.label(label).classes("text-[#666] font-mono text-[9px] tracking-widest")
            ui.label(value).classes(("text-amber-300" if hot else "text-[#ccc]") + " font-mono text-[11px]")
        if tip:
            el.tooltip(tip)

    def _draw_facts(f: dict):
        facts_row.clear()
        with facts_row:
            if not f.get("name"):
                return
            if f.get("parent"):
                _chip("BASE CHARACTER", f["base_character"] or f["parent"],
                      f"{f['name']} is a variant of {f['parent']}" + (f", which comes from {f['base_character']}"
                                                                        if f["base_character"] != f["parent"] else ""))
                if f["parent"] != f["base_character"]:
                    _chip("PARENT", f["parent"])
            else:
                _chip("BASE CHARACTER", "this one", "A base character: it has its own recordings.")
            _chip("RECORDINGS", str(f.get("recordings", 0)), "Real recordings (own + inherited)")
            n_inf = f.get("inflated", 0)
            by = f.get("inflated_by_backend") or {}
            tip = ", ".join(f"{BACKENDS.get(k, {}).get('label', k)}: {v}" for k, v in sorted(by.items())) or "none yet"
            _chip("INFLATED", f"{n_inf}" + (f" ({f['inflated_active']} on)" if n_inf and f["inflated_active"] != n_inf else ""),
                  "Synthetic (generated) clips - " + tip)
            _chip("CLONING FROM", f"{f.get('cloning_from', 0)} clips"
                  + (f" · {f['cloning_inflated']} inflated" if f.get("cloning_inflated") else ""),
                  "What zero-shot generation uses as the reference right now (the CLONE FROM switch)", hot=True)
            if f.get("base_voice"):
                _chip("PIPER BASE VOICE", str(f["base_voice"]), f"Active voice model: {f.get('voice_model', '')}")

    # ── static layer: the platter ────────────────────────────────────────────
    def _draw_static(state: dict | None, weights: dict, has_char: bool) -> None:
        static_layer.clear()
        drawn["pos"], drawn["configs"], drawn["backends"] = {}, [], []
        ranked = [c for c in SP.ranked(state or {}) if c.get("status") == "done"]
        backends = list(dict.fromkeys(c["backend"] for c in ranked))
        if not has_char:
            note.set_text("Pick a character to see where these settings sit among its sampled configurations.")
        elif not ranked:
            note.set_text("This character has no sample platter yet — run one from INFLATE DATA to compare "
                          "configurations here.")
        else:
            note.set_text("Each node is a configuration sampled for this character, scored against its recordings. "
                          "The dashed amber node is what you have set now.")
        centres, base_pt = PP.cluster_layout(len(backends))
        nodes: list[dict] = []
        links: list[tuple[str, str, str]] = []
        for b, (cx, cy) in zip(backends, centres):
            kids = [c for c in ranked if c["backend"] == b][:_MAX_PER_BACKEND]
            avg = SP.backend_average(state, b)
            cid = f"avg:{b}"
            nodes.append({"id": cid, "kind": "centre", "x": cx, "y": cy, "size": _CENTRE, "pinned": True,
                          "c": {"id": cid, "fit": avg, "status": "done"},
                          "label": f"{BACKENDS[b]['label']} · avg of {avg['n']}"})
            ring = PP.ring_around(cx, cy, len(kids), PP.ring_radius(len(backends), len(kids)))
            for (x, y), c in zip(ring, kids):
                nodes.append({"id": c["id"], "kind": "child", "x": x, "y": y, "size": _NODE, "c": c,
                              "label": _settings_text(c)})
                links.append((cid, c["id"], "child"))
        base = (state or {}).get("base")
        if base and base.get("status") == "done" and backends:
            nodes.append({"id": "base", "kind": "base", "x": base_pt[0], "y": base_pt[1], "size": 46, "pinned": True,
                          "c": {"id": "base", "fit": base.get("fit") or {}, "status": "done"},
                          "label": f"BASE · {base['label']}"})
            links += [("base", f"avg:{b}", "base") for b in backends]
        for nd in nodes:
            nd["r"] = nd["size"] / 2 + PP.LABEL_ROOM
        PP.relax(nodes)
        at = {nd["id"]: (nd["x"], nd["y"]) for nd in nodes}
        drawn["pos"] = {nd["id"]: (nd["x"], nd["y"], nd["size"]) for nd in nodes}
        drawn["configs"] = [nd["c"] for nd in nodes if nd["kind"] == "child"]
        drawn["backends"] = backends
        with static_layer:
            ui.html(PP.edges_svg([(at[a], at[b], k) for a, b, k in links if a in at and b in at]),
                    sanitize=False).classes("absolute inset-0 w-full h-full")
            for nd in nodes:
                _dab(nd, weights)

    def _dab(nd: dict, weights: dict):
        c, size = nd["c"], nd["size"]
        child = nd["kind"] == "child"
        col = ui.column().classes("absolute items-center gap-0 select-none group" + (" cursor-pointer" if child else "")).style(
            f"left:{nd['x']:.2f}%;top:{nd['y']:.2f}%;transform:translate(-50%,-{size / 2:.0f}px);"
            f"width:{size + 70}px;z-index:1;")
        with col:
            ui.html(PP.rose_svg(c.get("fit") or {}, size, dashed=nd["kind"] == "base", weights=weights),
                    sanitize=False).classes("rounded-full group-hover:brightness-125").style(
                "line-height:0;" + ("box-shadow:0 0 0 1px #3d3d3a;" if nd["kind"] == "centre" else ""))
            ui.label(nd["label"]).classes("text-[#9a9990] text-[9px] font-mono mt-1 text-center leading-tight")
        if child:
            # reads the CURRENT loader each time, so it works from whichever sub-tab is showing
            col.on("click", lambda c=c: _load(c))
            col.tooltip("Load these settings (ZERO SHOT)")

    def _load(c: dict):
        now = get_now()
        if now and now.get("load"):
            now["load"](c["backend"], c["p1"], c["p2"])
        else:
            ui.notify("Switch to ZERO SHOT to load a configuration's settings", type="info", timeout=2000)

    # ── NOW layer ────────────────────────────────────────────────────────────
    def _now_spot(anchor: tuple[float, float] | None) -> tuple[float, float]:
        """Where the NOW node goes: beside its anchor, on whichever side is furthest from every other node."""
        if anchor is None:
            return (50.0, 50.0) if not drawn["pos"] else (50.0, 90.0)
        ax, ay = anchor
        best, best_d = (ax + 8, ay - 10), -1.0
        for k in range(12):
            for rad in (9.0, 13.0):
                a = 2 * math.pi * k / 12
                x, y = ax + rad * math.cos(a), ay + rad * PP.ASPECT * math.sin(a)
                if not (8 <= x <= 92 and 10 <= y <= 88):
                    continue
                d = min((math.hypot((x - px) / 100 * PP.BOX_W, (y - py) / 100 * PP.BOX_H)
                         for nid, (px, py, _) in drawn["pos"].items()), default=999.0)
                if d > best_d:
                    best, best_d = (x, y), d
        return best

    def _draw_now(now: dict | None):
        now_layer.clear()
        matched_id = None
        anchor = None
        if now and now.get("backend") and drawn["pos"]:
            for c in drawn["configs"]:
                if _same(c, now["backend"], now["p1"], now["p2"]):
                    matched_id = c["id"]
                    break
            key = matched_id or f"avg:{now['backend']}"
            if key in drawn["pos"]:
                anchor = drawn["pos"][key][:2]
        if matched_id:
            detail.set_text("These exact settings were sampled — they're the ringed configuration.")
        elif now and now.get("backend") and now["backend"] in drawn["backends"]:
            detail.set_text("These exact settings were not sampled; the NOW node sits by its backend's cluster.")
        elif now and now.get("backend") and drawn["pos"]:
            detail.set_text(f"{BACKENDS[now['backend']]['label']} has not been sampled for this character.")
        else:
            detail.set_text("")
        if not now:
            return
        x, y = _now_spot(anchor)
        with now_layer:
            if anchor:
                ui.html(PP.edges_svg([(anchor, (x, y), "lit")]), sanitize=False).classes("absolute inset-0 w-full h-full")
            if matched_id:
                mx, my, msize = drawn["pos"][matched_id]
                ui.element("div").classes("absolute rounded-full").style(
                    f"left:{mx:.2f}%;top:{my:.2f}%;width:{msize + 10}px;height:{msize + 10}px;"
                    f"transform:translate(-50%,-{msize / 2 + 5:.0f}px);border:2px solid #f59e0b;"
                    "box-shadow:0 0 16px rgba(245,158,11,0.55);")
            with ui.column().classes("absolute items-center gap-0 select-none").style(
                    f"left:{x:.2f}%;top:{y:.2f}%;transform:translate(-50%,-{_NOW / 2:.0f}px);width:{_NOW + 110}px;z-index:4;"):
                with ui.element("div").classes("flex items-center justify-center rounded-full").style(
                        f"width:{_NOW}px;height:{_NOW}px;border:2px dashed #f59e0b;background:rgba(245,158,11,0.10);"
                        "box-shadow:0 0 18px rgba(245,158,11,0.35);"):
                    ui.label("NOW").classes("font-mono text-[11px] tracking-widest text-amber-400")
                ui.label(now["label"]).classes("text-amber-300 text-[10px] font-mono mt-1 text-center leading-tight")
                if now.get("sub"):
                    ui.label(now["sub"]).classes("text-[#9a9990] text-[9px] font-mono text-center leading-tight")

    # ── update ───────────────────────────────────────────────────────────────
    def update(force: bool = False) -> None:
        char, now = get_char(), get_now()
        live_only = ref_live_only()
        state = _platter(char)
        weights = SP.current_weights()
        w_key = tuple(sorted(weights.items()))
        s_sig = (char, cache["stamp"], w_key)
        if force or s_sig != drawn["static"]:
            drawn["static"] = s_sig
            _draw_static(state, weights, bool(char))
            drawn["now"] = None                        # positions changed: the NOW layer follows
        try:
            from faily.core import characters as C
            cfg_stamp = C._cfg(char).stat().st_mtime_ns if char else None   # clips added / switched off
        except OSError:
            cfg_stamp = None
        f_sig = (char, cfg_stamp, live_only)
        if force or f_sig != drawn.get("facts"):
            drawn["facts"] = f_sig
            _draw_facts(character_facts(char, live_only))
        n_sig = repr({k: v for k, v in (now or {}).items() if k != "load"})
        if n_sig != drawn["now"]:
            drawn["now"] = n_sig
            _draw_now(now)

    update(force=True)
    ui.timer(0.25, update)
    return update
