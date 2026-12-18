"""Shared UI building blocks."""
import asyncio
import json
import traceback
from pathlib import Path
from urllib.parse import quote
from nicegui import ui

_LBL = "text-[#555] font-mono text-[10px] tracking-widest"
_DIM = "text-[#444] font-mono text-xs"

# registered by build_edit_tab() via set_edit_callback()
_edit_fn: list = [lambda path, char_name=None: None]

# registered by build_daw_tab() via set_daw_callback()
_daw_fn: list = [lambda path, char_name=None: None]


def set_edit_callback(fn) -> None:
    _edit_fn[0] = fn


def set_daw_callback(fn) -> None:
    _daw_fn[0] = fn


def send_to_edit(path: Path, char_name: str | None = None) -> None:
    _edit_fn[0](path, char_name)


def send_to_daw(path: Path, char_name: str | None = None) -> None:
    _daw_fn[0](path, char_name)


def section_label(text: str):
    ui.label(text).classes(_LBL)


def show_error(exc: Exception) -> None:
    text = traceback.format_exc() or str(exc)
    with ui.dialog() as dlg, ui.card().classes("bg-[#1a1a1a] border border-[#3a1a1a] max-w-2xl w-full"):
        with ui.row().classes("w-full justify-between items-center mb-2"):
            ui.label("ERROR").classes("text-red-500 font-mono text-xs tracking-widest")
            ui.button(icon="close", on_click=dlg.close).props("flat dense color=grey")
        (
            ui.textarea(value=text)
            .props("readonly outlined dark dense")
            .classes("w-full font-mono text-[11px]")
            .style("min-height:160px")
        )
        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Copy", icon="content_copy", on_click=lambda: ui.clipboard.write(text)).props("flat dense color=amber")
            ui.button("Close", on_click=dlg.close).props("flat dense color=grey")
    dlg.open()


def model_picker(options: dict, default: str, on_change) -> ui.column:
    """Selectable list with per-option hover tooltips.

    options: {key: {"label": str, "desc": str, "available": bool (default True),
              "unavailable_label": str (default "soon")}}
    on_change(key: str) — sync or async, called on selection.
    """
    _active = [default]
    col = ui.column().classes("w-full gap-1")

    def _rebuild():
        col.clear()
        with col:
            for key, info in options.items():
                active = _active[0] == key
                available = info.get("available", True)
                border = (
                    "border-amber-500/60 bg-[#1a1500]" if active
                    else "border-[#1e1e1e] hover:border-[#333] hover:bg-[#111]"
                )
                text = (
                    "text-amber-400" if active
                    else "text-[#555]" if not available
                    else "text-[#888]"
                )
                cursor = "cursor-pointer" if available else "cursor-not-allowed"
                with ui.row().classes(
                    f"w-full items-center gap-2 px-3 py-1.5 rounded border {border} {text} {cursor}"
                ).tooltip(info.get("desc", "")) as row:
                    ui.icon(
                        "radio_button_checked" if active else "radio_button_unchecked",
                        size="13px",
                    ).classes("shrink-0")
                    ui.label(info["label"]).classes("font-mono text-[10px] flex-grow")
                    if not available:
                        ui.label(info.get("unavailable_label", "soon")).classes(
                            "font-mono text-[9px] text-[#333] shrink-0"
                        )

                    if available:
                        def _click(k=key):
                            _active[0] = k
                            _rebuild()
                            result = on_change(k)
                            if asyncio.iscoroutine(result):
                                asyncio.ensure_future(result)
                        row.on("click", _click)

    _rebuild()

    def select(key: str, notify: bool = True):
        """Select an option from code (e.g. loading saved settings); on_change runs unless notify=False."""
        if key not in options or not options[key].get("available", True):
            return
        _active[0] = key
        _rebuild()
        if notify:
            result = on_change(key)
            if asyncio.iscoroutine(result):
                asyncio.ensure_future(result)
    col.select = select
    return col


# ── one-click audio playback ─────────────────────────────────────────────────
# A single hidden <audio> for every list-row play button, so clicking play
# plays immediately instead of revealing a player that needs a second click.
# Clicking the playing clip pauses it; buttons carrying data-faily-play=<url>
# show pause while that url plays. The handler runs in the browser (js_handler)
# so the click counts as the user gesture autoplay rules require.
AUDIO_JS = """
window.failyPlay = (function () {
  const a = new Audio();
  let cur = null;
  const btns = u => [...document.querySelectorAll('[data-faily-play]')].filter(b => b.dataset.failyPlay === u);
  const icon = (u, name) => btns(u).forEach(b => { const i = b.querySelector('.q-icon'); if (i) i.textContent = name; });
  const stopped = () => { if (cur) icon(cur, 'play_arrow'); cur = null; };
  a.addEventListener('ended', stopped);
  a.addEventListener('error', stopped);
  function play(u) {
    if (cur === u && !a.paused) { a.pause(); stopped(); return; }
    stopped();
    a.pause(); a.src = u; cur = u; icon(u, 'pause');
    a.play().catch(stopped);
  }
  // Call from a real click before audio that is generated asynchronously:
  // once this element has played from a gesture, later play() calls are allowed.
  play.prime = function () {
    a.src = 'data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=';
    a.play().catch(() => {});
  };
  return play;
})();
"""


def install_audio_js() -> None:
    """Call once per page (app.index) before any bind_play()."""
    ui.add_head_html(f"<script>{AUDIO_JS}</script>")


def bind_play(*els, url: str) -> None:
    """Clicking any of els plays `url` right away (click again to pause)."""
    for el in els:
        el.on("click", js_handler=f"() => window.failyPlay({json.dumps(url)})")
        if isinstance(el, ui.button):
            el._props["data-faily-play"] = url


# A long-lived element (created once by the app, outside every tab) that wizards put their
# dialogs under, so rebuilding a tab can't delete a dialog that is minimized or still running.
_OVERLAY: list = [None]


def set_overlay_host(el) -> None:
    _OVERLAY[0] = el


def overlay_host():
    return _OVERLAY[0]


_REF_TOGGLES: list = []


def ref_mode_toggle(on_change=lambda: None):
    """'Live + inflated' / 'Live only' switch for which clips zero-shot generation clones from.
    One shared, saved setting: every toggle on every tab stays in step."""
    from faily.core.settings import get_zero_shot_reference, set_zero_shot_reference
    tg = ui.toggle(
        {"all": "Recordings + inflated", "live": "Recordings only"}, value=get_zero_shot_reference(),
    ).props("dense no-caps unelevated toggle-color=amber text-color=grey-6")
    tg.tooltip(
        "What the voice is cloned from. Including the inflated clips gives the model more to go on "
        "and a steadier result; recordings only keeps it closest to the real voice (the inflated "
        "clips are themselves generated, so they pull it a little toward the generator)."
    )

    def _changed(e):
        set_zero_shot_reference(e.value)
        for other in list(_REF_TOGGLES):
            if other is not tg and other.value != e.value:
                try:
                    other.set_value(e.value)
                except Exception:
                    _REF_TOGGLES.remove(other)
        on_change()
    tg.on_value_change(_changed)
    _REF_TOGGLES.append(tg)
    return tg


def ref_live_only() -> bool:
    from faily.core.settings import get_zero_shot_reference
    return get_zero_shot_reference() == "live"


def ref_counts_text(name: str) -> str:
    """'12 recordings · 340 inflated' (what a character offers as reference audio)."""
    from faily.core.characters import get_ref_chain
    chain = get_ref_chain(name)
    n_inf = sum(1 for c in chain if c.get("source") == "inflated")
    live = len(chain) - n_inf
    return f"{live} recording{'s' if live != 1 else ''}" + (f" · {n_inf} inflated" if n_inf else "")


# Two-pane tabs (controls | output, library | details): the divider sits a third of the way across, with a
# floor so the left pane never gets cramped on a small window. min-w-0 on the panes lets them shrink instead
# of pushing a horizontal scrollbar in.
SPLIT_COLUMNS = "minmax(340px, 1fr) 2fr"


def prime_audio(btn) -> None:
    """For a button whose handler generates audio and then calls play_url()."""
    btn.on("click", js_handler="() => window.failyPlay.prime()")


def output_url(path: Path) -> str:
    """URL for a file under outputs/, stamped with its modification time. Files
    get regenerated under the same name (same text, different model); without the
    stamp the browser keeps showing/playing the previous copy. The path is
    percent-encoded: a character called "e#2" would otherwise end the URL at "#"."""
    p = Path(path)
    rel = quote(p.relative_to(Path("outputs")).as_posix())
    try:
        return f"/outputs/{rel}?v={p.stat().st_mtime_ns}"
    except OSError:
        return f"/outputs/{rel}"


def play_url(url: str) -> None:
    ui.run_javascript(f"window.failyPlay({json.dumps(url)})")


def preview_meter(player: ui.audio):
    """A 'buffering' bar for batch-generated clips (see vc.generate's chunked
    path) — grows toward an estimated total length as chunks land on disk, and
    hot-swaps the player's audio source to include newly-ready audio without
    resetting playback position, so you can listen to what's done while the
    rest keeps generating in the background — like scrubbing a slow stream.

    Returns update(preview: dict | None) — call it with vc.generate's
    preview_ref each tick (e.g. from the existing progress-poll timer). An
    empty/falsy preview hides the bar.
    """
    bar = ui.linear_progress(value=0, size="6px").props("color=amber").classes("w-full rounded")
    bar.set_visibility(False)
    label = ui.label("").classes("text-[#444] font-mono text-[9px]")
    _last_ready = [-1.0]

    def update(preview: dict | None):
        if not preview:
            bar.set_visibility(False)
            label.set_text("")
            _last_ready[0] = -1.0
            return

        ready = preview.get("ready_seconds", 0.0)
        total = max(preview.get("estimated_total_seconds", 0.0), ready, 0.01)
        done = preview.get("done", False)

        bar.set_visibility(not done)
        bar.set_value(min(1.0, ready / total))
        label.set_text(
            f"{ready:.1f}s ready" if done else f"buffering…  {ready:.1f}s  /  ~{total:.1f}s estimated"
        )

        path = preview.get("path")
        if path and ready > _last_ready[0] + 0.05:
            _last_ready[0] = ready
            url = f"{output_url(Path(path)).split('?')[0]}?t={ready:.2f}"
            ui.run_javascript(f"""
                try {{
                    const el = getElement({player.id}).$el ?? getElement({player.id});
                    const audio = el.tagName === 'AUDIO' ? el : el.querySelector('audio');
                    if (audio) {{
                        const wasPlaying = !audio.paused;
                        const t = audio.currentTime;
                        audio.src = "{url}";
                        audio.currentTime = t;
                        if (wasPlaying) {{ audio.play().catch(() => {{}}); }}
                    }}
                }} catch (e) {{}}
            """)

    return update


def output_panel(get_history_dir, get_char_name=None, tile_output: bool = False):
    """
    Builds the right-hand output column.

    get_history_dir: callable returning the folder whose clips HISTORY lists —
    the selected character's history/, or misc/ with none (foley: the foley
    folder). Call the returned reload_history() after the selection changes.

    tile_output: when True, CURRENT OUTPUT renders generated candidates as a
    grid of square tiles (with the same per-clip actions as history rows)
    instead of a single wide audio bar. Use set_candidates() to populate it.

    Returns (progress_bar, model_loader, main_player, status_label,
             compare_player, compare_section, add_history_fn, set_candidates_fn,
             reload_history_fn).
    """
    with ui.column().classes("gap-4 p-8 w-full h-full overflow-hidden"):

        # ── state indicators (mutually exclusive) ─────────────────────────
        model_loader = ui.row().classes("items-center gap-3 h-8")
        model_loader.set_visibility(False)
        with model_loader:
            ui.html(
                '<div class="faily-loader">'
                + "".join("<span></span>" * 7)
                + "</div>"
            )
            ui.label("LOADING MODEL").classes(
                "text-amber-500 font-mono text-[10px] tracking-widest"
            )

        progress_bar = (
            ui.linear_progress(value=0, size="4px")
            .props("color=amber")
            .classes("w-full rounded")
        )
        progress_bar.set_visibility(False)

        # ── current output ────────────────────────────────────────────────
        section_label("CURRENT OUTPUT")
        if tile_output:
            main_player = None
            status = ui.label("—").classes(_DIM)
            candidates_grid = ui.element("div").classes("w-full grid gap-3").style(
                "grid-template-columns: repeat(auto-fill, minmax(170px, 1fr))"
            )
        else:
            main_player = ui.audio("").classes("w-full rounded")
            status = ui.label("—").classes(_DIM)

        ui.separator().classes("my-1 opacity-20")

        # ── compare ───────────────────────────────────────────────────────
        compare_section = ui.column().classes("gap-2 w-full")
        compare_section.set_visibility(False)
        with compare_section:
            section_label("COMPARE")
            compare_player = ui.audio("").classes("w-full rounded")
            compare_name = ui.label("").classes("text-[#333] font-mono text-[9px]")

        ui.separator().classes("my-1 opacity-20")

        # ── history ───────────────────────────────────────────────────────
        section_label("HISTORY")
        history_scroll = ui.scroll_area().classes("w-full flex-grow").style(
            "max-height:260px; min-height:80px"
        )
        with history_scroll:
            history_col_el = ui.column().classes("w-full gap-1")

    # ── pre-populate from disk ─────────────────────────────────────────────
    def _open_ref_dialog(path: Path, transcript: str):
        name = get_char_name() if get_char_name else None
        if not name:
            ui.notify("No character selected", type="warning")
            return
        from faily.core.characters import get_character, add_ref_clip, list_characters
        if not get_character(name):
            ui.notify(f"'{name}' is not a saved character yet", type="warning")
            return

        all_chars = list_characters()
        options = {c["name"]: c["name"] for c in all_chars}

        with ui.dialog() as dlg, ui.card().classes(
            "bg-[#111] border border-[#2a2a2a] min-w-[400px] gap-3"
        ):
            ui.label("ADD TO REFERENCE POOL").classes(
                "text-amber-400 font-mono text-[10px] tracking-widest"
            )
            ui.label("TRANSCRIPT").classes("text-[#444] font-mono text-[10px] tracking-widest")
            field = (
                ui.textarea(value=transcript)
                .props("outlined dark rows=3")
                .classes("w-full font-mono text-[11px]")
            )
            ui.label("CHARACTER").classes("text-[#444] font-mono text-[10px] tracking-widest")
            target_select = (
                ui.select(options=options, value=name)
                .props("outlined dark dense")
                .classes("w-full")
            )

            def _add():
                try:
                    add_ref_clip(target_select.value, path, field.value.strip())
                    dlg.close()
                    ui.notify(f"Added to {target_select.value}", type="positive", timeout=2000)
                except Exception as exc:
                    show_error(exc)

            with ui.row().classes("w-full justify-end gap-2 mt-1"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense color=grey")
                ui.button("ADD TO REFS", icon="mic", on_click=_add).props(
                    "color=amber unelevated dense"
                ).classes("font-mono text-[10px]")
        dlg.open()

    def _fav(path: Path, transcript: str = ""):
        name = get_char_name() if get_char_name else None
        if not name:
            ui.notify("No character selected", type="warning")
            return
        from faily.core.characters import get_character, add_clip_to_favorites
        if not get_character(name):
            ui.notify(f"'{name}' is not a saved character yet", type="warning")
            return
        try:
            add_clip_to_favorites(name, path)
            ui.notify(f"Added to {name} favorites", type="positive", timeout=2000)
            # A favorite is a signal this clip came out well — surface the
            # option to also promote it into the reference pool right away,
            # instead of leaving that action to be found later.
            _open_ref_dialog(path, transcript)
        except Exception as exc:
            show_error(exc)

    def _download_local(path: Path):
        # Served to the browser, not copied on the host — the server may not
        # be the machine the user is sitting at.
        try:
            ui.download.file(path, path.name)
        except Exception as exc:
            show_error(exc)

    def _make_row(path: Path, transcript: str = ""):
        with history_col_el:
            with ui.row().classes(
                "w-full items-center gap-2 px-3 py-1 rounded "
                "hover:bg-[#1e1e1e] border border-[#1e1e1e] hover:border-[#333]"
            ):
                ui.icon("audio_file", size="14px").classes(
                    "text-amber-500 shrink-0 cursor-pointer"
                ).on("click", lambda p=path: _load_compare(p))
                ui.label(path.name).classes(
                    "text-[#888] font-mono text-[10px] truncate flex-grow cursor-pointer"
                ).on("click", lambda p=path: _load_compare(p))
                if get_char_name is not None:
                    ui.button(
                        icon="add_reaction",
                        on_click=lambda p=path, t=transcript: _open_ref_dialog(p, t),
                    ).props("flat dense color=grey").classes("shrink-0").tooltip(
                        "Add to character reference pool"
                    )
                    ui.button(
                        icon="favorite_border",
                        on_click=lambda p=path, t=transcript: _fav(p, t),
                    ).props("flat dense color=grey").classes("shrink-0").tooltip("Favorite")
                ui.button(
                    icon="queue_music",
                    on_click=lambda p=path: _daw_fn[0](
                        p, get_char_name() if get_char_name else None
                    ),
                ).props("flat dense color=grey").classes("shrink-0").tooltip("Send to DAW")
                ui.button(
                    icon="tune",
                    on_click=lambda p=path: _edit_fn[0](
                        p, get_char_name() if get_char_name else None
                    ),
                ).props("flat dense color=grey").classes("shrink-0").tooltip("Send to Edit tab")
                ui.button(icon="file_download", on_click=lambda p=path: _download_local(p)).props(
                    "flat dense color=grey"
                ).classes("shrink-0").tooltip("Download")

    def _load_compare(path: Path):
        compare_player.set_source(output_url(path))
        compare_name.set_text(f"▶  {path.stem}")
        compare_section.set_visibility(True)

    def add_to_history(path: Path, transcript: str = ""):
        _make_row(path, transcript)

    def _make_tile(path: Path, transcript: str = ""):
        with ui.column().classes(
            "relative w-full items-center rounded-lg "
            "border border-[#1e1e1e] hover:border-[#333] bg-[#111] p-2 gap-1"
        ):
            audio_el = ui.audio(output_url(path)).props("controls=false").classes("hidden")
            with ui.row().classes("items-center justify-center gap-0 no-wrap"):
                back_btn = ui.button(icon="replay_5").props("round flat dense color=grey").tooltip("Back 5 s")
                play_btn = ui.button(icon="play_arrow").props("round flat color=amber size=lg")
                fwd_btn = ui.button(icon="forward_5").props("round flat dense color=grey").tooltip("Forward 5 s")
            seek = ui.element("input").props("type=range min=0 max=1000 value=0").classes("w-full").style(
                "accent-color:#f59e0b; cursor:pointer"
            )
            time_lbl = ui.label("0:00 / 0:00").classes("text-[#666] font-mono text-[9px]")
            with ui.row().classes("w-full items-center gap-1 no-wrap"):
                vol_btn = ui.button(icon="volume_up").props("flat dense round size=sm color=grey").tooltip("Mute / unmute")
                vol = ui.element("input").props("type=range min=0 max=100 value=100").classes("flex-grow min-w-0").style(
                    "accent-color:#f59e0b; cursor:pointer").tooltip("Volume (shared by every output tile)")

            # All client-side: no server round trip per tick, so scrubbing stays smooth.
            au = (f"(()=>{{const e=getElement({audio_el.id}).$el;"
                  "return e.tagName==='AUDIO'?e:e.querySelector('audio');})()")
            sk = f"getElement({seek.id}).$el"
            tl = f"getElement({time_lbl.id}).$el"
            pb = f"getElement({play_btn.id}).$el.querySelector('.q-icon')"
            fmt = "(t=>{t=isFinite(t)?t:0;return Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');})"
            sync = (f"()=>{{const a={au};const d=isFinite(a.duration)?a.duration:0;"
                    f"if(document.activeElement!==({sk}))({sk}).value=d?a.currentTime/d*1000:0;"
                    f"({tl}).textContent={fmt}(a.currentTime)+' / '+{fmt}(d);}}")
            play_btn.on("click", js_handler=(
                f"()=>{{const a={au};if(a.paused)a.play();else a.pause();}}"))
            back_btn.on("click", js_handler=f"()=>{{const a={au};a.currentTime=Math.max(0,a.currentTime-5);}}")
            fwd_btn.on("click", js_handler=(
                f"()=>{{const a={au};a.currentTime=Math.min(isFinite(a.duration)?a.duration:1e9,a.currentTime+5);}}"))
            seek.on("input", js_handler=(
                f"(ev)=>{{const a={au};if(isFinite(a.duration))a.currentTime=ev.target.value/1000*a.duration;}}"))
            for ev in ("timeupdate", "loadedmetadata", "durationchange", "seeked"):
                audio_el.on(ev, js_handler=sync)
            # volume: one remembered level for every tile; the button mutes without losing the level
            vi = f"getElement({vol_btn.id}).$el.querySelector('.q-icon')"
            vs = f"getElement({vol.id}).$el"
            vol_apply = (f"()=>{{const a={au};let v=100;try{{v=+(localStorage.getItem('failyVol')??100);}}catch(e){{}}"
                         f"a.volume=Math.min(1,Math.max(0,v/100));({vs}).value=v;"
                         f"({vi}).textContent=(a.muted||v==0)?'volume_off':v<50?'volume_down':'volume_up';}}")
            vol.on("input", js_handler=(
                f"(ev)=>{{const a={au};const v=+ev.target.value;a.volume=v/100;a.muted=false;"
                "try{localStorage.setItem('failyVol',v);}catch(e){}"
                f"({vi}).textContent=v==0?'volume_off':v<50?'volume_down':'volume_up';}}"))
            vol_btn.on("click", js_handler=(
                f"()=>{{const a={au};a.muted=!a.muted;"
                f"({vi}).textContent=(a.muted||a.volume==0)?'volume_off':a.volume<0.5?'volume_down':'volume_up';}}"))
            audio_el.on("loadedmetadata", js_handler=vol_apply)
            ui.timer(0.3, lambda: ui.run_javascript(f"({vol_apply})()"), once=True)
            audio_el.on("play", js_handler=f"()=>{{({pb}).textContent='pause';}}")
            for ev in ("pause", "ended"):
                audio_el.on(ev, js_handler=f"()=>{{({pb}).textContent='play_arrow';}}")

            ui.label(path.stem).classes(
                "text-[#888] font-mono text-[9px] truncate w-full text-center"
            )
            with ui.row().classes("gap-0 justify-center flex-wrap"):
                if get_char_name is not None:
                    ui.button(
                        icon="add_reaction",
                        on_click=lambda p=path, t=transcript: _open_ref_dialog(p, t),
                    ).props("flat dense color=grey size=sm").classes("shrink-0").tooltip(
                        "Add to character reference pool"
                    )
                    ui.button(
                        icon="favorite_border",
                        on_click=lambda p=path, t=transcript: _fav(p, t),
                    ).props("flat dense color=grey size=sm").classes("shrink-0").tooltip("Favorite")
                ui.button(
                    icon="tune",
                    on_click=lambda p=path: _edit_fn[0](
                        p, get_char_name() if get_char_name else None
                    ),
                ).props("flat dense color=grey size=sm").classes("shrink-0").tooltip("Send to Edit tab")
                ui.button(icon="file_download", on_click=lambda p=path: _download_local(p)).props(
                    "flat dense color=grey size=sm"
                ).classes("shrink-0").tooltip("Download")

    def set_candidates(items: list[tuple[Path, str]]):
        """Populate CURRENT OUTPUT with a grid of square tiles (tile_output mode only)."""
        if not tile_output:
            return
        candidates_grid.clear()
        with candidates_grid:
            for path, transcript in items:
                _make_tile(path, transcript)

    def reload_history():
        history_col_el.clear()
        output_dir = get_history_dir()
        existing = sorted(output_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True) \
            if output_dir.exists() else []
        for p in existing[:30]:
            _make_row(p)

    reload_history()

    return (
        progress_bar, model_loader, main_player, status,
        compare_player, compare_section, add_to_history, set_candidates, reload_history,
    )
