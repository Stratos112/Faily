import asyncio
import re
from contextlib import nullcontext
from nicegui import ui, run as ni_run
from pathlib import Path
from faily.modules.vc import (
    tune_generate, STAGE2_BACKENDS,
    generate as vc_generate, BACKENDS,
)
from faily.modules.edit import ensure_stereo
from faily.modules.piper import generate_character_ref_sample, SAMPLE_TEXT
from faily.core.characters import (
    list_characters, get_character, get_ref_chain, get_ref_path, build_ref_audio, ref_seconds,
)
from faily.core.paths import history_dir
from faily.ui.tabs.speak_palette import build_speak_palette
from faily.ui.components import (
    SPLIT_COLUMNS,
    output_panel, section_label, show_error, model_picker, preview_meter,
    prime_audio, play_url, output_url, ref_mode_toggle, ref_live_only, ref_counts_text,
)

_BTN = "font-mono tracking-widest"
_NO_CHAR = "— select character —"


def _section_row(text: str, tip: str):
    with ui.row().classes("items-center gap-1"):
        section_label(text)
        ui.icon("info_outline", size="13px").classes("text-[#3a3a3a] cursor-help").tooltip(tip)


def _fmt(val: float, step: float) -> str:
    return str(int(val)) if step >= 1 else f"{val:.2f}"


def _all_chars() -> dict[str, str]:
    opts = {_NO_CHAR: _NO_CHAR}
    for c in list_characters():
        label = f"  ↳ {c['name']}" if "parent" in c else c["name"]
        opts[c["name"]] = label
    return opts


def _trained_chars() -> dict[str, str]:
    opts = {_NO_CHAR: _NO_CHAR}
    for c in list_characters():
        if "piper_model" in c or "rvc_model" in c:
            opts[c["name"]] = c["name"]
    return opts


def _build_expression(char_state: list[str], _out: dict, _current_char: list[str]):
    """Left controls for EXPRESSION sub-tab. Returns (refresh, select)."""
    _progress:      list[float] = [0.0]
    _engine:        list[str]   = ["parler"]
    _stage2:        list[str]   = ["freevc"]
    _normalize_db:  list[float] = [-18.0]
    _max_tokens:    list[int]   = [500]
    _ov_tau:        list[float] = [0.3]
    _svc_steps:     list[int]   = [10]
    _svc_cfg:       list[float] = [0.7]
    _candidates:    list[int]   = [1]
    _vc_source:     list[str]   = ["refs"]

    def _ref_source_opts(name: str) -> dict[str, str]:
        chain = get_ref_chain(name, live_only=ref_live_only())
        n = len(chain)
        opts = {"refs": f"Reference clips ({n})" if n else "Reference clips (none)"}
        char = get_character(name)
        if char and char.get("piper_model"):
            opts["piper"] = "Piper (trained voice)"
        return opts

    def _update_info(name: str, keep: bool = False):
        char_state[0] = name
        _current_char[0] = name
        if _out.get("reload_history"): _out["reload_history"]()
        if name == _NO_CHAR:
            char_info.set_text("")
            ref_source_select.set_visibility(False)
            return
        char = get_character(name)
        chain = get_ref_chain(name)
        ancestry = f"↳ {char['parent']}" if char and "parent" in char else "base"
        refs = ref_counts_text(name) if chain else "⚠  no ref audio"
        char_info.set_text(f"{ancestry}  ·  {refs}")

        opts = _ref_source_opts(name)
        default = "piper" if "piper" in opts else "refs"
        if keep and _vc_source[0] in opts:        # only the clip counts changed: keep the person's choice
            default = _vc_source[0]
        _vc_source[0] = default
        ref_source_select.set_options(opts, value=default)
        ref_source_select.set_visibility(True)
        ref_source_caption.set_text(f'"{SAMPLE_TEXT}"' if default == "piper" else "plays the primary reference clip")

    async def _preview_ref_source():
        char = get_character(char_state[0])
        ref_source_preview_btn.set_text("LOADING…")
        ref_source_preview_btn.disable()
        try:
            if _vc_source[0] == "piper" and char and char.get("piper_model"):
                path = await generate_character_ref_sample(Path(char["piper_model"]))
            else:
                path = get_ref_path(char_state[0])
                if path is None:
                    ui.notify("No reference audio for this character", type="warning"); return
            play_url(output_url(path))
        except Exception as exc:
            show_error(exc)
        finally:
            ref_source_preview_btn.set_text("▶  PREVIEW")
            ref_source_preview_btn.enable()

    async def _generate():
        if char_state[0] == _NO_CHAR:
            ui.notify("Select a character first", type="warning"); return
        text = text_input.value.strip()
        if not text:
            ui.notify("Enter a line to speak", type="warning"); return
        if not get_ref_chain(char_state[0], live_only=ref_live_only()):
            ui.notify("This character has no recordings to clone from — switch to “Recordings + inflated”, "
                      "or add recordings" if ref_live_only() else
                      "Character has no reference audio — add clips in CHARACTERS first", type="warning"); return
        gen_btn.disable()
        n = _candidates[0]
        results: list[tuple[Path, str]] = []
        _out["model_loader"].set_visibility(True)
        _poll.active = True
        expression = expr_input.value.strip()
        char = get_character(char_state[0])
        if _vc_source[0] == "piper" and char and char.get("piper_model"):
            try:
                piper_ref = await generate_character_ref_sample(Path(char["piper_model"]))
            except Exception as exc:
                show_error(exc)
                _out["model_loader"].set_visibility(False)
                gen_btn.enable()
                return
            ref_cm = nullcontext((piper_ref, ""))
        else:
            ref_cm = build_ref_audio(char_state[0], live_only=ref_live_only())
        with ref_cm as (ref, _):
            try:
                for i in range(n):
                    _out["status"].set_text(f"generating {i + 1}/{n}…" if n > 1 else "—")
                    _progress[0] = 0.0
                    path = await ni_run.io_bound(
                        tune_generate,
                        text, expression, _engine[0], ref, _progress,
                        char_name=char_state[0] if char_state[0] != _NO_CHAR else None,
                        normalize_db=_normalize_db[0],
                        max_new_tokens=_max_tokens[0],
                        stage2_backend=_stage2[0],
                        ov_tau=_ov_tau[0],
                        svc_steps=_svc_steps[0],
                        svc_cfg=_svc_cfg[0],
                    )
                    results.append((path, text))
                    _out["add_to_history"](path, text)
                _out["status"].set_text(f"✓  {n} candidate{'s' if n != 1 else ''}")
            except Exception as exc:
                show_error(exc)
                _out["status"].set_text("error")
            finally:
                if results:
                    _out["set_candidates"](results)
                _poll.active = False
                _out["model_loader"].set_visibility(False)
                _out["progress_bar"].set_value(1.0)
                _out["progress_bar"].set_visibility(True)
                gen_btn.enable()
                await asyncio.sleep(0.4)      # server-side: a client JS round trip can time out and skip the cleanup
                _out["progress_bar"].set_visibility(False)

    def _now():
        s2 = STAGE2_BACKENDS.get(_stage2[0], {}).get("label", _stage2[0])
        extra = {"openvoice": f"tau {_ov_tau[0]:g}", "seedvc": f"steps {_svc_steps[0]} · cfg {_svc_cfg[0]:g}"}.get(_stage2[0], "")
        return {"tab": "EXPRESSION", "label": f"{_engine[0].title()} → {s2}",
                "sub": " · ".join(x for x in (extra, f"{_max_tokens[0]} tokens", f"{_normalize_db[0]:g} dB") if x),
                "backend": None, "p1": 0.0, "p2": 0.0, "load": None}
    _out.setdefault("now", {})["EXPRESSION"] = _now

    def _on_stage2(key: str):
        _stage2[0] = key
        ov_tau_row.set_visibility(key == "openvoice")
        svc_row.set_visibility(key == "seedvc")

    with ui.column().classes("gap-3 p-5 overflow-y-auto w-full h-full"):
        _section_row("CHARACTER", "The voice to speak in. Characters are created with ADD CHARACTER on the CHARACTERS tab.")
        char_select = (
            ui.select(options=_all_chars(), value=_NO_CHAR, on_change=lambda e: _update_info(e.value))
            .props("outlined dark dense").classes("w-full")
        )
        char_info = ui.label("").classes("text-[#444] font-mono text-[10px] tracking-wide")
        _section_row(
            "CLONE FROM",
            "Which of the character's clips the voice conversion / cloning uses as its reference. "
            "Recordings + inflated is steadier; recordings only is closest to the real voice.",
        )
        ref_mode_toggle(lambda: _update_info(char_state[0]) if char_state[0] != _NO_CHAR else None)

        _section_row(
            "REFERENCE SOURCE",
            "What voice conversion targets. Reference clips = the character's uploaded "
            "audio. Piper (trained voice) = a fresh, clean line synthesized by the "
            "character's trained model — consistent studio audio can give voice "
            "conversion a cleaner target than noisier uploads. Defaults to Piper when "
            "a trained model is available.",
        )
        def _on_ref_source_change(e):
            _vc_source[0] = e.value
            ref_source_caption.set_text(f'"{SAMPLE_TEXT}"' if e.value == "piper" else "plays the primary reference clip")

        ref_source_select = (
            ui.select(options={"refs": "Reference clips"}, value="refs", on_change=_on_ref_source_change)
            .props("outlined dark dense").classes("w-full mb-1")
        )
        ref_source_select.set_visibility(False)
        with ui.row().classes("items-center gap-2 mb-1"):
            ref_source_preview_btn = ui.button("▶  PREVIEW", on_click=_preview_ref_source).props(
                "flat dense color=grey"
            ).classes("font-mono text-[10px] tracking-widest")
            ref_source_caption = ui.label("plays the primary reference clip").classes(
                "text-[#444] font-mono text-[10px] italic"
            )
        prime_audio(ref_source_preview_btn)

        _section_row("VOICE CONVERSION", "Applies the character's voice to the intermediate audio.")
        model_picker(STAGE2_BACKENDS, "freevc", _on_stage2)

        _section_row(
            "STYLE",
            "How the line should be delivered — tone, emotion, pacing. "
            "Examples: 'cold fury, slow and deliberate', 'breathless and panicked'. Leave blank for neutral.",
        )
        expr_input = (
            ui.textarea(placeholder="e.g. cold fury, slow and deliberate…")
            .classes("w-full").props("outlined dark rows=3")
        )

        # ── OpenVoice tau control ─────────────────────────────────────────────
        with ui.column().classes("w-full gap-3") as ov_tau_row:
            _section_row(
                "TAU",
                "OpenVoice voice identity strength. Lower = cleaner speech, more original content. "
                "Higher = stronger voice character but may distort intelligibility. Default 0.10.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                tau_lbl = ui.label("0.30").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_tau(e): _ov_tau[0] = float(e.value); tau_lbl.set_text(f"{e.value:.2f}")
                ui.slider(min=0.01, max=0.9, step=0.01, value=0.3, on_change=_on_tau).classes("flex-grow").props("color=amber")
        ov_tau_row.set_visibility(False)

        # ── Seed-VC controls ──────────────────────────────────────────────────
        with ui.column().classes("w-full gap-3") as svc_row:
            _section_row(
                "DIFFUSION STEPS",
                "Seed-VC denoising steps. More steps = higher quality but slower. "
                "10 is a good balance; raise to 20-30 for final renders.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                svc_steps_lbl = ui.label("10").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_svc_steps(e): _svc_steps[0] = int(e.value); svc_steps_lbl.set_text(str(int(e.value)))
                ui.slider(min=4, max=50, step=1, value=10, on_change=_on_svc_steps).classes("flex-grow").props("color=amber")
            _section_row(
                "CFG RATE",
                "Classifier-free guidance scale for Seed-VC. "
                "Higher values apply the target voice more strongly. 0.7 is a sensible default.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                svc_cfg_lbl = ui.label("0.70").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_svc_cfg(e): _svc_cfg[0] = float(e.value); svc_cfg_lbl.set_text(f"{e.value:.2f}")
                ui.slider(min=0.1, max=1.0, step=0.05, value=0.7, on_change=_on_svc_cfg).classes("flex-grow").props("color=amber")
        svc_row.set_visibility(False)

        _section_row("MAX TOKENS", "Parler generation length. Raise if lines are getting cut off.")
        with ui.row().classes("w-full items-center gap-3"):
            tok_lbl = ui.label("500").classes(
                "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
            )
            def _on_tok(e): _max_tokens[0] = int(e.value); tok_lbl.set_text(str(int(e.value)))
            ui.slider(min=50, max=1200, step=50, value=500, on_change=_on_tok).classes("flex-grow").props("color=amber")

        _section_row("PRE-CONVERT LEVEL", "Normalise stage-1 output before voice conversion. Consistent level reduces distortion.")
        with ui.row().classes("w-full items-center gap-3"):
            norm_lbl = ui.label("-18 dBFS").classes(
                "font-mono text-[10px] text-amber-400 w-16 shrink-0 text-right"
            )
            def _on_norm(e): _normalize_db[0] = float(e.value); norm_lbl.set_text(f"{int(e.value)} dBFS")
            ui.slider(min=-24, max=-3, step=1, value=-18, on_change=_on_norm).classes("flex-grow").props("color=amber")

        _section_row("LINE", "What the character says.")
        text_input = (
            ui.textarea(placeholder="Enter the line…")
            .classes("w-full").props("outlined dark rows=4")
        )

        _section_row("CANDIDATES", "Generate multiple takes in one pass. Each appears as a tile in CURRENT OUTPUT and in HISTORY.")
        with ui.row().classes("w-full items-center gap-3"):
            cand_lbl = ui.label("1").classes(
                "font-mono text-[10px] text-amber-400 w-7 shrink-0 text-right"
            )
            def _on_cand(e): _candidates[0] = int(e.value); cand_lbl.set_text(str(int(e.value)))
            ui.slider(min=1, max=8, step=1, value=1, on_change=_on_cand).classes("flex-grow").props("color=amber")

        ui.space()
        gen_btn = (
            ui.button("GENERATE", on_click=_generate)
            .classes(f"w-full {_BTN}").props("color=amber unelevated")
        )

    def _tick():
        if _progress[0] == 0.0: return
        _out["model_loader"].set_visibility(False)
        _out["progress_bar"].set_visibility(True)
        _out["progress_bar"].set_value(_progress[0])
    _poll = ui.timer(0.15, _tick, active=False)

    def refresh():
        opts = _all_chars()
        val = char_state[0] if char_state[0] in opts else _NO_CHAR
        char_select.set_options(opts, value=val)
        char_state[0] = val

    def select(name: str):
        opts = _all_chars()
        if name in opts:
            char_select.set_options(opts, value=name)
            _update_info(name)

    return refresh, select


def _build_character(char_state: list[str], _out: dict, _current_char: list[str]):
    """Left controls for CHARACTER sub-tab. Returns refresh."""
    _candidates:   list[int]   = [1]
    _length_scale: list[float] = [1.0]
    _noise_scale:  list[float] = [0.667]
    _noise_w:      list[float] = [0.8]
    _sent_silence: list[float] = [0.3]

    def _update_info(name: str):
        char_state[0] = name
        _current_char[0] = name
        if _out.get("reload_history"): _out["reload_history"]()
        if name == _NO_CHAR:
            char_info.set_text("")
            piper_params_row.set_visibility(False)
            return
        char = get_character(name)
        if char and char.get("piper_model"):
            char_info.set_text("piper model ready")
            piper_params_row.set_visibility(True)
        elif char and char.get("rvc_model"):
            char_info.set_text("rvc model (legacy)")
            piper_params_row.set_visibility(False)
        else:
            char_info.set_text("⚠  no model — train from CHARACTERS tab")
            piper_params_row.set_visibility(False)

    async def _generate():
        if char_state[0] == _NO_CHAR:
            ui.notify("Select a character first", type="warning"); return
        text = text_input.value.strip()
        if not text:
            ui.notify("Enter a line to speak", type="warning"); return
        char = get_character(char_state[0])
        if not char or (not char.get("piper_model") and not char.get("rvc_model")):
            ui.notify("No trained model — train one from the CHARACTERS tab", type="warning"); return
        gen_btn.disable()
        n = _candidates[0]
        results: list[tuple[Path, str]] = []
        _out["model_loader"].set_visibility(True)
        out_dir = history_dir(char_state[0])
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            for i in range(n):
                _out["status"].set_text(f"generating {i + 1}/{n}…" if n > 1 else "—")
                if char.get("piper_model"):
                    from faily.modules.piper import infer
                    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())[:28].strip("_") or "line"
                    suffix = f"_{i + 1:02d}" if n > 1 else ""
                    # The model is part of the name: the same line spoken by two models must
                    # not overwrite (or be mistaken for) each other.
                    mp = Path(char["piper_model"])
                    tag = f"_{mp.parent.name}" if mp.parent.parent.name == "models" else ""
                    out_path = out_dir / f"piper_{char_state[0]}{tag}_{slug}{suffix}.wav"
                    path = await ni_run.io_bound(
                        infer, text, Path(char["piper_model"]), out_path,
                        _length_scale[0], _noise_scale[0], _noise_w[0], _sent_silence[0],
                    )
                else:
                    from faily.modules.rvc import speak_generate
                    path = await ni_run.io_bound(
                        speak_generate, text, char["rvc_model"], out_dir,
                        char_name=char_state[0],
                    )
                    if n > 1:
                        new_path = path.with_name(f"{path.stem}_{i + 1:02d}{path.suffix}")
                        path.rename(new_path)
                        path = new_path
                await ni_run.io_bound(ensure_stereo, path)
                results.append((path, text))
                _out["add_to_history"](path, text)
            _out["status"].set_text(f"✓  {n} candidate{'s' if n != 1 else ''}")
        except Exception as exc:
            show_error(exc)
            _out["status"].set_text("error")
        finally:
            if results:
                _out["set_candidates"](results)
            _out["model_loader"].set_visibility(False)
            gen_btn.enable()

    with ui.column().classes("gap-3 p-5 overflow-y-auto w-full h-full"):
        _section_row("CHARACTER", "A character with a trained Piper voice model. Train one from the CHARACTERS tab.")
        char_select = (
            ui.select(options=_trained_chars(), value=_NO_CHAR, on_change=lambda e: _update_info(e.value))
            .props("outlined dark dense").classes("w-full")
        )
        char_info = ui.label("").classes("text-[#444] font-mono text-[10px] tracking-wide")

        with ui.column().classes("w-full gap-3") as piper_params_row:
            _section_row(
                "SPEED",
                "How fast it talks: right = faster, left = slower, 1.00× = the voice's natural pace. "
                "Pitch is unchanged. The effect is a little smaller than the number suggests "
                "(2.0× comes out about 1.5× faster) and pauses between sentences don't speed up — "
                "use SENTENCE PAUSE for those.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                length_lbl = ui.label("1.00×").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                # Piper's knob is phoneme LENGTH (bigger = slower); the slider is speed (bigger = faster).
                def _on_length(e): _length_scale[0] = 1.0 / float(e.value); length_lbl.set_text(f"{e.value:.2f}×")
                ui.slider(min=0.5, max=2.0, step=0.05, value=1.0, on_change=_on_length).classes("flex-grow").props("color=amber")

            _section_row(
                "VARIATION",
                "Randomness in the sound generator (Piper's “noise scale”). At 0 every take is identical; "
                "above 0 each take differs slightly. Measured: from 0.3 to 1.5 it barely changes intonation "
                "or pitch range, so it is not an expressiveness control — it mostly changes small "
                "take-to-take differences. Default 0.667.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                noise_lbl = ui.label("0.67").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_noise(e): _noise_scale[0] = float(e.value); noise_lbl.set_text(f"{e.value:.2f}")
                ui.slider(min=0.0, max=1.5, step=0.01, value=0.667, on_change=_on_noise).classes("flex-grow").props("color=amber")

            _section_row(
                "PACING VARIABILITY",
                "Randomness in how long each sound lasts. 0 = identical timing every take; higher = more "
                "natural, uneven rhythm. Capped at 1.0: at 1.2 and above, about 1 take in 10 ran away — "
                "20 seconds of text came out 2 to 7 minutes long. Default 0.80.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                noise_w_lbl = ui.label("0.80").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_noise_w(e): _noise_w[0] = float(e.value); noise_w_lbl.set_text(f"{e.value:.2f}")
                ui.slider(min=0.0, max=1.0, step=0.01, value=0.8, on_change=_on_noise_w).classes("flex-grow").props("color=amber")

            _section_row(
                "SENTENCE PAUSE",
                "Silence inserted between sentences. Piper synthesizes each sentence "
                "independently — 0 runs them together with no pause and no sentence "
                "structure. Default 0.30s.",
            )
            with ui.row().classes("w-full items-center gap-3"):
                sent_silence_lbl = ui.label("0.30").classes(
                    "font-mono text-[10px] text-amber-400 w-10 shrink-0 text-right"
                )
                def _on_sent_silence(e): _sent_silence[0] = float(e.value); sent_silence_lbl.set_text(f"{e.value:.2f}")
                ui.slider(min=0.0, max=1.0, step=0.05, value=0.3, on_change=_on_sent_silence).classes("flex-grow").props("color=amber")
        piper_params_row.set_visibility(False)

        _section_row("LINE", "What the character says.")
        text_input = (
            ui.textarea(placeholder="Enter the line…")
            .classes("w-full").props("outlined dark rows=5")
        )

        _section_row("CANDIDATES", "Generate multiple takes in one pass. Each appears as a tile in CURRENT OUTPUT and in HISTORY.")
        with ui.row().classes("w-full items-center gap-3"):
            cand_lbl = ui.label("1").classes(
                "font-mono text-[10px] text-amber-400 w-7 shrink-0 text-right"
            )
            def _on_cand(e): _candidates[0] = int(e.value); cand_lbl.set_text(str(int(e.value)))
            ui.slider(min=1, max=8, step=1, value=1, on_change=_on_cand).classes("flex-grow").props("color=amber")

        ui.space()
        gen_btn = (
            ui.button("GENERATE", on_click=_generate)
            .classes(f"w-full {_BTN}").props("color=amber unelevated")
        )

    def _now():
        return {"tab": "CHARACTER", "label": "Piper voice model",
                "sub": f"speed {1 / _length_scale[0]:.2f}× · var {_noise_scale[0]:g}/{_noise_w[0]:g} · pause {_sent_silence[0]:g}s",
                "backend": None, "p1": 0.0, "p2": 0.0, "load": None}
    _out.setdefault("now", {})["CHARACTER"] = _now

    def refresh():
        opts = _trained_chars()
        val = char_state[0] if char_state[0] in opts else _NO_CHAR
        char_select.set_options(opts, value=val)
        char_state[0] = val

    return refresh


def _build_oneshot(char_state: list[str], _out: dict, _current_char: list[str]):
    """Left controls for ZERO SHOT sub-tab. Returns refresh."""
    _progress:   list[float] = [0.0]
    _preview:    dict        = {}
    _backend:    list[str]   = ["xtts_v2"]
    _param1:     list[float] = [BACKENDS["xtts_v2"]["param1"]["default"]]
    _param2:     list[float] = [BACKENDS["xtts_v2"]["param2"]["default"]]
    _candidates: list[int]   = [1]

    def _update_info(name: str):
        char_state[0] = name
        _current_char[0] = name
        if _out.get("reload_history"): _out["reload_history"]()
        if name == _NO_CHAR:
            char_info.set_text(""); return
        chain = get_ref_chain(name)
        char_info.set_text(ref_counts_text(name) if chain else "⚠  no reference audio")

    def _rebuild_params(initial: tuple[float, float] | None = None):
        params_col.clear()
        cfg = BACKENDS[_backend[0]]
        with params_col:
            for i, (p, pval) in enumerate(((cfg["param1"], _param1), (cfg["param2"], _param2))):
                start = initial[i] if initial else p["default"]
                pval[0] = start
                with ui.row().classes("items-center gap-1"):
                    section_label(p["label"])
                    ui.icon("info_outline", size="13px").classes("text-[#3a3a3a] cursor-help").tooltip(p["tooltip"])
                with ui.row().classes("w-full items-center gap-3"):
                    lbl = ui.label(_fmt(start, p["step"])).classes(
                        "font-mono text-[10px] text-amber-400 w-7 shrink-0 text-right"
                    )
                    def _on_slider(e, pv=pval, lb=lbl, st=p["step"]):
                        pv[0] = e.value; lb.set_text(_fmt(e.value, st))
                    ui.slider(
                        min=p["min"], max=p["max"], step=p["step"],
                        value=start, on_change=_on_slider,
                    ).classes("flex-grow").props("color=amber")

    def _on_backend(key: str, initial: tuple[float, float] | None = None):
        _backend[0] = key
        ref_text_row.set_visibility(key == "f5_tts")
        text_hint_label.set_text(BACKENDS[key].get("text_hint", ""))
        _rebuild_params(initial)

    def _load_setup(backend: str, p1: float, p2: float):
        """From the PALETTE: switch backend and set both sliders to a sampled configuration."""
        if backend not in BACKENDS:
            return
        backend_picker.select(backend, notify=False)
        _on_backend(backend, (p1, p2))

    def _now():
        cfg = BACKENDS[_backend[0]]
        def one(p, v):
            return f"{p['label'].lower()[:5]} {int(v) if p['step'] >= 1 else f'{v:g}'}"
        return {"tab": "ZERO SHOT", "label": cfg["label"], "backend": _backend[0],
                "p1": _param1[0], "p2": _param2[0], "load": _load_setup,
                "sub": f"{one(cfg['param1'], _param1[0])} · {one(cfg['param2'], _param2[0])}"}
    _out.setdefault("now", {})["ZERO SHOT"] = _now

    async def _generate():
        if char_state[0] == _NO_CHAR:
            ui.notify("Select a character first", type="warning"); return
        text = text_input.value.strip() or "sample text"
        chain = get_ref_chain(char_state[0], live_only=ref_live_only())
        if not chain:
            ui.notify("This character has no recordings to clone from — switch to “Recordings + inflated”, "
                      "or add recordings" if ref_live_only() else "Character has no reference audio", type="warning"); return
        gen_btn.disable()
        n = _candidates[0]
        results: list[tuple[Path, str]] = []
        _out["model_loader"].set_visibility(True)
        _poll.active = True
        _is_f5 = _backend[0] == "f5_tts"
        with build_ref_audio(char_state[0], require_transcript=_is_f5, max_duration=ref_seconds(_backend[0]),
                             live_only=ref_live_only()) as (ref, chain_transcript):
            try:
                for i in range(n):
                    _out["status"].set_text(f"generating {i + 1}/{n}…" if n > 1 else "—")
                    _progress[0] = 0.0
                    _preview.clear()
                    preview_row.set_visibility(True)
                    path = await ni_run.io_bound(
                        vc_generate,
                        text, ref, _progress, None,
                        _backend[0], _param1[0], _param2[0],
                        ref_text_input.value or chain_transcript,
                        char_name=char_state[0],
                        preview_ref=_preview,
                    )
                    results.append((path, text))
                    _out["add_to_history"](path, text)
                _out["status"].set_text(f"✓  {n} candidate{'s' if n != 1 else ''}")
            except Exception as exc:
                show_error(exc)
                _out["status"].set_text("error")
            finally:
                if results:
                    _out["set_candidates"](results)
                _poll.active = False
                preview_row.set_visibility(False)
                _update_preview(None)
                _out["model_loader"].set_visibility(False)
                _out["progress_bar"].set_value(1.0)
                _out["progress_bar"].set_visibility(True)
                gen_btn.enable()
                await asyncio.sleep(0.4)      # server-side: a client JS round trip can time out and skip the cleanup
                _out["progress_bar"].set_visibility(False)

    with ui.column().classes("gap-3 p-5 overflow-y-auto w-full h-full"):
        _section_row("CHARACTER", "Pick a character — uses their full reference chain for zero-shot cloning.")
        char_select = (
            ui.select(options=_all_chars(), value=_NO_CHAR, on_change=lambda e: _update_info(e.value))
            .props("outlined dark dense").classes("w-full")
        )
        char_info = ui.label("").classes("text-[#444] font-mono text-[10px] tracking-wide")
        _section_row(
            "CLONE FROM",
            "Which of the character's clips are used as the voice to clone. Recordings + inflated "
            "is steadier; recordings only is closest to the real voice.",
        )
        ref_mode_toggle(lambda: _update_info(char_state[0]) if char_state[0] != _NO_CHAR else None)

        _section_row("BACKEND", "Voice cloning engine.")
        backend_picker = model_picker(BACKENDS, "xtts_v2", _on_backend)

        params_col = ui.column().classes("w-full gap-4")

        with ui.column().classes("w-full gap-2") as ref_text_row:
            _section_row(
                "REFERENCE TRANSCRIPT",
                "What the reference says. Leave blank to use stored transcripts from the character.",
            )
            ref_text_input = (
                ui.input(placeholder="leave blank to use stored transcripts…")
                .classes("w-full").props("outlined dark")
            )
            ui.label(
                "⚠  F5-TTS works best with 5–11 s of reference audio — the character's "
                "ref chain is automatically capped to this."
            ).classes("text-[#444] font-mono text-[10px] leading-snug")
        ref_text_row.set_visibility(False)

        _section_row("TEXT", "What the character says.")
        text_hint_label = ui.label(BACKENDS["xtts_v2"].get("text_hint", "")).classes(
            "text-[#444] font-mono text-[10px] leading-snug"
        )
        text_input = (
            ui.textarea(placeholder="Enter the line…")
            .classes("w-full").props("outlined dark rows=5")
        )

        preview_row = ui.column().classes("w-full gap-0")
        with preview_row:
            _section_row(
                "LIVE PREVIEW",
                "While a long line is being generated in batches, listen to what's "
                "done so far without waiting for the rest.",
            )
            preview_player = ui.audio("").classes("w-full rounded")
            _update_preview = preview_meter(preview_player)
        preview_row.set_visibility(False)

        _section_row("CANDIDATES", "Generate multiple takes in one pass. Each appears as a tile in CURRENT OUTPUT and in HISTORY.")
        with ui.row().classes("w-full items-center gap-3"):
            cand_lbl = ui.label("1").classes(
                "font-mono text-[10px] text-amber-400 w-7 shrink-0 text-right"
            )
            def _on_cand(e): _candidates[0] = int(e.value); cand_lbl.set_text(str(int(e.value)))
            ui.slider(min=1, max=8, step=1, value=1, on_change=_on_cand).classes("flex-grow").props("color=amber")

        ui.space()
        gen_btn = (
            ui.button("GENERATE", on_click=_generate)
            .classes(f"w-full {_BTN}").props("color=amber unelevated")
        )

    def _tick():
        _update_preview(_preview)
        if _progress[0] == 0.0: return
        _out["model_loader"].set_visibility(False)
        _out["progress_bar"].set_visibility(True)
        _out["progress_bar"].set_value(_progress[0])
    _poll = ui.timer(0.15, _tick, active=False)

    _rebuild_params()

    def refresh():
        opts = _all_chars()
        val = char_state[0] if char_state[0] in opts else _NO_CHAR
        char_select.set_options(opts, value=val)
        char_state[0] = val

    return refresh


def _active_tab_label(tabs) -> str:
    v = tabs.value
    return v if isinstance(v, str) else getattr(v, "_props", {}).get("name", "")


def build_speak_tab():
    """Returns (refresh_all, select_character)."""
    _exp_state:  list[str] = [_NO_CHAR]
    _char_state: list[str] = [_NO_CHAR]
    _shot_state: list[str] = [_NO_CHAR]
    _current_char: list[str] = [_NO_CHAR]

    _out: dict = {}

    with ui.grid(columns=SPLIT_COLUMNS).classes("w-full h-full gap-0"):

        # ── LEFT: sub-tabs + swappable controls ──────────────────────────────
        with ui.column().classes("w-full h-full gap-0 border-r border-[#252525]"):
            with ui.tabs().classes("w-full").props("dense").style(
                "background:#0a0a0a; border-bottom:1px solid #1a1a1a; min-height:36px;"
            ) as inner_tabs:
                exp_tab  = ui.tab("EXPRESSION",  icon="psychology")
                char_tab = ui.tab("CHARACTER",   icon="model_training")
                shot_tab = ui.tab("ZERO SHOT",   icon="flash_on")

            with ui.tab_panels(inner_tabs, value=exp_tab).classes("w-full flex-grow"):
                with ui.tab_panel(exp_tab):
                    r_exp, s_exp = _build_expression(_exp_state, _out, _current_char)
                with ui.tab_panel(char_tab):
                    r_char = _build_character(_char_state, _out, _current_char)
                with ui.tab_panel(shot_tab):
                    r_shot = _build_oneshot(_shot_state, _out, _current_char)

        # ── RIGHT: palette (what's in use) above the shared output panel ──────
        with ui.column().classes("w-full h-full min-w-0 gap-0 overflow-y-auto"):
            with ui.column().classes("w-full px-8 pt-6 gap-0"):
                build_speak_palette(
                    lambda: _current_char[0] if _current_char[0] != _NO_CHAR else None,
                    lambda: _out.get("now", {}).get(_active_tab_label(inner_tabs))
                    and _out["now"][_active_tab_label(inner_tabs)](),
                )
            pb, ml, mp, st, _, _, ath, sc, rh = output_panel(
                lambda: history_dir(_current_char[0] if _current_char[0] != _NO_CHAR else None),
                get_char_name=lambda: _current_char[0] if _current_char[0] != _NO_CHAR else None,
                tile_output=True,
            )
        _out.update(
            progress_bar=pb, model_loader=ml, main_player=mp, status=st,
            add_to_history=ath, set_candidates=sc, reload_history=rh,
        )

    def refresh_all():
        r_exp()
        r_char()
        r_shot()

    def select_character(name: str):
        s_exp(name)
        inner_tabs.set_value("EXPRESSION")

    return refresh_all, select_character
