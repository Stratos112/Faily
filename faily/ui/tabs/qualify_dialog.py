"""Qualify wizard for reference clips — a one-clip-per-screen review.

QUALIFY EVERYTHING analyzes the clips (volume/clipping, leading/trailing silence and
noise, transcripts that disagree with what Whisper hears), then shows each clip that
needs attention on ONE screen: a headline of everything wrong with it ("6.6 dB too
loud · 1.4 s of silence at the end · 2 transcript differences") and a control for each
fix. ACCEPT applies the fixes that are ticked, IGNORE leaves the clip alone (it is still added), DELETE
removes it. Nothing is applied without you looking at it. Logic lives in
faily/modules/qualify.py.
"""
import shutil
import time
from pathlib import Path
from urllib.parse import quote
from faily.core.paths import TMP_DIR

from nicegui import run as ni_run, ui

from faily.modules import qualify as K
from faily.modules import inflation_audit as PA
from faily.modules import autoqualify as AQ
from faily.modules import sample_platter as SP
from faily.modules import qualify_cache as QC
from faily.modules.importer import commit_stage, discard_stage
from faily.ui.components import bind_play, play_url, show_error
from faily.ui.tabs.qualify_sections import ClipEditor

_PASSES = ("volume", "trim", "transcript")
_TITLES = {"volume": "VOLUME", "trim": "TRIM", "transcript": "TRANSCRIPT", "artifacts": "NOISES", "scores": "SCORES"}
_PREVIEW_DIR = TMP_DIR / "qualify_preview"
_LBL = "text-[#444] font-mono text-[10px] tracking-widest"


def _url(path: Path) -> str:
    return "/outputs/" + quote(path.relative_to(Path("outputs")).as_posix())


def _headline(suggestions: dict[str, dict], clip: K.Clip, staging: bool) -> str:
    """'6.6 dB too loud · 1.4 s of silence at the end · 2 transcript differences' — only the
    characteristics that have a problem; 'no issues found' if none do."""
    parts = []
    v = suggestions.get("volume")
    if v and v["issues"]:
        if any(i.startswith("clipping") for i in v["issues"]):
            parts.append(f"clipping ({abs(v['gain_db']):.1f} dB of gain reduction suggested)")
        else:
            off = v.get("off_db", -v["gain_db"])
            parts.append(f"{abs(off):.1f} dB too {'loud' if off > 0 else 'quiet'}")
    t = suggestions.get("trim")
    if t and t["issues"]:
        lead, tail = t["speech_start"], t["duration"] - t["speech_end"]
        bits = []
        if t["trim_start"] > 0:
            bits.append(f"{lead:.1f} s of space at the start")
        if t["trim_end"] < t["duration"]:
            bits.append(f"{tail:.1f} s at the end" if bits else f"{tail:.1f} s of space at the end")
        if any("noise" in i for i in t["issues"]):
            bits.append("stray noise at the edge")
        bits.extend(i for i in t["issues"] if "extra word" in i)
        parts.append(" and ".join(bits))
    pa = suggestions.get("artifacts")
    if pa:
        parts.extend(pa["issues"])
    sc = suggestions.get("scores") or {}
    if sc.get("inflated") and not sc.get("skipped"):
        flags = (sc.get("accent") or {}).get("flags") or []
        overall = (sc.get("fit") or {}).get("overall")
        if overall is not None and overall < SP.CLIP_ATTENTION:
            parts.append(f"low fit ({overall:.0f})")
        if SP.accent_delete(sc) is not None:
            parts.append(f"accent drift ({SP.accent_delete(sc):.0f}/100) — delete?")
        if flags:
            parts.append(f"accent: {len(flags)} marker{'s' if len(flags) != 1 else ''} flagged")
    tr = suggestions.get("transcript")
    if tr and tr["issues"]:
        if staging or not clip.transcript.strip():
            parts.append("transcript to confirm")
        else:
            n = K.count_differences(clip.transcript, tr.get("suggested", ""))
            parts.append(f"{n} transcript difference{'s' if n != 1 else ''}")
    return "  ·  ".join(p for p in parts if p) or "no issues found"


def _needs_attention(sug: dict[str, dict]) -> bool:
    for p, r in sug.items():
        if p == "scores":
            # recordings are scored for information only — they ARE the yardstick (and score low on clarity)
            if r.get("inflated") and not r.get("skipped") and (
                    (r.get("accent") or {}).get("flags") or SP.accent_delete(r) is not None
                    or ((r.get("fit") or {}).get("overall") is not None and r["fit"]["overall"] < SP.CLIP_ATTENTION)):
                return True
            continue
        if p == "artifacts":
            if (r.get("issues") or r.get("mute") or r.get("recommend_delete")
                    or (r.get("words") and r["words"]["kind"] == "mismatch")):
                return True
        elif r.get("issues"):
            return True
    return False


def _fold_audit_into_trim(sug: dict[str, dict]) -> None:
    """A generated clip is checked twice for things at its edges (the normal trim check
    and the audit's noise/extra-word check). Show one TRIM section: the tighter of the
    two cut windows, with both findings. What's left of the audit (noises between words,
    wrong words, duplicate, background) stays under "artifacts"."""
    audit = sug.get("artifacts")
    if not audit:
        return
    at, gt = audit.get("trim"), sug.get("trim")
    edge = list(audit.get("edge_issues", []))
    if audit.get("aligned"):
        # The script was aligned to the audio (the same analysis AUTO-QUALIFY uses), so its cut
        # points replace the loudness-based ones — the two screens can't disagree.
        sug.pop("trim", None)
        if at:
            sug["trim"] = {
                **at, "issues": edge, "ok": not edge, "fade": at.get("fade"),
                "note": "Cut to the words, found by aligning the script to the audio — "
                        "the same cut AUTO-QUALIFY makes.",
            }
        audit["trim"] = None
        return
    if at:
        base = gt or {"issues": [], "duration": at["duration"], "speech_start": at["speech_start"],
                      "speech_end": at["speech_end"], "trim_start": 0.0, "trim_end": at["duration"]}
        merged = dict(base)
        merged["trim_start"] = max(base["trim_start"], at["trim_start"])
        merged["trim_end"] = min(base["trim_end"], at["trim_end"])
        merged["issues"] = list(dict.fromkeys(base["issues"] + edge))
        if audit.get("words") and audit["words"].get("verified"):
            merged["note"] = "Checked by re-transcribing the trimmed audio: it now says exactly its script."
        merged["ok"] = False
        sug["trim"] = merged
        audit["trim"] = None
    elif gt and edge:
        gt["issues"] = list(dict.fromkeys(gt["issues"] + edge))
        gt["ok"] = False


def open_qualify_dialog(char_name: str, on_done=lambda: None, staging: dict | None = None) -> None:
    """Qualify review of a character's own reference clips.

    staging: set when reviewing freshly imported slices held in a hidden staging
    character (modules/importer.py) — {"target": character they will join,
    "is_new": bool, "on_commit": fn(result), optional "noun": "slices"/"clips"}. The checks
    (all of them, noises included) start immediately, the
    transcript is pre-filled from Whisper, and the end of the review offers ADD /
    DISCARD instead of just closing.

    Every clip is also checked for noises and breaths (modules/inflation_audit.py), each fix
    verified not to change the words. Inflated clips (source "inflated") get
    more on the same screen — words that aren't in their script, duplicates, background
    noise — and are checked against their script instead of having it "corrected" by
    Whisper."""
    clips: dict[str, K.Clip] = {c.key: c for c in K.own_clips(char_name)}    # key -> current Clip
    if not clips:
        ui.notify("No reference clips of its own to qualify", type="warning")
        return
    has_inflated = any(c.source == "inflated" for c in clips.values())
    noun = (staging or {}).get("noun", "slices")
    all_checks = _PASSES + ("artifacts", "scores")
    by_clip: dict[str, dict[str, dict]] = {}       # clip key -> {pass: suggestion}
    queue: list[str] = []                          # clip keys in review order
    pos = [0]
    stats = {"accepted": 0, "ignored": 0, "deleted": 0}
    # staged clips: what the review decided per clip ("accepted" / "kept"), saved in the stage so a resumed
    # review skips them and the end can add just the reviewed ones
    from faily.modules import importer as IM
    decided: dict = IM.review_decisions(char_name) if staging else {}
    # a batch sent to review BY HAND shows every clip (not only flagged ones) — before, unflagged clips were
    # added at the end without ever being shown (~25 of a 107-clip batch on eg2)
    show_all = bool(staging) and (bool(staging.get("show_all")) or IM.review_all(char_name))
    state = {"analyzing": False}
    prog = {"text": "", "frac": 0.0}
    cancel = [False]
    _PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    include_clean = None
    recheck = None
    scope = None

    # ── layout ───────────────────────────────────────────────────────────
    with ui.dialog().props("persistent").classes("w-full") as dlg, ui.card().classes(
        "bg-[#0d0d0d] border border-[#252525] w-full max-w-3xl gap-3 p-5"
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(
                f"{'NEW INFLATED DATA' if noun == 'clips' else 'IMPORT'}  ·  {len(clips)} {noun} for {staging['target']}"
                if staging else f"QUALIFY DATA  ·  {char_name}"
            ).classes("text-white font-mono text-xs tracking-widest")
            ui.label(f"{len(clips)} clips").classes("text-[#555] font-mono text-[10px]")

        with ui.column().classes("w-full gap-2") as intro_box:
            ui.label(
                "Checks your reference clips and shows each one that needs attention on a single "
                "screen: everything wrong with it, and a control for each fix. Accept the fixes you "
                "want (adjust them first if you like), ignore the clip, or delete it. Nothing changes "
                "until you accept. Original audio is kept in refs_original/ and deleted clips in "
                "refs_trash/."
            ).classes("text-[#888] font-mono text-[11px] leading-snug")
            for t, d in (
                ("VOLUME", "Clipping, too quiet, or far louder/quieter than the rest → suggested gain."),
                ("TRIM", "Silence at the start/end and stray noise (breaths, clicks) → suggested cut points. "
                         "Whisper double-checks what's in each cut."),
                ("TRANSCRIPT", "Clips whose text disagrees with what Whisper hears → suggested correction. "
                               "Whisper leaves out “um”/“uh”, so those aren't counted as errors."),
            ) + ((
                ("NOISES", "Breaths, hiss and stray noises (found from the signal, then confirmed by Whisper "
                           "hearing no words in them). At the edges → trimmed off; between words → muted, so the "
                           "timing doesn't change. Every fix is re-checked: it's dropped if the clip wouldn't say "
                           "exactly the same thing afterwards. Natural breaths in your own recordings start "
                           "unticked."),
            ) + ((
                ("INFLATED", "Inflated clips are also checked against their script: extra or wrong "
                            "words, duplicates, and background noise that's too high."),
            ) if has_inflated else ())):
                with ui.row().classes("gap-2 items-baseline flex-nowrap"):
                    ui.label(t).classes("text-amber-500 font-mono text-[10px] tracking-widest w-24 shrink-0")
                    ui.label(d).classes("text-[#666] font-mono text-[10px] leading-snug")
            n_inflated = sum(1 for c in clips.values() if c.source == "inflated")
            if has_inflated and n_inflated < len(clips) and not staging:
                ui.label("CHECK").classes("text-[#444] font-mono text-[10px] tracking-widest mt-2")
                scope = ui.toggle(
                    {"both": f"Both  ({len(clips)})",
                     "original": f"Original clips  ({len(clips) - n_inflated})",
                     "inflated": f"Inflated clips  ({n_inflated})"},
                    value="both",
                ).props("dense no-caps unelevated toggle-color=amber text-color=grey-6")
                ui.label("Original = your recordings, imports and the primary reference. Inflated = the "
                         "generated clips.").classes("text-[#555] font-mono text-[10px]")
            else:
                scope = None
            recheck = ui.checkbox("Check every clip again (ignore remembered results)", value=False).props(
                "dense color=amber").classes("font-mono text-[11px] text-[#888]").tooltip(
                "Transcripts, noises and scores are remembered per clip, so a second run only checks new or changed "
                "clips. Tick this to check them all from scratch.")
            include_clean = None if staging else ui.checkbox(
                "Also step through clips with no issues", value=False,
            ).props("dense color=amber").classes("font-mono text-[11px] text-[#888] mt-1").tooltip(
                "Normally only clips with a problem come up. Tick this to see every checked clip — "
                "sections with nothing wrong are collapsed in green (open any of them to edit anyway)."
            )
            with ui.row().classes("gap-2 mt-2 items-center"):
                ui.button(
                    "QUALIFY EVERYTHING", icon="spellcheck", on_click=lambda: _start(all_checks),
                ).props("color=amber unelevated").classes("font-mono tracking-widest").tooltip(
                    "Run every check, then review each clip that needs attention"
                )
                for p in all_checks:
                    ui.button(f"{_TITLES[p]} ONLY", on_click=lambda p=p: _start((p,))).props(
                        "flat dense color=grey"
                    ).classes("font-mono text-[10px]")

        with ui.column().classes("w-full gap-1") as progress_box:
            progress_lbl = ui.label("").classes("text-[#888] font-mono text-[11px]")
            progress_bar = ui.linear_progress(value=0, show_value=False).props("color=amber track-color=grey-10")
            ui.button("CANCEL", on_click=lambda: cancel.__setitem__(0, True)).props("flat dense color=negative")
        progress_box.set_visibility(False)

        with ui.column().classes("w-full gap-2") as review_box:
            with ui.row().classes("w-full items-center gap-2"):
                step_lbl = ui.label("").classes("text-amber-500 font-mono text-[10px] tracking-widest flex-grow")
                tally_lbl = ui.label("").classes("text-[#555] font-mono text-[10px]")
            review_bar = ui.linear_progress(value=0, show_value=False, size="3px").props(
                "color=amber track-color=grey-10"
            )
            item_box = ui.column().classes("w-full gap-2 min-h-[220px] relative")
        review_box.set_visibility(False)

        with ui.row().classes("w-full justify-end"):
            finish_btn = ui.button(
                "FINISH", icon="check", on_click=lambda: _finish_staging() if staging else _close()
            ).props("flat dense color=amber").classes("font-mono tracking-widest")

    # ── bookkeeping ──────────────────────────────────────────────────────
    def _release():
        cancel[0] = True
        shutil.rmtree(_PREVIEW_DIR, ignore_errors=True)
        try:
            from faily.modules.asr import unload
            unload()
        except Exception:
            pass

    def _close():
        _release()
        dlg.close()
        if any(stats.values()):
            on_done()

    def _breakdown() -> tuple[set, int, int, int]:
        """(reviewed keys, accepted, kept as is, never shown) over the clips still staged."""
        reviewed = {k for k in clips if k in decided}
        acc = sum(1 for k in reviewed if decided[k] == "accepted")
        return reviewed, acc, len(reviewed) - acc, len(clips) - len(reviewed)

    def _add_choices(self_center: bool = False, after=None):
        """What's in the stage and the two ways to add it — everything left, or only what was reviewed."""
        reviewed, acc, kept, unseen = _breakdown()
        missing = sum(1 for c in clips.values() if not c.transcript.strip())
        align = " self-center" if self_center else ""
        ui.label(f"{len(clips)} clip{'s' if len(clips) != 1 else ''} in this batch: {acc} accepted · {kept} ignored · "
                 f"{unseen} never shown (nothing was flagged on them) · {stats['deleted']} deleted this session"
                 + (f" — {missing} without a transcript" if missing else "")).classes(
            "text-[#999] font-mono text-[11px] max-w-xl" + align)
        target = staging["target"].upper()
        with ui.row().classes("gap-2 mt-2" + align):
            ui.button(f"ADD ALL {len(clips)} TO {target}", icon="playlist_add",
                      on_click=lambda: ((after() if after else None), _commit())).props(
                "color=amber unelevated").classes("font-mono tracking-widest").tooltip(
                "Everything still in the batch: accepted, ignored, and the ones never shown")
            if reviewed and unseen:
                ui.button(f"ADD ONLY THE {len(reviewed)} I REVIEWED", icon="playlist_add_check",
                          on_click=lambda: ((after() if after else None), _commit(reviewed))).props(
                    "outline color=amber").classes("font-mono tracking-widest").tooltip(
                    "Accepted + ignored; the never-shown ones are dropped with the batch")
            ui.button("DISCARD ALL", icon="delete_outline", on_click=lambda: ((after() if after else None), _discard())).props(
                "flat color=negative").classes("font-mono tracking-widest")

    def _commit(keys: set | None = None):
        try:
            result = commit_stage(char_name, staging["target"], staging["is_new"], keys=keys)
        except Exception as exc:
            show_error(exc)
            return
        _release()
        dlg.close()
        staging["on_commit"](result)

    def _discard():
        discard_stage(char_name)
        _release()
        dlg.close()
        if staging and staging.get("on_discard"):
            staging["on_discard"]()

    def _finish_staging():
        """FINISH during an import: ask what to do with the slices."""
        missing = sum(1 for c in clips.values() if not c.transcript.strip())
        with ui.dialog() as d, ui.card().classes("bg-[#1a1a1a] border border-[#333] gap-3"):
            ui.label("LEAVE THE IMPORT?").classes("text-white font-mono text-xs tracking-widest")
            if missing:
                ui.label(f"{missing} {noun} have no transcript — they can't be used for training until given one.").classes(
                    "text-[#888] font-mono text-[11px] max-w-md")
            _add_choices(after=d.close)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("KEEP REVIEWING", on_click=d.close).props("flat dense color=grey")
        d.open()

    def _advance(kind: str, key: str | None = None):
        if staging and key and kind in ("accepted", "ignored"):
            decided[key] = "accepted" if kind == "accepted" else "kept"
            IM.record_review(char_name, key, decided[key])
        stats[kind] += 1
        pos[0] += 1
        _show()

    # ── actions on the current clip ──────────────────────────────────────
    def _delete(key: str):
        clip = clips[key]
        if not K.delete_clip(char_name, clip):
            return
        if staging:
            decided.pop(key, None)
            IM.record_review(char_name, key, None)
        clips.pop(key, None)
        ui.notify(f"Deleted {clip.audio.stem} (kept in refs_trash/)", timeout=2500)
        _advance("deleted")

    def _preview(key: str, gain: float, t0: float, t1: float | None, mute: tuple = (), fade=None):
        out = _PREVIEW_DIR / f"p_{int(time.time() * 1000) % 10**9}.wav"
        try:
            K.render_preview(clips[key].audio, out, gain, t0, t1, mute, fade)
        except Exception as exc:
            show_error(exc)
            return
        play_url(_url(out))

    # ── one clip, every characteristic ───────────────────────────────────
    def _show_clip(key: str):
        sug = by_clip[key]
        clip = clips[key]
        audit = sug.get("artifacts")
        generated = clip.source == "inflated"

        sc = sug.get("scores") or {}
        if sc.get("fit") and not sc.get("skipped"):
            from faily.ui import platter_palette as PP
            # its own rose: every score an equal slice (the platter's rose sizes slices by the lights)
            ui.html(PP.rose_svg(sc["fit"], 92, weights=PP.EQUAL_WEIGHTS), sanitize=False).style(
                "position:absolute;top:-16px;right:-16px;z-index:5;line-height:0;"
                "filter:drop-shadow(0 0 10px rgba(0,0,0,0.8));").classes("rounded-full").tooltip(
                f"Every score as an equal slice. Middle: the overall fit {sc['fit'].get('overall', 0):.0f}, weighted by "
                "your score lights. The SCORES section below has the details.")
        with ui.row().classes("w-full items-center gap-2 flex-nowrap" + (" pr-24" if sc.get("fit") else "")):
            btn = ui.button(icon="play_arrow").props("round flat color=amber")
            bind_play(btn, url=_url(clip.audio))
            with ui.column().classes("gap-0 min-w-0 flex-grow"):
                ui.label(clip.audio.stem + ("   · inflated clip" if generated else "")).classes(
                    "text-white font-mono text-sm [overflow-wrap:anywhere]"
                )
                head_text = _headline(sug, clip, bool(staging))
                ui.label(head_text).classes(
                    ("text-[#6fbf8b]" if head_text == "no issues found" else "text-[#e0b13a]") + " font-mono text-[12px]"
                )
        if audit and audit["recommend_delete"]:
            ui.label(f"Recommended: delete this clip — {audit['reason']}.").classes("text-red-400 font-mono text-[11px]")
        drift = SP.accent_delete(sc)
        if drift is not None:
            ui.label(f"Recommended: delete this clip — its accent is {100 - drift:.0f}% off the reference "
                     f"(accent score {drift:.0f}; under {SP.ACCENT_DELETE:.0f} is flagged). See SCORES below.").classes(
                "text-red-400 font-mono text-[11px]")

        # every editable characteristic, as a section: open + ticked if there's a suggested change,
        # collapsed (but editable) if not
        ed = ClipEditor(clip, sug, staging=bool(staging))

        def accept():
            gain, t0, t1, mute = ed.audio_args()
            text = ed.transcript()
            if text == "":
                ui.notify("The transcript is empty — type one, or untick it", type="warning")
                return
            did = False
            cur = clips[key]
            try:
                if gain or t0 > 0 or t1 is not None or mute:
                    new = K.apply_audio_fix(char_name, cur, gain_db=gain, trim_start=t0, trim_end=t1, mute=mute,
                                            fade=ed.fade_for(t1) if (t0 > 0 or t1 is not None) else None)
                    if new.key != key:                       # mp3 -> wav changes the key
                        clips[new.key] = clips.pop(key)
                    clips[new.key] = cur = new
                    did = True
                if text is not None and text != cur.transcript:
                    K.set_transcript(char_name, cur, text)
                    clips[cur.key] = K.Clip(cur.key, cur.audio, text, cur.source)
                    did = True
            except Exception as exc:
                show_error(exc)
                return
            _advance("accepted" if did else "ignored", cur.key)

        def preview():
            gain, t0, t1, mute = ed.audio_args()
            _preview(key, gain, t0, t1, mute, fade=ed.fade_for(t1) if (t1 is not None or t0 > 0) else None)

        with ui.row().classes("w-full items-center gap-2 mt-2"):
            ui.button("ACCEPT", icon="check", on_click=accept).props("color=amber unelevated").classes(
                "font-mono tracking-widest"
            ).tooltip("Apply the ticked sections to this clip")
            ui.button("IGNORE", icon="skip_next", on_click=lambda: _advance("ignored", key)).props(
                "outline color=grey"
            ).classes("font-mono tracking-widest")
            ui.button("PREVIEW", icon="volume_up", on_click=preview).props("flat dense color=grey").classes(
                "font-mono text-[10px]").tooltip("Hear the clip with the ticked volume, trim and slice changes applied")
            ui.space()
            if key != K.PRIMARY:
                ui.button("DELETE CLIP", icon="delete_outline", on_click=lambda: _delete(key)).props(
                    "color=negative unelevated" if (audit and audit["recommend_delete"]) or drift is not None
                    else "flat color=negative"
                ).classes("font-mono tracking-widest").tooltip(
                    "Remove this clip from the character (kept in refs_trash/)"
                )

    def _show():
        item_box.clear()
        tally_lbl.set_text(f"{stats['accepted']} accepted · {stats['ignored']} ignored · {stats['deleted']} deleted")
        if pos[0] >= len(queue):
            step_lbl.set_text("ALL DONE")
            review_bar.set_value(1.0)
            with item_box:
                ui.icon("check_circle", size="40px").classes("text-green-400 self-center mt-6")
                ui.label(
                    "That's everything." if any(stats.values()) else "Nothing needed changing."
                ).classes("text-white font-mono text-sm self-center")
                if staging:
                    _add_choices(self_center=True)
                else:
                    ui.button("DONE", icon="check", on_click=_close).props("color=amber unelevated").classes(
                        "font-mono tracking-widest self-center mt-2"
                    )
            finish_btn.set_visibility(False)
            return
        step_lbl.set_text(f"CLIP {pos[0] + 1} OF {len(queue)}")
        review_bar.set_value(pos[0] / max(len(queue), 1))
        with item_box:
            _show_clip(queue[pos[0]])

    # ── analysis ─────────────────────────────────────────────────────────
    async def _start(passes: tuple[str, ...]):
        if state["analyzing"]:
            return
        state["analyzing"], cancel[0] = True, False
        intro_box.set_visibility(False)
        progress_box.set_visibility(True)
        prog.update(text="Starting…", frac=0.0)

        def on_progress(p, i, n, name):
            idx = generic.index(p)
            prog["frac"] = share * (idx + i / max(n, 1)) / len(generic)
            prog["text"] = f"{_TITLES[p].lower()} check · {i + 1}/{n} · {name}" + (
                "  (first transcript check loads Whisper — can take ~30 s)" if p == "transcript" and i == 0 else ""
            )

        timer = ui.timer(0.3, lambda: (progress_lbl.set_text(prog["text"]), progress_bar.set_value(prog["frac"])))
        want = scope.value if scope is not None else "both"
        keys = {k for k, c in clips.items()
                if want == "both" or (c.source == "inflated") == (want == "inflated")}
        generic = tuple(p for p in passes if p not in ("artifacts", "scores"))
        do_audit = "artifacts" in passes
        do_scores = "scores" in passes
        share = 0.5 if (generic and do_audit) else 1.0           # progress share of the generic checks

        def on_audit(i, n, name):
            prog["frac"] = (1 - share) + share * i / max(n, 1) if generic else i / max(n, 1)
            prog["text"] = f"inflated clips: noises and script · {i + 1}/{n} · {name}" + (
                "  (loads Whisper — can take ~30 s)" if i == 0 and "transcript" not in generic else "")

        def on_refine(i, n, name):
            prog["frac"] = i / max(n, 1)
            prog["text"] = f"aligning scripts to audio · {i + 1}/{n} · {name}" + (
                "  (loads the aligner — can take ~30 s)" if i == 0 else "")

        def run_checks():
            # The expensive checks are remembered per clip (modules/qualify_cache.py): only new or changed clips
            # are checked again, unless "check every clip again" is ticked.
            fresh = bool(recheck is not None and recheck.value)
            cache = QC.load(char_name) if not fresh else {"version": QC.VERSION, "passes": {}}
            mine = {k: c for k, c in clips.items() if k in keys}
            remembered = {}

            def cached(pass_name: str, compute) -> dict:
                have, todo = QC.split(cache, pass_name, mine)
                remembered[pass_name] = len(mine) - len(todo)
                new = compute(todo) if todo else {}
                if not cancel[0]:                      # a stopped run can't tell "fine" from "never reached"
                    QC.store(cache, pass_name, mine, todo, new)
                    QC.save(char_name, cache)
                return {**have, **new}

            quick = tuple(p for p in generic if p not in QC.CACHED)
            out = K.analyze_all(char_name, quick, None, on_progress, cancel, keys=keys) if quick else {}
            if "transcript" in generic and not cancel[0]:
                out["transcript"] = cached("transcript", lambda todo: K.analyze_all(
                    char_name, ("transcript",), None, on_progress, cancel, keys=todo).get("transcript", {}))
            if do_audit and not cancel[0]:
                def audit(todo):
                    found = PA.audit_character(char_name, on_audit, cancel, keys=todo)
                    # Inflated clips: cut points and stray sounds come from aligning the script to
                    # the audio, exactly as AUTO-QUALIFY does, so this screen agrees with it.
                    inflated = [(k, c.audio, c.transcript) for k, c in clips.items()
                                if k in todo and c.source == "inflated" and c.transcript.strip()]
                    if inflated and not cancel[0]:
                        AQ.refine_audits(found, inflated, on_refine, cancel)
                    return found
                out["artifacts"] = cached("artifacts", audit)
            if do_scores and not cancel[0]:
                # the sample platter's scores, per clip, against the recordings (accent: inflated clips only);
                # staged clips (fresh imports / generated clips) are scored against the character they're joining
                target_char = (staging or {}).get("target") or char_name

                def on_scores(i, n, name):
                    prog["frac"] = i / max(n, 1)
                    prog["text"] = (f"scores (clarity, voice, melody, accent…) · {i + 1}/{n} new · {name}"
                                    + (f"  ({remembered.get('scores', 0)} remembered)" if remembered.get("scores") else ""))

                def score(todo):
                    work = [(k, c.audio, c.transcript, c.source == "inflated") for k, c in clips.items()
                            if k in todo and c.transcript.strip()]
                    return SP.score_clips(target_char, work, on_scores, cancel)
                scores = cached("scores", score)
                target, W = SP.target_metrics(target_char), SP.current_weights()
                out["scores"] = {k: SP.refit_clip_score(v, target, W) for k, v in scores.items()}
            out["_remembered"] = remembered
            return out


        try:
            found = await ni_run.io_bound(run_checks)
        except Exception as exc:
            show_error(exc)
            found = None
        finally:
            timer.cancel()
            state["analyzing"] = False
            try:
                from faily.modules.asr import unload
                unload()
            except Exception:
                pass
        if found is None or cancel[0]:             # failed, cancelled, or app shutting down
            if staging:
                _discard()
                return
            progress_box.set_visibility(False)
            intro_box.set_visibility(True)
            return
        rem = found.pop("_remembered", {}) if isinstance(found, dict) else {}
        if any(rem.values()):
            ui.notify("Remembered from earlier runs (only new or changed clips were checked): " + ", ".join(
                f"{_TITLES[p].lower()} {n}" for p, n in rem.items() if n), timeout=5000)
        by_clip.clear()
        for p in passes:
            for k, sug in found.get(p, {}).items():
                if k in clips:
                    by_clip.setdefault(k, {})[p] = sug
        for sug in by_clip.values():
            _fold_audit_into_trim(sug)
        if show_all:
            for k in clips:
                by_clip.setdefault(k, {})
        queue[:] = [k for k in clips if k in by_clip and k not in decided
                    and (show_all or include_clean is not None and include_clean.value
                         or _needs_attention(by_clip[k]))]   # file order
        pos[0] = 0
        progress_box.set_visibility(False)
        review_box.set_visibility(True)
        _show()

    dlg.open()
    if staging:
        intro_box.set_visibility(False)
        ui.timer(0.2, lambda: _start(all_checks), once=True)
