"""Remembered qualify results — so running QUALIFY again only checks clips that are new or changed.

Cached: the expensive checks — TRANSCRIPT (Whisper), NOISES ("artifacts": Whisper + alignment) and
SCORES (pitch tracking, the recognizer, formants). VOLUME and TRIM are quick signal checks that
compare a clip with the whole set, so they always run.

Per character: characters/<name>/qualify_cache.json (a staging character keeps its own, deleted
with it). Each entry is keyed by the clip's file key and stamped with a fingerprint — the audio's
size and modification time plus its transcript — so a clip that was fixed (ACCEPT rewrites the
audio), re-recorded or re-transcribed is checked again. A clip checked with nothing to report is
remembered too (as None). Scores are stored as raw measurements; the fit is recomputed on load
with the current weights and recordings (sample_platter.refit_clip_score).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from faily.core.characters import CHARACTERS_DIR

VERSION = 2                        # bump whenever a cached check's logic changes (2: cut-off endings, new accent markers)
CACHED = ("transcript", "artifacts", "scores")


def path(char_name: str) -> Path:
    return CHARACTERS_DIR / char_name / "qualify_cache.json"


def fingerprint(clip) -> str:
    """Audio size + modification time + transcript: any of them changing means "check again"."""
    try:
        st = Path(clip.audio).stat()
        audio = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        audio = "missing"
    text = hashlib.sha1((clip.transcript or "").strip().encode()).hexdigest()[:10]
    return f"{audio}:{text}"


def load(char_name: str) -> dict:
    try:
        d = json.loads(path(char_name).read_text())
        if d.get("version") == VERSION:
            return d
    except (OSError, ValueError):
        pass
    return {"version": VERSION, "passes": {}}


def save(char_name: str, cache: dict) -> None:
    p = path(char_name)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, default=_encode))
        tmp.replace(p)
    except OSError:
        pass                                   # remembering is a convenience; never break a check over it


def split(cache: dict, pass_name: str, clips: dict) -> tuple[dict, set]:
    """({key: remembered result (None = checked, nothing to report)}, {keys to check}) for `clips`
    ({key: Clip}). A remembered result only counts if the clip's fingerprint still matches."""
    entries = cache.get("passes", {}).get(pass_name, {})
    have, todo = {}, set()
    for key, clip in clips.items():
        e = entries.get(key)
        if e is not None and e.get("fp") == fingerprint(clip):
            if e.get("result") is not None:
                have[key] = _decode(e["result"])
        else:
            todo.add(key)
    return have, todo


def store(cache: dict, pass_name: str, clips: dict, checked: set, results: dict) -> None:
    """Remember the outcome for every key in `checked` (its result, or None if it had nothing to report),
    and forget entries for clips that no longer exist."""
    entries = cache.setdefault("passes", {}).setdefault(pass_name, {})
    for key in checked:
        if key in clips:
            entries[key] = {"fp": fingerprint(clips[key]), "result": _plain(results.get(key))}
    for key in [k for k in entries if k not in clips]:
        entries.pop(key, None)


def forget(char_name: str) -> None:
    try:
        path(char_name).unlink()
    except OSError:
        pass


# ── (de)serialising: audits hold inflation_audit.Event objects ───────────────

def _encode(o):
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {"__event__": dataclasses.asdict(o)}
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "item"):                     # numpy scalars
        return o.item()
    raise TypeError(f"can't remember {type(o).__name__}")


def _plain(o):
    """A JSON-safe copy (Events tagged so _decode can rebuild them)."""
    return None if o is None else json.loads(json.dumps(o, default=_encode))


def _decode(o):
    if isinstance(o, dict):
        if set(o) == {"__event__"}:
            from faily.modules.inflation_audit import Event
            return Event(**o["__event__"])
        return {k: _decode(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_decode(v) for v in o]
    return o
