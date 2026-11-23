"""Sample platter — a quick, broad look at how each zero-shot setup renders a character,
before committing to a big Data Inflation batch.

Why: zero-shot clips can each sound great and still train a poor Piper voice. On eg2 the
F5-TTS clips sounded right one by one, but they were flatter (3.4 vs 10.6 semitones of
pitch range), faster, and much harder on "s" than her recordings, and every model trained
on them inherited that. Those gaps are measurable, so this samples a coarse grid of
settings per backend on the same few script lines, scores each against the character's
REAL recordings, and lets the user listen and zoom in (refine) where it looks promising.

Every setup speaks the same lines, so the scores compare like for like. Pure logic; the
dialog is ui/tabs/sample_platter_dialog.py. Results live in
characters/<name>/sample_platter/platter.json (+ one folder of clips per setup), replaced
when a new platter starts and extended by refine.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from faily.core.characters import CHARACTERS_DIR, build_ref_audio, get_ref_chain, ref_seconds
from faily.modules.vc import BACKENDS, generate

DIRNAME = "sample_platter"
VERSION = 1

# The script lines every setup speaks: delivery (conversation, a question), articulation
# (sibilance, clusters) and plain talk. QUICK uses the first three.
LINE_CATEGORIES = ("conversation", "intonation", "sibilance", "everyday", "clusters")
LINE_WORDS = (7, 16)               # long enough to carry a melody, short enough to be quick

SIZES = {
    "quick": {"label": "QUICK", "lines": 3},
    "broad": {"label": "BROAD", "lines": 5},
}

# (param1, param2) per backend, chosen to span what each setting does rather than to tile it:
# Chatterbox exaggeration (calm -> theatrical) x CFG (low CFG also slows and loosens delivery);
# XTTS temperature (flat -> lively) and a slower speed; F5 steps (quality) and speed.
GRIDS: dict[str, dict[str, list[tuple[float, float]]]] = {
    "quick": {
        "chatterbox": [(0.5, 0.5), (0.3, 0.5), (0.8, 0.3)],
        "xtts_v2": [(0.75, 1.0), (0.55, 1.0)],
        "f5_tts": [(32, 1.0), (32, 0.85)],
    },
    "broad": {
        "chatterbox": [(0.5, 0.5), (0.3, 0.5), (0.7, 0.5), (0.9, 0.5), (0.7, 0.3), (0.9, 0.3)],
        "xtts_v2": [(0.75, 1.0), (0.55, 1.0), (0.9, 1.0), (0.75, 0.9)],
        "f5_tts": [(32, 1.0), (32, 0.85), (16, 1.0), (48, 1.0)],
    },
}

# How much each part counts in the overall fit (they sum to 1). Clarity and voice match are what
# a Piper voice can least recover from; melody is what every F5-trained eg2 model lacked.
FIT_WEIGHTS = {
    "clarity": 0.25, "match": 0.20, "melody": 0.20,
    "sibilance": 0.10, "pitch": 0.08, "pace": 0.08, "creak": 0.04, "reliability": 0.05,
}
FIT_LABELS = {
    "clarity": "CLARITY", "match": "VOICE", "melody": "MELODY", "sibilance": "S-SOUNDS",
    "pitch": "PITCH", "pace": "PACE", "creak": "SMOOTH", "reliability": "RELIABLE",
}
FIT_HELP = {
    "clarity": "How crisply the words come through, from a recognizer with no language model "
               "(so it can't guess mumbled words back the way Whisper does). Absolute, not vs. the "
               "recordings: a Piper voice copies mush, so lower error is always better.",
    "match": "Voice match: long-term spectrum vs. the recordings, relative to how well the "
             "recordings match themselves.",
    "melody": "Pitch range vs. the recordings: flat clips train a flat, read-aloud voice.",
    "sibilance": "How loud the s / sh sounds sit under the vowels, vs. the recordings. Too loud "
                 "trains harsh, hissy s sounds.",
    "pitch": "Median pitch vs. the recordings.",
    "pace": "Words per second vs. the recordings (theirs include pauses inside a clip, so expect "
            "generated lines to run a little faster).",
    "creak": "Share of voiced sound far below the voice's own pitch (creak / vocal fry, or a "
             "rumble the pitch tracker locks onto), vs. the recordings.",
    "reliability": "Share of clips usable as training data: generated, said the line, sane pace, no "
                   "real clipping.",
}
CREAK_BELOW = 0.6                  # voiced frames under this x the clip's median pitch count as creak
RANGE_BAND = (0.6, 1.8)            # pitch range is taken on frames within this x the median
REF_CER_CLIPS = 20                 # recordings scored for the target's clarity (it's shown, not a target)


# ── setups ───────────────────────────────────────────────────────────────────

def config_id(backend: str, p1: float, p2: float) -> str:
    return f"{backend}~{p1:g}~{p2:g}"


def config_label(backend: str, p1: float, p2: float) -> str:
    cfg = BACKENDS[backend]
    a, b = cfg["param1"], cfg["param2"]
    fmt = lambda p, v: str(int(v)) if p["step"] >= 1 else f"{v:g}"
    return f"{cfg['label']} · {a['label'].lower()} {fmt(a, p1)} · {b['label'].lower()} {fmt(b, p2)}"


def _config(backend: str, p1: float, p2: float, origin: str = "grid") -> dict:
    return {"id": config_id(backend, p1, p2), "backend": backend, "p1": p1, "p2": p2,
            "label": config_label(backend, p1, p2), "origin": origin, "status": "pending",
            "clips": [], "summary": {}, "fit": {}}


def available_backends(has_transcripts: bool) -> list[str]:
    return [b for b in GRIDS["broad"] if b in BACKENDS and (b != "f5_tts" or has_transcripts)]


def grid_configs(size: str, backends: list[str]) -> list[dict]:
    return [_config(b, p1, p2) for b in backends for p1, p2 in GRIDS[size].get(b, [])]


def _snap(p: dict, v: float) -> float:
    v = min(p["max"], max(p["min"], v))
    v = round(round((v - p["min"]) / p["step"]) * p["step"] + p["min"], 6)
    return int(v) if p["step"] >= 1 else v


def refine_configs(cfg: dict, existing_ids: set[str]) -> list[dict]:
    """The neighbours of a setup: each setting nudged down and up by about a tenth of its range
    (at least one slider step), the other kept. Setups already on the platter are skipped."""
    spec = BACKENDS[cfg["backend"]]
    out = []
    for which in ("param1", "param2"):
        p = spec[which]
        d = max(p["step"], round((p["max"] - p["min"]) / 10 / p["step"]) * p["step"])
        for sign in (-1, 1):
            p1, p2 = cfg["p1"], cfg["p2"]
            if which == "param1":
                p1 = _snap(p, p1 + sign * d)
            else:
                p2 = _snap(p, p2 + sign * d)
            new = _config(cfg["backend"], p1, p2, origin=f"refine:{cfg['id']}")
            if new["id"] not in existing_ids and new["id"] != cfg["id"]:
                existing_ids.add(new["id"])
                out.append(new)
    return out


def pick_lines(bank: dict[str, list[str]], n: int, seed: int | None = None) -> list[dict]:
    """One line from each of the first `n` LINE_CATEGORIES (falling back to any category), in the
    word-count sweet spot, no digits (they'd test text normalisation, not the voice)."""
    rng = random.Random(seed)
    cats = list(LINE_CATEGORIES[:n])
    spare = [c for c in bank if c not in cats]
    rng.shuffle(spare)
    out = []
    for cat in cats + spare:
        if len(out) >= n:
            break
        pool = [t for t in bank.get(cat, []) if LINE_WORDS[0] <= len(t.split()) <= LINE_WORDS[1]
                and not re.search(r"\d", t)]
        if pool:
            out.append({"category": cat, "text": rng.choice(pool)})
    return out


# ── measuring ────────────────────────────────────────────────────────────────

def normalize_for_cer(text: str) -> str:
    from faily.modules.autoqualify import spoken_tokens
    t = " ".join(w for w, _ in spoken_tokens(text)).upper()
    t = re.sub(r"[^A-Z' ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def char_error_rate(ref: str, hyp: str) -> float:
    """Levenshtein distance / reference length (characters, spaces included)."""
    if not ref:
        return 0.0 if not hyp else 1.0
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[-1] / len(ref)


def clarity(x: np.ndarray, sr: int, text: str) -> float | None:
    """Character error rate (%) of wav2vec2-base-960h's greedy reading of the clip, vs `text`.
    No language model, so smeared consonants cost characters (Whisper would guess the word)."""
    import torch
    from faily.core.model_manager import manager
    from faily.modules import autoqualify as AQ

    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    if len(x) < 8000:
        return None
    proc, model = manager.load("ctc_aligner", AQ._load_aligner)
    inp = proc(x, sampling_rate=16000, return_tensors="pt").input_values.to(manager.device)
    with torch.no_grad():
        ids = model(inp).logits[0].argmax(-1)
    hyp = proc.batch_decode(ids[None].cpu())[0]
    return round(char_error_rate(normalize_for_cer(text), hyp) * 100, 2)


def sibilance(x: np.ndarray, sr: int) -> float | None:
    """How far (dB) the loud s/sh moments sit below the loud vowel moments: frames where most of
    the energy is 4.5-10 kHz vs frames with almost none there, 90th-percentile level of each.
    Closer to 0 = louder, harsher s sounds. None if the clip has too few of either."""
    from scipy.signal import stft

    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr < 20000:
        return None                 # no 4.5-10 kHz band to speak of
    f, _, Z = stft(x, sr, nperseg=int(0.025 * sr), noverlap=int(0.015 * sr))
    S = np.abs(Z) ** 2
    tot = S[f > 80].sum(axis=0) + 1e-12
    hi = S[(f >= 4500) & (f < 10000)].sum(axis=0)
    db = 10 * np.log10(tot)
    active = db > db.max() - 40
    share = hi / tot
    sib, vow = active & (share > 0.5), active & (share < 0.1)
    if sib.sum() < 3 or vow.sum() < 10:
        return None
    return round(float(10 * np.log10(np.percentile(tot[sib], 90) / np.percentile(tot[vow], 90))), 1)


def pitch_stats(f0: np.ndarray) -> dict:
    """Pitch, pitch range and creak from a voiced pitch track. The range (10th-90th percentile,
    semitones) only counts frames near the voice's own pitch: a few frames of creak or a
    pitch-tracker slip to a subharmonic otherwise blow it up (F5 clips read as 18 semitones
    from ~25% of frames at ~94 Hz). Those frames are reported as creak instead."""
    f0 = np.asarray(f0, dtype=np.float64)
    f0 = f0[np.isfinite(f0)]
    if len(f0) < 5:
        return {"pitch": None, "pitch_range": None, "creak": None}
    med = float(np.median(f0))
    core = f0[(f0 >= RANGE_BAND[0] * med) & (f0 <= RANGE_BAND[1] * med)]
    rng = float(12 * np.log2(np.percentile(core, 90) / np.percentile(core, 10))) if len(core) >= 5 else None
    return {"pitch": round(med, 1), "pitch_range": round(rng, 2) if rng is not None else None,
            "creak": round(float(np.mean(f0 < CREAK_BELOW * med)) * 100, 1)}


def measure_clip(path: Path, text: str, with_clarity: bool = True) -> dict:
    """voice_metrics.measure_audio (pitch measures replaced by pitch_stats) + clarity + sibilance."""
    import soundfile as sf
    from faily.modules import voice_metrics as VM

    x, sr = sf.read(str(path), dtype="float32")
    m = VM.measure_audio(x, sr, text or None, return_f0=True) or {}
    if "f0" in m:
        m.update(pitch_stats(m.pop("f0")))
    m["cer"] = clarity(x, sr, text) if with_clarity and text else None
    m["sib"] = sibilance(x, sr)
    m["clip_frac"] = round(float(np.mean(np.abs(x) >= 0.99)) * 100, 3)
    return m


BAD_CER = 40.0                     # % character errors: the clip didn't say the line
CLIP_FRAC = 0.1                    # % of samples at full scale that counts as audible clipping
WPS_OK = (1.0, 6.0)                # outside this the pace ran away (or stalled)


def clip_flags(m: dict) -> list[str]:
    """What makes a platter clip unusable as training data. Deliberately not
    characters.clip_quality_issues: its "noisy" test takes the quietest 0.2 s as the noise
    floor, which on a tightly trimmed 2-3 s line is still speech, and its "clipping" fires on
    a single full-scale sample (peak-normalised XTTS output)."""
    flags = []
    if not m.get("dur") or m["dur"] < 0.5:
        flags.append("almost no speech")
    if m.get("cer") is not None and m["cer"] > BAD_CER:
        flags.append(f"said something else ({m['cer']:.0f}% character errors)")
    if m.get("dur") and m.get("words"):
        wps = m["words"] / m["dur"]
        if not WPS_OK[0] <= wps <= WPS_OK[1]:
            flags.append(f"pace ran away ({wps:.1f} words/s)")
    if (m.get("clip_frac") or 0) > CLIP_FRAC:
        flags.append(f"clipping ({m['clip_frac']:.2f}% of samples)")
    return flags


def summarize(measures: list[dict]) -> dict:
    from faily.modules import voice_metrics as VM

    base = VM.summarize([m for m in measures if m.get("ltas")])
    for k in ("cer", "sib", "creak"):
        vals = [m[k] for m in measures if m.get(k) is not None]
        base[k] = round(float(np.median(vals)), 2) if vals else None
    return base


def _chain_signature(clips: list[dict]) -> str:
    parts = []
    for c in clips:
        try:
            st = Path(c["audio"]).stat()
            parts.append(f"{c['audio']}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            parts.append(str(c["audio"]))
    import hashlib
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]


def recordings(char_name: str) -> list[dict]:
    """The character's own recordings (uploads + imports, not inflated): what a platter aims at."""
    return [c for c in get_ref_chain(char_name) if c.get("source") != "inflated"]


def target_metrics(char_name: str, use_cache: bool = True) -> dict:
    """The measures of the character's real recordings, cached in the platter folder until they change."""
    from faily.modules import voice_metrics as VM

    clips = recordings(char_name)
    if not clips:
        return {}
    sig = _chain_signature(clips)
    cache = platter_dir(char_name) / "target.json"
    if use_cache:
        try:
            hit = json.loads(cache.read_text())
            if hit.get("signature") == sig:
                return hit
        except (OSError, ValueError):
            pass
    pairs = [(Path(c["audio"]), c.get("transcript", "")) for c in clips]
    pick = [pairs[int(i)] for i in np.unique(np.linspace(0, len(pairs) - 1, min(len(pairs), VM.TARGET_CLIPS)).astype(int))]
    measures = []
    for i, (path, text) in enumerate(pick):        # measured exactly like the platter's clips
        try:
            measures.append(measure_clip(path, text, with_clarity=i < REF_CER_CLIPS))
        except Exception:
            continue
    measures = [m for m in measures if m.get("ltas")]
    out = summarize(measures)
    if len(measures) >= 6:
        out["match_ceiling"] = VM.voice_match(VM.summarize(measures[0::2])["ltas"], VM.summarize(measures[1::2])["ltas"])
    out["n_clips"] = len(clips)
    out["signature"] = sig
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    except OSError:
        pass
    return out


def _closeness(diff: float, scale: float) -> float:
    return round(100 * math.exp(-abs(diff) / scale), 1)


def fit(summary: dict, target: dict, ok: int, total: int) -> dict:
    """0-100 per part (100 = indistinguishable from the recordings on that measure, or perfectly
    clear) and their weighted overall. A part without data is left out of the overall."""
    from faily.modules import voice_metrics as VM

    parts: dict[str, float | None] = dict.fromkeys(FIT_WEIGHTS)
    if summary.get("cer") is not None:
        parts["clarity"] = round(max(0.0, min(100.0, 100 - 4 * (summary["cer"] - 3))), 1)  # 3% -> 100, 28% -> 0
    m = VM.voice_match(summary.get("ltas"), target.get("ltas"))
    if m is not None:
        ceiling = target.get("match_ceiling") or 100.0
        parts["match"] = round(max(0.0, min(100.0, 100 * (m - 75) / max(ceiling - 75, 1))), 1)
    if summary.get("pitch_range") and target.get("pitch_range"):
        parts["melody"] = _closeness(math.log2(summary["pitch_range"] / target["pitch_range"]), 0.7)
    if summary.get("sib") is not None and target.get("sib") is not None:
        parts["sibilance"] = _closeness(summary["sib"] - target["sib"], 4.0)
    if summary.get("pitch") and target.get("pitch"):
        parts["pitch"] = _closeness(12 * math.log2(summary["pitch"] / target["pitch"]), 3.0)
    if summary.get("wps") and target.get("wps"):
        parts["pace"] = _closeness(math.log(summary["wps"] / target["wps"]), 0.35)
    if summary.get("creak") is not None and target.get("creak") is not None:
        parts["creak"] = _closeness(max(0.0, summary["creak"] - target["creak"]), 6.0)    # only extra creak costs
    if total:
        parts["reliability"] = round(100 * ok / total, 1)
    have = {k: v for k, v in parts.items() if v is not None}
    w = sum(FIT_WEIGHTS[k] for k in have)
    parts["overall"] = round(sum(FIT_WEIGHTS[k] * v for k, v in have.items()) / w, 1) if w else None
    parts["voice_match"] = m
    return parts


# ── state on disk ────────────────────────────────────────────────────────────

def platter_dir(char_name: str) -> Path:
    return CHARACTERS_DIR / char_name / DIRNAME


def _state_path(char_name: str) -> Path:
    return platter_dir(char_name) / "platter.json"


def new_state(char_name: str, size: str, configs: list[dict], lines: list[dict]) -> dict:
    return {"version": VERSION, "char": char_name, "size": size, "lines": lines, "configs": configs,
            "created": datetime.now().isoformat(timespec="seconds"), "target": {}}


def save_state(char_name: str, state: dict) -> None:
    p = _state_path(char_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(p)


def load_state(char_name: str) -> dict | None:
    try:
        st = json.loads(_state_path(char_name).read_text())
    except (OSError, ValueError):
        return None
    if st.get("version") != VERSION:
        return None
    for c in st.get("configs", []):
        if c.get("status") == "running":
            c["status"] = "pending"       # interrupted mid-setup: it runs again next time
    return st


def clear(char_name: str) -> None:
    shutil.rmtree(platter_dir(char_name), ignore_errors=True)


def ranked(state: dict) -> list[dict]:
    """Finished setups best-first, then the rest in platter order."""
    done = [c for c in state.get("configs", []) if c.get("status") == "done"]
    rest = [c for c in state.get("configs", []) if c.get("status") != "done"]
    done.sort(key=lambda c: -(c.get("fit", {}).get("overall") or -1))
    return done + rest


def estimate_seconds(configs: list[dict], n_lines: int, state: dict | None = None) -> float:
    """Rough wall time: measured seconds per clip per backend where a platter already has them,
    else a conservative guess; plus a model load per backend."""
    guess = {"chatterbox": 6.0, "xtts_v2": 6.0, "f5_tts": 4.0}
    seen: dict[str, list[float]] = {}
    for c in (state or {}).get("configs", []):
        if c.get("gen_seconds_per_clip"):
            seen.setdefault(c["backend"], []).append(c["gen_seconds_per_clip"])
    total, backends = 0.0, set()
    for c in configs:
        per = float(np.median(seen[c["backend"]])) if c["backend"] in seen else guess.get(c["backend"], 8.0)
        total += n_lines * (per + 1.5)          # + measuring
        backends.add(c["backend"])
    return total + 25.0 * len(backends)


# ── running ──────────────────────────────────────────────────────────────────

async def run(
    char_name: str,
    state: dict,
    cancel_flag: list[bool],
    on_event: Callable[[str, dict], None] | None = None,
) -> dict:
    """Generate + score every pending setup in `state` (grouped by backend, so each model loads
    once), saving the state after each one. on_event(kind, info): "target", "clip"
    ({config, done, total}), "config" (a setup finished), "error"."""
    emit = on_event or (lambda kind, info: None)
    root = platter_dir(char_name)
    root.mkdir(parents=True, exist_ok=True)
    state["target"] = await asyncio.to_thread(target_metrics, char_name)
    save_state(char_name, state)
    emit("target", state["target"])

    pending = [c for c in state["configs"] if c.get("status") == "pending"]
    lines = state["lines"]
    total = len(pending) * len(lines)
    done = 0
    order = list(dict.fromkeys(c["backend"] for c in pending))
    for backend in order:
        if cancel_flag[0]:
            break
        group = [c for c in pending if c["backend"] == backend]
        stack = contextlib.ExitStack()
        try:
            ref_path, ref_text = stack.enter_context(build_ref_audio(
                char_name, require_transcript=backend == "f5_tts",
                max_duration=ref_seconds(backend), live_only=True))
        except Exception as exc:                          # e.g. no transcripts for F5
            stack.close()
            for c in group:
                c["status"], c["error"] = "error", str(exc)
                emit("error", {"config": c, "error": str(exc)})
            save_state(char_name, state)
            continue
        with stack:
            for cfg in group:
                if cancel_flag[0]:
                    break
                cfg["status"], cfg["clips"] = "running", []
                cfg.pop("error", None)
                cdir = root / re.sub(r"[^\w.~-]", "_", cfg["id"])
                shutil.rmtree(cdir, ignore_errors=True)
                cdir.mkdir(parents=True)
                gen_times, measures, ok = [], [], 0
                for i, line in enumerate(lines):
                    if cancel_flag[0]:
                        break
                    clip = {"line": i}
                    try:
                        t0 = time.time()
                        made = await asyncio.to_thread(
                            generate, line["text"], ref_path, None, cdir, backend,
                            cfg["p1"], cfg["p2"], ref_text, char_name,
                        )
                        gen_times.append(time.time() - t0)
                        dest = cdir / f"line{i + 1}.wav"
                        shutil.move(str(made), dest)
                        clip["path"] = dest.relative_to(CHARACTERS_DIR / char_name).as_posix()
                        m = await asyncio.to_thread(measure_clip, dest, line["text"])
                        measures.append(m)
                        clip["issues"] = clip_flags(m)
                        clip.update({k: m.get(k) for k in ("cer", "sib", "pitch", "pitch_range", "creak", "dur", "words")})
                        if not clip["issues"]:
                            ok += 1
                    except Exception as exc:
                        clip["error"] = str(exc)[-300:]
                        emit("error", {"config": cfg, "error": clip["error"]})
                    cfg["clips"].append(clip)
                    done += 1
                    emit("clip", {"config": cfg, "done": done, "total": total})
                if cancel_flag[0] and len(cfg["clips"]) < len(lines):
                    cfg["status"], cfg["clips"] = "pending", []       # half a setup isn't comparable
                    shutil.rmtree(cdir, ignore_errors=True)
                    break
                summ = summarize(measures)
                cfg["fit"] = fit(summ, state["target"], ok, len(lines))
                cfg["summary"] = summ               # keeps its spectrum (ltas), so a changed target can re-fit it
                cfg["gen_seconds_per_clip"] = round(float(np.median(gen_times)), 1) if gen_times else None
                cfg["status"] = "done" if measures else "error"
                if not measures:
                    cfg["error"] = cfg.get("error") or "no clip could be generated"
                save_state(char_name, state)
                emit("config", {"config": cfg})
    save_state(char_name, state)
    return state
