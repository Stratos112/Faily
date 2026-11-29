"""Sample platter — a quick, broad look at how each zero-shot setup renders a character,
before committing to a big Data Inflation batch.

Why: zero-shot clips can each sound great and still train a poor Piper voice. On eg2 the
F5-TTS clips sounded right one by one, but they were flatter (3.4 vs 10.6 semitones of
pitch range), faster, and much harder on "s" than her recordings, and every model trained
on them inherited that. Those gaps are measurable, so this samples a coarse grid of
settings per backend on the same few script lines, scores each against the character's
REAL recordings, and lets the user listen and zoom in (refine) where it looks promising.

Every setup speaks the same lines, so the scores compare like for like. Pure logic; the
panel (the wizard's first step) is ui/tabs/sample_platter_panel.py. Results live in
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
# a Piper voice can least recover from; melody is what every F5-trained eg2 model lacked; accent is
# what the user hears first in Chatterbox / XTTS clips (Southern / Appalachian vowels). Eight parts
# = the eight validated glyph colours: "usable" (share of clips fit for training, nearly always
# 100) is shown beside the score instead of being a ninth part.
FIT_WEIGHTS = {
    "clarity": 0.20, "match": 0.20, "melody": 0.15,
    "sibilance": 0.10, "pitch": 0.10, "pace": 0.05, "creak": 0.05, "accent": 0.15,
}
DEFAULT_WEIGHTS = dict(FIT_WEIGHTS)
ACCENT_SPACE_WEIGHT = 0.3          # the vowel profile's share of ACCENT; the accent classifier gets the rest (it is the one that tells accents apart)
RANK_MIN_SPREAD = 3.0              # a part whose scores differ by less than this across the platter doesn't rank


def current_points() -> dict[str, int]:
    """The user's split of the 100 points (the platter's lights, saved in Settings), or the defaults.
    It may add up to less than 100 while lights are being moved around."""
    try:
        from faily.core.settings import get_platter_weights
        pts = get_platter_weights()
    except Exception:                          # noqa: BLE001
        pts = None
    if pts is None:
        return to_points(DEFAULT_WEIGHTS)
    return {k: max(0, int(pts.get(k, 0) or 0)) for k in DEFAULT_WEIGHTS}


def current_weights() -> dict:
    """The weights in use, as fractions of the points handed out (all 0 if no light is on — the overall
    is then left blank rather than silently falling back to the defaults)."""
    pts = current_points()
    total = sum(pts.values())
    return {k: v / total for k, v in pts.items()} if total > 0 else {k: 0.0 for k in DEFAULT_WEIGHTS}


def to_points(weights: dict) -> dict[str, int]:
    """Fractions -> whole points summing to exactly 100 (largest remainder)."""
    raw = {k: max(0.0, weights.get(k, 0.0)) for k in DEFAULT_WEIGHTS}
    total = sum(raw.values()) or 1.0
    exact = {k: 100 * v / total for k, v in raw.items()}
    pts = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: -(exact[k] - pts[k]))[: 100 - sum(pts.values())]:
        pts[k] += 1
    return pts


LIGHT = 5                          # points per light
LIGHTS = 100 // LIGHT              # lights to hand out (20)


def to_lights(weights: dict) -> dict[str, int]:
    """Fractions -> whole lights summing to exactly LIGHTS (largest remainder); all 0 stays all 0."""
    raw = {k: max(0.0, weights.get(k, 0.0)) for k in DEFAULT_WEIGHTS}
    total = sum(raw.values())
    if total <= 0:
        return {k: 0 for k in DEFAULT_WEIGHTS}
    exact = {k: LIGHTS * v / total for k, v in raw.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: -(exact[k] - out[k]))[: LIGHTS - sum(out.values())]:
        out[k] += 1
    return out


def set_level(lights: dict[str, int], key: str, level: int) -> tuple[dict[str, int], bool]:
    """Set one category to `level` lights, but only as far as the unassigned lights allow — turning
    lights on never takes them from another category. Returns (new lights, whether it was capped)."""
    level = max(0, min(LIGHTS, int(level)))
    free = LIGHTS - sum(lights.values())
    have = lights.get(key, 0)
    new = min(level, have + free)
    return {**lights, key: new}, new < level


FIT_LABELS = {
    "clarity": "CLARITY", "match": "VOICE", "melody": "MELODY", "sibilance": "SIBILANCE",
    "pitch": "PITCH", "pace": "PACE", "creak": "SMOOTH", "accent": "ACCENT",
}
FIT_HELP = {
    "clarity": "How crisply the words come through, from a recognizer with no language model "
               "(so it can't guess mumbled words back the way Whisper does). Absolute, not vs. the "
               "recordings: a Piper voice copies mush, so lower error is always better.",
    "match": "Voice match: long-term spectrum vs. the recordings, relative to how well the "
             "recordings match themselves.",
    "melody": "Pitch range vs. the recordings: flat clips train a flat, read-aloud voice.",
    "sibilance": "Sibilance: how loud the s / sh sounds sit under the vowels, vs. the recordings. Too "
                 "loud trains harsh, hissy s sounds.",
    "pitch": "Median pitch vs. the recordings.",
    "pace": "Words per second vs. the recordings (theirs include pauses inside a clip, so expect "
            "generated lines to run a little faster).",
    "creak": "Share of voiced sound far below the voice's own pitch (creak / vocal fry, or a "
             "rumble the pitch tracker locks onto), vs. the recordings.",
    "accent": "How far each clip's accent is from the voice being matched, in ANY direction: every stressed vowel "
              "of every clip (vowel classes, glides, the r, vowels before n) with each voice's formants "
              "normalised to its own vowel space, plus rhythm, vowel reduction, the flap and how a sentence ends. "
              "Scored token by token against the recordings (a class they show too rarely falls back to the base "
              "voice), so takes that each drift a different way score low. 100 = within the target's own "
              "wobble, 50 = one tolerance away.",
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
                if hit.get("accent_id") is None:               # cached before the accent classifier existed
                    hit["accent_id"] = _id_baseline([Path(c["audio"]) for c in clips])
                    cache.write_text(json.dumps(hit))
                if not _target_has_lisp(hit):                  # cached before the s -> th lisp measure existed
                    from faily.modules import accent
                    hit["accent"] = accent.baseline([(Path(c["audio"]), c.get("transcript", "")) for c in clips])
                    hit["space"] = None
                if hit.get("space") is None:                   # cached before the accent profile existed
                    hit["space"] = _space_baseline([(Path(c["audio"]), c.get("transcript", "")) for c in clips])
                    cache.write_text(json.dumps(hit))
                if hit.get("accent") and not any("spread" in (e or {}) for e in hit["accent"].values()):
                    from faily.modules import accent        # cached before the markers kept their spread
                    hit["accent"] = accent.baseline([(Path(c["audio"]), c.get("transcript", "")) for c in clips])
                    cache.write_text(json.dumps(hit))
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
    try:
        from faily.modules import accent
        out["accent"] = accent.baseline(pairs)
    except Exception:                          # noqa: BLE001  (the accent check is extra, never a blocker)
        out["accent"] = None
    out["space"] = _space_baseline(pairs)
    out["accent_id"] = _id_baseline([Path(c["audio"]) for c in clips])
    out["signature"] = sig
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    except OSError:
        pass
    return out


def _closeness(diff: float, scale: float) -> float:
    return round(100 * math.exp(-abs(diff) / scale), 1)


def fit(summary: dict, target: dict, ok: int, total: int, accent: dict | None = None,
        weights: dict | None = None) -> dict:
    """0-100 per part (100 = indistinguishable from the recordings on that measure, or perfectly
    clear) and their weighted overall. A part without data is left out of the overall. `accent` is
    accent.score() of the configuration vs the base voice; "usable" (share of clips fit for
    training) is reported but not weighted."""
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
    if accent and accent.get("score") is not None:
        parts["accent"] = accent["score"]
    W = weights or current_weights()
    have = {k: v for k, v in parts.items() if v is not None}
    w = sum(W.get(k, 0.0) for k in have)
    parts["overall"] = round(sum(W.get(k, 0.0) * v for k, v in have.items()) / w, 1) if w else None
    parts["voice_match"] = m
    parts["usable"] = round(100 * ok / total, 1) if total else None
    return parts


def _usable(cfg: dict) -> tuple[int, int]:
    clips = cfg.get("clips") or []
    return sum(1 for c in clips if c.get("path") and not c.get("issues")), len(clips)


def config_accent(cfg: dict, state: dict) -> dict | None:
    """accent.distance_score() of a configuration: each of its clips' markers against the TARGET voice (the
    character's recordings where they show a marker clearly, else the base voice), in any direction. None if
    the configuration wasn't measured or there is no target. A platter sampled before per-clip markers were
    kept falls back to the one pooled value."""
    from faily.modules import accent
    summ = cfg.get("accent")
    if not summ:
        return None
    tgt = accent.targets((state.get("target") or {}).get("accent"), (state.get("base") or {}).get("accent"))
    if not tgt:
        return None
    raw = cfg.get("accent_clips")
    if raw:
        kits = [x for r in raw for x in (r.get("kit") or [])]
        kit = float(np.median(kits)) if kits else None
        clips = [clip_v for r in raw if (clip_v := accent.clip_values(r, kit))]
    else:
        clips = [{k: e["value"] for k, e in summ.items() if isinstance(e, dict) and e.get("value") is not None}]
    legacy = accent.distance_score(clips, tgt)
    out = dict(legacy)
    parts: list[tuple[float, float]] = []                 # (weight, score)
    st = state.get("target") or {}
    spc, rec = cfg.get("space_clips"), st.get("space")
    if spc and rec:
        from faily.modules import accent_space
        got = accent_space.score(spc, accent_space.targets(rec, (state.get("base") or {}).get("space_clips")))
        if got:
            out.update({k: v for k, v in got.items() if k != "score"})
            out["space_score"] = got["score"]
            parts.append((ACCENT_SPACE_WEIGHT, got["score"]))
    ids, tid = cfg.get("id_clips"), st.get("accent_id")
    if ids and tid:
        from faily.modules import accent_id
        got = accent_id.score(ids, tid)
        if got:
            out["id"] = got
            parts.append((1 - ACCENT_SPACE_WEIGHT, got["score"]))
    if parts:
        w = sum(a for a, _ in parts)
        out["score"] = round(sum(a * v for a, v in parts) / w, 1)
        out["legacy"] = legacy["score"]
    return out


def refit(state: dict, weights: dict | None = None) -> None:
    """Recompute every finished configuration's fit from what was measured (its summary, clips and accent
    markers) — after the weights change, or once the base voice's accent reference exists."""
    target = state.get("target") or {}
    W = weights or current_weights()
    for c in state.get("configs", []):
        if c.get("status") == "done" and c.get("summary"):
            ok, total = _usable(c)
            c["fit"] = fit(c["summary"], target, ok, total, accent=config_accent(c, state), weights=W)
    base = state.get("base") or {}
    if base.get("status") == "done" and base.get("summary"):
        ok, total = _usable(base)
        base["fit"] = fit(base["summary"], target, ok, total, weights=W)
    _rank(state, W)


def _rank(state: dict, W: dict) -> None:
    """Make `overall` a RANK score: each part is stretched across the platter's finished configurations
    (worst = 0, best = 100) before weighting, so a part's points buy influence in proportion — a
    part every configuration scores alike can't separate them and drops out. The absolute weighted
    mean (distance from the recordings) is kept as `overall_abs`. With fewer than two configurations
    or no part that differs, `overall` stays absolute."""
    done = [c for c in state.get("configs", []) if c.get("status") == "done" and c.get("fit")]
    for c in done + [state.get("base") or {}]:
        if c.get("fit"):
            c["fit"]["overall_abs"] = c["fit"].get("overall")
    if len(done) < 2:
        return
    span = {}
    for k in FIT_WEIGHTS:
        vals = [c["fit"][k] for c in done if c["fit"].get(k) is not None]
        if len(vals) >= 2 and max(vals) - min(vals) >= RANK_MIN_SPREAD:
            span[k] = (min(vals), max(vals))
    if not span:
        return
    for c in done + [state.get("base") or {}]:
        f = c.get("fit")
        if not f:
            continue
        have = {k: max(0.0, min(100.0, 100 * (f[k] - lo) / (hi - lo)))
                for k, (lo, hi) in span.items() if f.get(k) is not None and W.get(k, 0.0) > 0}
        w = sum(W[k] for k in have)
        f["overall"] = round(sum(W[k] * v for k, v in have.items()) / w, 1) if w else None


# ── state on disk ────────────────────────────────────────────────────────────

def platter_dir(char_name: str) -> Path:
    return CHARACTERS_DIR / char_name / DIRNAME


def _state_path(char_name: str) -> Path:
    return platter_dir(char_name) / "platter.json"


def new_state(char_name: str, size: str, configs: list[dict], lines: list[dict]) -> dict:
    """A fresh platter. The accent marker sentence (accent.MARKER_LINE) is always added as the last line."""
    from faily.modules.accent import MARKER_LINE
    lines = [l for l in lines if not l.get("marker")] + [{"category": "accent", "text": MARKER_LINE, "marker": True}]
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
    refit(st)                             # scores always follow the current weights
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
        total += (n_lines + 1) * (per + 1.5)    # + the accent line; + measuring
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
    state["recordings"] = await asyncio.to_thread(recordings_profile, state["target"], char_name)
    save_state(char_name, state)
    emit("target", state["target"])
    if (state.get("base") or {}).get("status") != "done" and not cancel_flag[0]:
        try:
            await run_base(char_name, state)
        except Exception as exc:                          # noqa: BLE001  (the base row is a comparison, never a blocker)
            state["base"] = None
            emit("error", {"config": {"label": "base voice"}, "error": str(exc)})
        save_state(char_name, state)
        emit("base", state.get("base") or {})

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
                gen_times, measures, accents, spaces, ids, ok = [], [], [], [], [], 0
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
                        acc = await asyncio.to_thread(_accent_markers, dest, line["text"])
                        if acc is not None:
                            accents.append(acc)
                        sp = await asyncio.to_thread(_space_markers, dest, line["text"])
                        if sp is not None:
                            spaces.append(sp)
                        pid = await asyncio.to_thread(_id_classify, dest)
                        if pid is not None:
                            ids.append(pid)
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
                cfg["accent"] = _accent_summary(accents)
                cfg["accent_clips"] = accents               # per clip, so consistency between takes can be scored
                cfg["space_clips"] = spaces                 # the whole-vowel-space profile per clip (accent_space)
                cfg["id_clips"] = ids                       # the accent classifier's distribution per clip (accent_id)
                cfg["fit"] = fit(summ, state["target"], ok, len(lines), accent=config_accent(cfg, state))
                cfg["summary"] = summ               # keeps its spectrum (ltas), so a changed target can re-fit it
                cfg["gen_seconds_per_clip"] = round(float(np.median(gen_times)), 1) if gen_times else None
                cfg["status"] = "done" if measures else "error"
                if not measures:
                    cfg["error"] = cfg.get("error") or "no clip could be generated"
                save_state(char_name, state)
                emit("config", {"config": cfg})
    save_state(char_name, state)
    return state


# ── the base voice row ───────────────────────────────────────────────────────

def base_voice_key() -> str:
    """The base voice the TRAINING tab trains from (the default_base_voice setting)."""
    from faily.core.settings import get_default_base_voice
    return get_default_base_voice()


async def run_base(char_name: str, state: dict) -> dict | None:
    """Render the platter's lines with the base voice's preview model (CPU, the piper binary) and
    measure them like a setup: what LOCKING an aspect would keep. None if the base voice's preview
    model isn't downloaded."""
    from faily.modules import piper as P

    key = base_voice_key()
    if key not in P.BASE_VOICES or not P.sample_ready(key):
        state["base"] = None
        return None
    onnx = P.sample_onnx_path(key)
    bdir = platter_dir(char_name) / f"base~{key}"
    bdir.mkdir(parents=True, exist_ok=True)
    row = {"key": key, "label": P.BASE_VOICES[key].get("label", key), "clips": [], "status": "running"}
    measures = []
    for i, line in enumerate(state["lines"]):
        dest = bdir / f"line{i + 1}.wav"
        clip = {"line": i}
        try:
            if not dest.exists():
                await asyncio.to_thread(P.infer, line["text"], onnx, dest)
            m = await asyncio.to_thread(measure_clip, dest, line["text"])
            measures.append(m)
            clip["path"] = dest.relative_to(CHARACTERS_DIR / char_name).as_posix()
            clip["issues"] = clip_flags(m)
            clip.update({k: m.get(k) for k in ("cer", "sib", "pitch", "pitch_range", "creak", "dur", "words")})
        except Exception as exc:                      # noqa: BLE001
            clip["error"] = str(exc)[-300:]
        row["clips"].append(clip)
    row["summary"] = summarize(measures)
    base_acc = [a for c, l in zip(row["clips"], state["lines"]) if c.get("path")
                for a in [_accent_markers(bdir / f"line{c['line'] + 1}.wav", l["text"])] if a is not None]
    row["accent"] = _accent_summary(base_acc)
    row["accent_clips"] = base_acc
    row["space_clips"] = [a for c, l in zip(row["clips"], state["lines"]) if c.get("path")
                          for a in [_space_markers(bdir / f"line{c['line'] + 1}.wav", l["text"])] if a is not None]
    row["fit"] = fit(row["summary"], state.get("target") or {}, sum(1 for c in row["clips"] if c.get("path") and not c.get("issues")),
                     len(row["clips"]))
    row["status"] = "done" if measures else "error"
    state["base"] = row
    return row


# ── what a model trained on a setup would inherit ────────────────────────────
# Thresholds for the plain-language readout. Each line is a consequence you'd hear in a
# Piper voice trained mostly on the setup's clips, not a defect of any one clip.

def inherits(summary: dict, fit_parts: dict, target: dict) -> list[dict]:
    """[{aspect, severity: "strong"|"mild", text}], worst first. Only gaps worth mentioning."""
    out = []

    def add(aspect, score, text):
        if score is None or score >= 75:
            return
        out.append({"aspect": aspect, "severity": "strong" if score < 50 else "mild", "score": score, "text": text})

    s, t, f = summary, target, fit_parts
    if s.get("cer") is not None:
        add("pronunciation", f.get("clarity"),
            f"Consonants come through less clearly ({s['cer']:.0f}% character errors) — the model would "
            "learn mumbled, smeared words.")
    if s.get("pitch_range") and t.get("pitch_range"):
        r = s["pitch_range"] / t["pitch_range"]
        add("rhythm", f.get("melody"),
            f"{'Flatter' if r < 1 else 'More animated'} melody than the recordings ({s['pitch_range']:.1f} vs "
            f"{t['pitch_range']:.1f} semitones) — the model would sound "
            f"{'even and read-aloud' if r < 1 else 'more sing-song than they do'}.")
    if s.get("wps") and t.get("wps"):
        r = s["wps"] / t["wps"]
        add("rhythm", f.get("pace"),
            f"{'Faster' if r > 1 else 'Slower'} than the recordings ({s['wps']:.1f} vs {t['wps']:.1f} words/s"
            f"{', theirs include pauses' if r > 1 else ''}) — the model would talk "
            f"{'quicker and more clipped' if r > 1 else 'slower and more drawn out'}.")
    if s.get("sib") is not None and t.get("sib") is not None:
        d = s["sib"] - t["sib"]
        add("timbre", f.get("sibilance"),
            f"Sibilance (s / sh sounds) {abs(d):.0f} dB {'louder' if d > 0 else 'softer'} than in the recordings — the model "
            f"would have {'sharp, hissy' if d > 0 else 'dull, soft'} s sounds.")
    if s.get("creak") is not None and t.get("creak") is not None:
        add("timbre", f.get("creak"),
            f"Creak / vocal fry in {s['creak']:.0f}% of voiced sound (recordings {t['creak']:.0f}%) — the model "
            "would pick up gravelly, creaky phrase endings.")
    if s.get("pitch") and t.get("pitch"):
        st = 12 * math.log2(s["pitch"] / t["pitch"])
        add("timbre", f.get("pitch"),
            f"Pitched {abs(st):.1f} semitones {'higher' if st > 0 else 'lower'} than the recordings — the model's "
            f"voice would sit {'higher' if st > 0 else 'lower'}.")
    add("timbre", f.get("match"),
        f"Overall tone differs from the recordings (spectrum match {f.get('voice_match')}%) — the model would "
        "sound like a different person with a similar voice.")
    out.sort(key=lambda x: x["score"])
    return out


# ── which source should teach each part of the model ─────────────────────────
# Piper's three lockable parts (piper.MATCH_ASPECTS) and the measures that show how good a
# source is at teaching each. The recordings are the target, so they always "match" on
# melody/pace/timbre; what limits them as a teacher is data quality and quantity. On eg2
# (recordings at 31% character errors, ~10 min, room noise), every part trained on them —
# even rhythm alone, with everything else locked and verified frozen — turned the voice
# mumbly; the zero-shot clips taught crisp pronunciation; locking rhythm to the base voice
# kept the best delivery; a little of the recordings blended into timbre only (low LR) gave
# the preferred model.
RECORDINGS_CLEAR_CER = 15.0        # recordings above this teach mumbling to any part they train
RECORDINGS_ENOUGH_MIN = 20.0       # below this, recordings can't be a part's only teacher
TEACH_MARGIN = 5.0                 # a source must beat locking (the base voice) by this to be worth unlocking
WEAK_TEACHER = 50.0                # a part whose best teacher scores under this will carry that teacher's flaws

ASPECT_PARTS = {
    "pronunciation": ("clarity", "accent"),
    "rhythm": ("melody", "pace", "creak"),
    "timbre": ("match", "sibilance", "creak", "pitch"),
}


def _part_mean(fit_parts: dict, keys) -> float | None:
    vals = [fit_parts.get(k) for k in keys if fit_parts.get(k) is not None]
    return round(float(np.mean(vals)), 1) if vals else None


def recordings_profile(target: dict, char_name: str | None = None) -> dict:
    """Whether the recordings are clear enough / long enough to teach a part directly."""
    minutes = None
    if char_name:
        try:
            from faily.core import refs
            minutes = round(sum(refs.clip_seconds(Path(c["audio"])) for c in recordings(char_name)) / 60, 1)
        except Exception:                      # noqa: BLE001
            minutes = None
    cer = target.get("cer")
    return {"minutes": minutes, "cer": cer,
            "clear": cer is None or cer <= RECORDINGS_CLEAR_CER,
            "enough": minutes is None or minutes >= RECORDINGS_ENOUGH_MIN}


def teachers(cfg: dict, base: dict | None, rec: dict) -> dict:
    """{aspect: {"setup": score, "base": score, "recordings": str, "best": "setup"|"base"|"recordings", "why": str}}."""
    out = {}
    sf, bf = cfg.get("fit") or {}, (base or {}).get("fit") or {}
    for aspect, keys in ASPECT_PARTS.items():
        s, b = _part_mean(sf, keys), _part_mean(bf, keys) if base else None
        if aspect == "timbre":
            b = None                           # the base voice is someone else: locking timbre never helps
        rec_ok = rec["clear"] and rec["enough"]
        if rec_ok and aspect != "pronunciation":
            best, why = "recordings", "the recordings are clear and long enough to teach it directly"
        elif s is not None and (b is None or s >= b + TEACH_MARGIN):
            best = "setup"
            why = (f"these clips score {s:.0f}" + (f" vs the base voice's {b:.0f}" if b is not None else "")
                   + (" — and the recordings are too " + ("mumbly" if not rec["clear"] else "short")
                      + " to teach it" if not rec_ok else ""))
        elif b is not None:
            best = "base"
            why = (f"the base voice scores {b:.0f} vs these clips' {s:.0f}" if s is not None else "no measure for these clips") \
                + " — lock it" + ("" if rec_ok else (", and the recordings are too " + ("mumbly" if not rec["clear"] else "short")
                                                     + " to teach it"))
        else:
            best, why = "setup", "nothing to compare against"
        best_score = {"setup": s, "base": b}.get(best)
        out[aspect] = {"setup": s, "base": b, "best": best, "why": why,
                       "weak": best_score is not None and best_score < WEAK_TEACHER,
                       "recordings": "ok" if rec_ok else ("too mumbly" if not rec["clear"] else "too little audio")}
    return out


def recipe(cfg: dict, base: dict | None, rec: dict, base_label: str = "the base voice") -> list[dict]:
    """A staged training plan from teachers(): [{title, data, match, lr, epochs, why}]. The numbers
    are what worked on eg2 (stage 1 plateaued in ~10-15 epochs at 1e-4; the blend at 1e-5 x 20)."""
    t = teachers(cfg, base, rec)
    match1 = {a: ("reference" if t[a]["best"] in ("setup", "recordings") else "base") for a in ASPECT_PARTS}
    match1["timbre"] = "reference"
    unlocked = [a for a, v in match1.items() if v == "reference"]
    locked = [a for a, v in match1.items() if v == "base"]
    steps = [{
        "title": f"Stage 1 — fresh from {base_label}",
        "data": "the inflated clips made with this configuration" + (" + the recordings" if rec["clear"] and rec["enough"] else ""),
        "match": match1, "lr": 1e-4, "epochs": 25,
        "why": ("Unlock " + ", ".join(unlocked) + " (best taught by "
                + ", ".join(f"{a}: {t[a]['best']}" for a in unlocked) + ")"
                + (f"; lock {', '.join(locked)} to {base_label} ({'; '.join(t[a]['why'] for a in locked)})" if locked else "")
                + ". Save the checkpoint with the best clarity / voice match; on eg2 it plateaued after 10-15 epochs."),
    }]
    if not (rec["clear"] and rec["enough"]):
        steps.append({
            "title": "Stage 2 — blend in the recordings (timbre only)",
            "data": "everything (inflated + recordings)",
            "match": {"timbre": "reference", "rhythm": "base", "pronunciation": "base"}, "lr": 1e-5, "epochs": 20,
            "why": ("Resume stage 1's saved model. The recordings are " + ("mumbly" if not rec["clear"] else "short")
                    + ", so they only touch timbre, gently: this adds their own colour without teaching their "
                    "articulation. On eg2 this was the preferred model (crisper than the recordings-heavy ones, "
                    "more like her than stage 1)."),
        })
    warnings = [f"No good teacher for {a} here (best {t[a][t[a]['best']]:.0f}/100) — the model will carry these "
                f"clips' {a} flaws; another configuration may do better." for a in ASPECT_PARTS
                if t[a]["weak"] and t[a]["best"] in ("setup", "base")]
    if warnings:
        steps[0]["warnings"] = warnings
    return steps


# ── the setups as a tree (the palette's clusters and the nested list) ────────
# backend -> its grid setups -> the refinements of a setup (origin "refine:<parent id>") -> ...
# The view (which setup each backend's cluster is centred on, what's hidden) is saved in the
# state under "view" so the palette reopens as it was left.

def parent_id(cfg: dict) -> str | None:
    """The configuration this one hangs under (refined from, or added by hand while the cluster was
    centred on it), or None for one directly under its backend."""
    o = cfg.get("origin") or ""
    return o.split(":", 1)[1] if o.startswith(("refine:", "custom:")) and o.split(":", 1)[1] else None


def is_custom(cfg: dict) -> bool:
    return (cfg.get("origin") or "").startswith("custom")


def custom_config(state: dict, backend: str, p1: float, p2: float, parent: str | None = None) -> tuple[dict, bool]:
    """A configuration with hand-picked settings (snapped to the sliders' ranges and steps), added under
    `parent` (None = directly under the backend) to be sampled with the platter's lines.
    Returns (config, created) — an existing one with the same settings is returned instead of a copy."""
    spec = BACKENDS[backend]
    p1, p2 = _snap(spec["param1"], p1), _snap(spec["param2"], p2)
    cid = config_id(backend, p1, p2)
    existing = next((c for c in state.get("configs", []) if c["id"] == cid), None)
    if existing is not None:
        return existing, False
    cfg = _config(backend, p1, p2, origin=f"custom:{parent or ''}")
    state.setdefault("configs", []).append(cfg)
    return cfg, True


def children_of(state: dict, backend: str, node: str | None) -> list[dict]:
    """The setups directly under `node` (None = the backend itself), in platter order."""
    return [c for c in state.get("configs", []) if c["backend"] == backend and parent_id(c) == node]


def lineage(state: dict, cfg_id: str) -> list[str]:
    """Ids from the grid setup down to cfg_id."""
    by_id = {c["id"]: c for c in state.get("configs", [])}
    out, cur = [], by_id.get(cfg_id)
    while cur is not None and cur["id"] not in out:
        out.insert(0, cur["id"])
        cur = by_id.get(parent_id(cur) or "")
    return out


def backends_in(state: dict) -> list[str]:
    return list(dict.fromkeys(c["backend"] for c in state.get("configs", [])))


def backend_average(state: dict, backend: str) -> dict:
    """The mean of each fit part over a backend's finished setups (and how many), for its centre bowl."""
    done = [c for c in state.get("configs", []) if c["backend"] == backend and c.get("status") == "done"]
    out: dict = {"n": len(done)}
    for k in list(FIT_WEIGHTS) + ["overall"]:
        vals = [c["fit"][k] for c in done if (c.get("fit") or {}).get(k) is not None]
        out[k] = round(float(np.mean(vals)), 1) if vals else None
    return out


def view(state: dict) -> dict:
    v = state.setdefault("view", {})
    v.setdefault("focus", {})
    v.setdefault("hidden", [])
    return v


def focus_of(state: dict, backend: str) -> str | None:
    """The setup a backend's cluster is centred on (None = the backend's average)."""
    f = view(state)["focus"].get(backend)
    return f if any(c["id"] == f for c in state.get("configs", [])) else None


def set_focus(state: dict, backend: str, node: str | None) -> None:
    view(state)["focus"][backend] = node


def is_visible(state: dict, node_id: str) -> bool:
    return node_id not in view(state)["hidden"]


def set_visible(state: dict, node_id: str, on: bool) -> None:
    """Show / hide a setup (or a whole backend, by its name). Showing a setup that isn't on the
    cluster's current level moves the cluster to that level, so it actually appears; hiding the
    setup a cluster is centred on steps the cluster out one level."""
    hidden = view(state)["hidden"]
    if on:
        if node_id in hidden:
            hidden.remove(node_id)
        cfg = next((c for c in state.get("configs", []) if c["id"] == node_id), None)
        if cfg is not None:
            if cfg["backend"] in hidden:
                hidden.remove(cfg["backend"])
            if focus_of(state, cfg["backend"]) != parent_id(cfg) and focus_of(state, cfg["backend"]) != cfg["id"]:
                set_focus(state, cfg["backend"], parent_id(cfg))
    else:
        if node_id not in hidden:
            hidden.append(node_id)
        cfg = next((c for c in state.get("configs", []) if c["id"] == node_id), None)
        if cfg is not None and focus_of(state, cfg["backend"]) == node_id:
            set_focus(state, cfg["backend"], parent_id(cfg))


def cluster(state: dict, backend: str) -> tuple[dict | None, list[dict]]:
    """What a backend's cluster shows: (centre setup or None for the backend average, the visible children)."""
    f = focus_of(state, backend)
    centre = next((c for c in state.get("configs", []) if c["id"] == f), None)
    return centre, [c for c in children_of(state, backend, f) if is_visible(state, c["id"])]



# ── accent markers (modules/accent.py) ───────────────────────────────────────

def _accent_markers(path: Path, text: str) -> dict | None:
    try:
        from faily.modules import accent
        return accent.measure_clip(path, text)
    except Exception:                          # noqa: BLE001  (extra information, never a blocker)
        return None


def _space_markers(path: Path, text: str) -> dict | None:
    try:
        from faily.modules import accent_space
        return accent_space.measure_clip(path, text)
    except Exception:                          # noqa: BLE001  (extra information, never a blocker)
        return None


def _id_classify(path: Path) -> list | None:
    try:
        from faily.modules import accent_id
        return accent_id.classify(path)
    except Exception:                          # noqa: BLE001  (the classifier is extra, never a blocker)
        return None


def _id_baseline(paths: list) -> list | None:
    try:
        from faily.modules import accent_id
        return accent_id.baseline(paths) or None
    except Exception:                          # noqa: BLE001
        return None


def _space_baseline(pairs: list) -> list | None:
    try:
        from faily.modules import accent_space
        return accent_space.baseline(pairs) or None
    except Exception:                          # noqa: BLE001
        return None


def _accent_summary(per_clip: list[dict]) -> dict | None:
    if not per_clip:
        return None
    from faily.modules import accent
    return accent.summarize(per_clip)


def _has_lisp(c: dict) -> bool:
    """Measured since the s -> th lisp marker existed (its clips carry the key)."""
    a, sp = c.get("accent_clips") or [], c.get("space_clips") or []
    return bool(a and sp and "lisp" in a[0] and "rw" in a[0] and "sibilant" in sp[0])


def _target_has_lisp(t: dict | None) -> bool:
    t = t or {}
    sp = t.get("space") or []
    return bool("lisp" in (t.get("accent") or {}) and "by_word" in ((t.get("accent") or {}).get("r") or {})
                and sp and "sibilant" in sp[0])


def remeasure_accent(char_name: str, state: dict, on_progress=None) -> int:
    """Fill in what older platters lack, from the clips on disk: per-clip word markers (`accent_clips`), the
    vowel-space profile (`space_clips`) and the recordings' profile in the target. Returns how many
    configurations were updated; saves the state."""
    n = 0
    root = CHARACTERS_DIR / char_name
    if (not (state.get("target") or {}).get("space") or not (state.get("target") or {}).get("accent_id")
            or not _target_has_lisp(state.get("target"))):
        state["target"] = target_metrics(char_name)
        n += 1
    rows = [c for c in state.get("configs", []) if c.get("status") == "done"] + [state.get("base") or {}]
    todo = [c for c in rows if c.get("clips") and not (c.get("accent_clips") and c.get("space_clips") and
                                                         (c.get("id_clips") or c is state.get("base")) and
                                                         _has_lisp(c))]
    for i, c in enumerate(todo):
        if on_progress:
            on_progress(i, len(todo))
        got, spaces, ids = [], [], []
        for clip in c["clips"]:
            if not clip.get("path") or clip["line"] >= len(state["lines"]):
                continue
            text = state["lines"][clip["line"]]["text"]
            a = _accent_markers(root / clip["path"], text)
            if a is not None:
                got.append(a)
            sp = _space_markers(root / clip["path"], text)
            if sp is not None:
                spaces.append(sp)
            pid = None if c.get("id_clips") or c is state.get("base") else _id_classify(root / clip["path"])
            if pid is not None:
                ids.append(pid)
        if got:
            c["accent_clips"] = got
            c["accent"] = _accent_summary(got)
        if spaces:
            c["space_clips"] = spaces
        if ids:
            c["id_clips"] = ids
        n += 1
    if n:
        refit(state)
        save_state(char_name, state)
    return n


def accent_check(cfg: dict, state: dict) -> dict | None:
    """The configuration's accent flags vs the base voice speaking the same marker sentence (None when
    either side wasn't measured — e.g. a platter sampled before the accent check existed)."""
    base = state.get("base") or {}
    if not cfg.get("accent") or not base.get("accent"):
        return None
    from faily.modules import accent
    return accent.compare(cfg["accent"], base["accent"], base.get("label") or "the base voice")



# ── single clips (the qualify screen's SCORES section) ───────────────────────
CLIP_ATTENTION = 50.0              # an inflated clip whose overall is under this comes up for review
ACCENT_DELETE = 85.0               # an inflated clip whose accent score is under this (~15% off) is recommended for deletion


def accent_delete(entry: dict | None) -> float | None:
    """The clip's accent score if it's low enough to recommend deleting the clip, else None."""
    if not entry or not entry.get("inflated") or entry.get("skipped"):
        return None
    sc = (entry.get("accent") or {}).get("score")
    return sc if sc is not None and sc < ACCENT_DELETE else None


def score_clips(char_name: str, clips: list[tuple[str, Path, str, bool]], on_progress=None,
                cancel: list | None = None) -> dict:
    """{key: {"fit", "summary", "issues", "inflated", "accent"}} — each clip measured exactly like a platter
    configuration (measure_clip -> summarize -> fit) against the character's recordings, with the current
    weights. clips: (key, audio, transcript, inflated). Accent (vs the base voice saying the same words) only
    for inflated clips; a recording's accent is the target. One clip is a small sample: melody, pace and
    accent in particular swing more than they do over a platter's lines."""
    from faily.core.paths import TMP_DIR
    from faily.modules import accent

    target = target_metrics(char_name)
    W = current_weights()
    ref = accent.reference_voice()
    out = {}
    for i, (key, path, text, inflated) in enumerate(clips):
        if cancel and cancel[0]:
            break
        if on_progress:
            on_progress(i, len(clips), Path(path).stem)
        try:
            m = measure_clip(Path(path), text)
            flags = clip_flags(m)
            acc = None
            if inflated:
                if ref is None:
                    acc = {"skipped": "the base voice's preview model isn't downloaded"}
                else:
                    acc = accent.check_clip(Path(path), text, ref[0], ref[1], TMP_DIR / "accent_ref") or \
                        {"skipped": "no marker words in this line"}
            entry = {"summary": summarize([m]), "issues": flags, "inflated": inflated, "accent": acc}
            out[key] = refit_clip_score(entry, target, W)
        except Exception as exc:                       # noqa: BLE001
            out[key] = {"skipped": f"couldn't measure: {str(exc)[:160]}"}
    return out


def refit_clip_score(entry: dict, target: dict, weights: dict | None = None) -> dict:
    """(Re)compute one clip's fit from its stored measurements — the summary keeps its spectrum — so a
    remembered score follows the current weights and recordings without measuring the clip again."""
    if entry.get("skipped") or not entry.get("summary"):
        return entry
    acc = entry.get("accent") or {}
    usable = acc.get("score") if not acc.get("skipped") else None
    entry["fit"] = fit(entry["summary"], target, 0 if entry.get("issues") else 1, 1,
                       accent={"score": usable} if usable is not None else None, weights=weights or current_weights())
    entry["target"] = {k: target.get(k) for k in ("pitch", "pitch_range", "wps", "sib", "creak", "cer", "match_ceiling")}
    return entry




# ── the blend: inflation data generated from several configurations ──────────
# state["blend"] = {config id: points}, points in LIGHT steps summing to at most 100. Adding or
# removing a member splits the lights evenly again; set_blend_level moves lights like the score
# weights (only from free ones). The inflation wizard splits every script category across the
# members by these shares (blend_lines).

def blend(state: dict) -> dict[str, int]:
    """The blend's members that still exist and are sampled, with their points."""
    done = {c["id"] for c in state.get("configs", []) if c.get("status") == "done"}
    return {k: int(v) for k, v in (state.get("blend") or {}).items() if k in done}


def _even(ids: list[str]) -> dict[str, int]:
    if not ids:
        return {}
    base, extra = divmod(LIGHTS, len(ids))
    return {k: (base + (1 if i < extra else 0)) * LIGHT for i, k in enumerate(ids)}


def add_to_blend(state: dict, cfg_id: str) -> bool:
    """Add a sampled configuration (re-splitting evenly). False if it isn't one, or is already in."""
    if not any(c["id"] == cfg_id and c.get("status") == "done" for c in state.get("configs", [])):
        return False
    cur = blend(state)
    if cfg_id in cur or len(cur) >= LIGHTS:
        return False
    state["blend"] = _even(list(cur) + [cfg_id])
    return True


def remove_from_blend(state: dict, cfg_id: str) -> None:
    cur = blend(state)
    cur.pop(cfg_id, None)
    state["blend"] = _even(list(cur))


def set_blend_level(state: dict, cfg_id: str, level: int) -> bool:
    """Give one member `level` lights, only from free ones (like the score weights). True if capped."""
    cur = blend(state)
    if cfg_id not in cur:
        return False
    lights = {k: v // LIGHT for k, v in cur.items()}
    free = LIGHTS - sum(lights.values())
    level = max(0, min(LIGHTS, int(level)))
    new = min(level, lights[cfg_id] + free)
    lights[cfg_id] = new
    state["blend"] = {k: v * LIGHT for k, v in lights.items()}
    return new < level


def blend_shares(state: dict) -> list[tuple[dict, float]]:
    """(configuration, share 0-1) for the members with any lights on, in blend order."""
    cur = {k: v for k, v in blend(state).items() if v > 0}
    total = sum(cur.values())
    by_id = {c["id"]: c for c in state.get("configs", [])}
    return [(by_id[k], v / total) for k, v in cur.items()] if total else []


def blend_lines(lines: list, shares: list[float]) -> list[list]:
    """Split script lines across blend members: WITHIN EVERY CATEGORY, each member gets its share
    (largest remainder), so each member covers every category. `lines` have a .category; returns one
    list per member, in the original order."""
    out: list[list] = [[] for _ in shares]
    if not shares:
        return out
    by_cat: dict[str, list] = {}
    for ln in lines:
        by_cat.setdefault(ln.category, []).append(ln)
    for ci, items in enumerate(by_cat.values()):
        n = len(items)
        exact = [s * n for s in shares]
        counts = [int(e) for e in exact]
        m = len(shares)                         # ties rotate by category, so spare lines don't all go to one member
        for i in sorted(range(m), key=lambda i: (-(round(exact[i] - counts[i], 9)), (i - ci) % m))[: n - sum(counts)]:
            counts[i] += 1
        pos = 0
        for i, cnt in enumerate(counts):
            out[i].extend(items[pos:pos + cnt])
            pos += cnt
    order = {id(ln): j for j, ln in enumerate(lines)}
    return [sorted(o, key=lambda ln: order[id(ln)]) for o in out]
