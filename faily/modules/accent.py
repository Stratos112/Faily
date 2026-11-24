"""Accent markers — a deliberately small, model-free check for accent drift in zero-shot clips.

Zero-shot clones sometimes pick up an accent (eg2's Chatterbox clips: a Southern twang plus an
Australian inflection). Piper is fed American (en-us) phonemes, so accented training clips
teach the wrong sound for a phoneme. Accents live mostly in a few vowels and in the r, so this
measures three of them at known words, from the vowel resonances (formants, Praat's Burg
tracker via parselmouth):

  PRICE glide  "I / my / why / buy"   how far F2 rises through the vowel ("ah" -> "ee").
                                      Southern US flattens it to a plain "ah".
  FACE onset   "day / say / they"     how open the vowel starts (F1 early in the vowel).
                                      Australian starts it open, so "day" leans toward "die".
  R colouring  "car / far / here"     how far F3 dips at the end of the word — that dip IS the
                                      American r. Non-rhotic accents (Australian, British) drop it.
  PIN-PEN      "ten / when / then"    F1 of that vowel before n minus F1 of "is / in / it": General
               vs "is / in / it"      American keeps a gap; Southern / Appalachian merges "pen" into "pin".
  MOUTH onset  "how / down / about"   F2 at the start of the vowel: Southern / Appalachian fronts it ("haow").

Words are found with the wav2vec2 aligner auto-qualify already uses; every sample platter adds
MARKER_LINE, which has all of them. The baseline is the same words in the character's own
recordings (same voice, so raw Hz compare fairly), with the base voice as a General American
reference. It only knows these three markers — a rough flag, not an accent classifier.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

MARKER_LINE = ("Why would I buy a new bike today, when they say the car is far from here? "
               "Then again, how about ten, down in town?")

MARKERS = {
    "price": {"label": "PRICE GLIDE", "words": {"I", "MY", "WHY", "BUY", "BY", "HI", "HIGH", "EYE", "LIE", "TIE"},
              "unit": "Hz", "what": "F2 rise through the vowel of “I / my / why / buy”"},
    "face": {"label": "FACE ONSET", "words": {"DAY", "SAY", "THEY", "WAY", "MAY", "PAY", "PLAY", "STAY", "TODAY", "OKAY"},
             "unit": "Hz", "what": "F1 at the start of the vowel in “day / say / they”"},
    "r": {"label": "R COLOURING", "words": {"CAR", "FAR", "HERE", "THERE", "WHERE", "HER", "MORE", "FOR", "YOUR",
                                            "WERE", "SURE", "HEAR", "YEAR", "NEAR", "STAR", "DOOR"},
          "unit": "Hz", "what": "F3 dip at the end of “car / far / here”"},
    "pinpen": {"label": "PIN–PEN", "words": {"TEN", "WHEN", "THEN", "PEN", "MEN", "AGAIN", "SPEND", "SEND", "END", "FRIEND"},
               "kit": {"IS", "IN", "IT", "IF", "BIG", "SIX", "THIS", "WITH"},
               "unit": "Hz", "what": "F1 gap between “ten / when / then” and “is / in / it”"},
    "mouth": {"label": "MOUTH ONSET", "words": {"HOW", "NOW", "DOWN", "ABOUT", "OUT", "TOWN", "HOUSE", "AROUND", "LOUD"},
              "unit": "Hz", "what": "F2 at the start of the vowel in “how / down / about”"},
}
RECORDING_CLIPS = 30                # recordings searched for marker words (baseline)
PAD_BEFORE, PAD_AFTER = 0.06, 0.12  # widen the aligner's character spikes into the word, never past a neighbour


# ── formants ─────────────────────────────────────────────────────────────────

def formant_track(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(times, [[F1, F2, F3], ...]) every 10 ms from Praat's Burg formant tracker (via parselmouth);
    NaN where the frame is unvoiced (no pitch) or a formant is missing. The ceiling follows the voice:
    5500 Hz for a high voice, 5000 for a low one (Praat's usual advice)."""
    import parselmouth

    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    voiced_f0 = f0[f0 > 0]
    ceiling = 5500.0 if (len(voiced_f0) and np.median(voiced_f0) > 165) else 5000.0
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=ceiling)
    t = np.array(pitch.xs())
    F = np.full((len(t), 3), np.nan)
    for i, ti in enumerate(t):
        if f0[i] <= 0:
            continue
        vals = [fm.get_value_at_time(k, ti) for k in (1, 2, 3)]
        if all(v == v and v > 0 for v in vals):                  # v == v: not NaN
            F[i] = vals
    return t, F


# ── one clip ─────────────────────────────────────────────────────────────────

def _words(text: str) -> list[str]:
    from faily.modules.autoqualify import spoken_tokens
    return [re.sub(r"[^A-Z']", "", w.upper()) for w, _ in spoken_tokens(text) if re.sub(r"[^A-Z']", "", w.upper())]


def word_windows(x16: np.ndarray, text: str) -> list[tuple[str, float, float]]:
    """(WORD, start, end) for every word: the aligner's character spikes (which can be a single 20 ms
    frame for a word like "I"), widened by PAD_BEFORE / PAD_AFTER but never into a neighbouring word."""
    from faily.modules import autoqualify as AQ

    words = _words(text)
    if not words:
        return []
    got = AQ.align_words(x16, words)
    if not got:
        return []
    spans = got[0]
    dur = len(x16) / 16000
    out = []
    for k, (wi, s, e, sc) in enumerate(spans):
        if e <= s:
            continue
        prev_e = next((spans[j][2] for j in range(k - 1, -1, -1) if spans[j][2] > spans[j][1]), 0.0)
        next_s = next((spans[j][1] for j in range(k + 1, len(spans)) if spans[j][2] > spans[j][1]), dur)
        out.append((words[wi], max(prev_e, s - PAD_BEFORE), min(next_s, e + PAD_AFTER)))
    return out


def _segment(t: np.ndarray, F: np.ndarray, a: float, b: float) -> np.ndarray:
    """The formant rows inside [a, b] that have all three formants (the voiced vowel-ish core)."""
    m = (t >= a) & (t <= b) & np.all(np.isfinite(F), axis=1)
    return F[m]


def _all_words() -> set[str]:
    return set().union(*(m["words"] | m.get("kit", set()) for m in MARKERS.values()))


def marker_values(t: np.ndarray, F: np.ndarray, windows: list[tuple[str, float, float]]) -> dict[str, list[float]]:
    """Raw values per marker word. pin-pen keeps its two vowel groups apart ("pinpen" = the DRESS-before-n
    F1s, "kit" = the KIT F1s); summarize() turns them into the gap."""
    out: dict[str, list[float]] = {k: [] for k in MARKERS}
    out["kit"] = []
    for word, a, b in windows:
        seg = _segment(t, F, a, b)
        if len(seg) < 4:
            continue
        q = lambda frac: seg[min(len(seg) - 1, int(frac * len(seg)))]
        if word in MARKERS["price"]["words"]:
            out["price"].append(float(np.median(seg[int(0.7 * len(seg)):, 1]) - np.median(seg[: max(1, int(0.3 * len(seg))), 1])))
        if word in MARKERS["face"]["words"]:
            early = seg[int(0.15 * len(seg)): max(int(0.15 * len(seg)) + 1, int(0.4 * len(seg)))]
            out["face"].append(float(np.median(early[:, 0])))
        mid = seg[int(0.25 * len(seg)): max(int(0.25 * len(seg)) + 1, int(0.6 * len(seg)))]
        if word in MARKERS["pinpen"]["words"]:
            out["pinpen"].append(float(np.median(mid[:, 0])))
        if word in MARKERS["pinpen"]["kit"]:
            out["kit"].append(float(np.median(mid[:, 0])))
        if word in MARKERS["mouth"]["words"]:
            onset = seg[int(0.1 * len(seg)): max(int(0.1 * len(seg)) + 1, int(0.35 * len(seg)))]
            out["mouth"].append(float(np.median(onset[:, 1])))
        if word in MARKERS["r"]["words"]:
            head = seg[: max(1, int(0.4 * len(seg))), 2]
            tail = seg[int(0.6 * len(seg)):, 2]
            if len(tail):
                out["r"].append(float(np.median(head) - np.min(tail)))
    return out


def measure_clip(path: Path, text: str) -> dict[str, list[float]]:
    """Marker values found in one clip ({marker: [one value per marker word found]})."""
    import librosa
    import soundfile as sf

    if not set(_words(text)) & _all_words():
        return {k: [] for k in list(MARKERS) + ["kit"]}
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
    windows = word_windows(x16, text)
    if not windows:
        return {k: [] for k in list(MARKERS) + ["kit"]}
    t, F = formant_track(x, sr)
    return marker_values(t, F, windows)


def summarize(per_clip: list[dict[str, list[float]]]) -> dict:
    """{marker: {"value": median, "n": how many words}} over clips."""
    out = {}
    for k in MARKERS:
        vals = [v for d in per_clip for v in d.get(k, [])]
        out[k] = {"value": round(float(np.median(vals)), 1) if vals else None, "n": len(vals)}
    kit = [v for d in per_clip for v in d.get("kit", [])]
    pp = out["pinpen"]
    pp["value"] = round(pp["value"] - float(np.median(kit)), 1) if pp["value"] is not None and kit else None
    pp["n"] = min(pp["n"], len(kit))
    return out


def baseline(clips: list[tuple[Path, str]]) -> dict:
    """The markers in the character's recordings: up to RECORDING_CLIPS clips whose transcripts have
    marker words."""
    use = [(p, t) for p, t in clips if t and set(_words(t)) & _all_words()]
    per = []
    for p, t in use[:RECORDING_CLIPS]:
        try:
            per.append(measure_clip(p, t))
        except Exception:                                              # noqa: BLE001
            continue
    return summarize(per)


# ── comparing ────────────────────────────────────────────────────────────────

# A marker is only compared when the reference clearly shows it (on some lines the base voice's own
# "I" barely glides) and the value is one a real voice can produce (a -500 Hz "glide" is a formant
# tracking slip, not an accent). Without these, ~13% of eg2's F5 clips — a backend that measures clean
# on the platter — were flagged from single-line noise.
MIN_REF = {"price": 100.0, "pinpen": 80.0, "r": 150.0}
PLAUSIBLE = {"price": (-150.0, 1500.0), "face": (250.0, 1200.0), "r": (-150.0, 1600.0),
             "pinpen": (-150.0, 600.0), "mouth": (900.0, 2800.0)}


def compare(acc: dict | None, ref: dict | None, ref_label: str = "the base voice") -> dict:
    """How a configuration's markers differ from a reference (normally the base voice speaking the same
    MARKER_LINE: General American, same words, read the same way). {"flags": [text], "measured": how
    many markers had values on both sides, "rows": {marker: {"value", "ref", "flag"}}}.
    Deliberately no combined score: two American voices (Amy vs Lessac) differ enough on these raw
    values that a closeness score read 43/100 for a clean control — only the thresholded flags mean
    something. Checked on eg2 (4 takes each): Lessac clean, F5 clean, Chatterbox pin-pen merger (+ FACE
    opening at exaggeration 0.3), XTTS flat PRICE + pin-pen."""
    rows, flags, measured = {}, [], 0
    ratio_close = lambda v, r: v / r

    for k in MARKERS:
        v = ((acc or {}).get(k) or {}).get("value")
        r = ((ref or {}).get(k) or {}).get("value")
        row = {"value": v, "ref": r, "flag": None}
        lo, hi = PLAUSIBLE[k]
        if v is not None and not lo <= v <= hi:
            v = None                                       # a tracking slip: treat as not measured
        if r is not None and (not lo <= r <= hi or r < MIN_REF.get(k, -1e9)):
            r = None                                       # the reference doesn't show this marker clearly
        if v is not None and r is not None:
            if k == "price":
                if ratio_close(v, r) < 0.5:
                    row["flag"] = (f"“I / my / why” barely glide ({v:.0f} Hz vs {r:.0f} for {ref_label}) — a flat "
                                   "“ah” (Southern / Appalachian)")
            elif k == "face":
                d = v - r
                if d > 90:
                    row["flag"] = (f"“day / say” start {d:.0f} Hz more open than {ref_label}'s — toward “die” "
                                   "(Australian, or the Southern vowel shift)")
            elif k == "r":
                if ratio_close(v, r) < 0.5:
                    row["flag"] = (f"the r in “car / far / here” is weak ({v:.0f} Hz dip vs {r:.0f} for {ref_label}) "
                                   "— dropped r (Australian / British)")
            elif k == "pinpen":
                if ratio_close(max(v, 1.0), r) < 0.4:
                    row["flag"] = (f"“ten / when” sound like “tin / win” (vowel gap {v:.0f} Hz vs {r:.0f} for "
                                   f"{ref_label}) — the pin–pen merger (Southern / Appalachian)")
            elif k == "mouth":
                d = v - r
                if d > 250:
                    row["flag"] = (f"“how / down” start {d:.0f} Hz further forward than {ref_label}'s — “haow” "
                                   "(Southern / Appalachian)")
            measured += 1
        if row["flag"]:
            flags.append(row["flag"])
        rows[k] = row
    return {"flags": flags, "measured": measured, "rows": rows}


# ── single clips (the qualify screen) ────────────────────────────────────────

def has_markers(text: str) -> bool:
    return bool(set(_words(text)) & _all_words())


def check_clip(path: Path, text: str, ref_onnx: Path, ref_label: str, tmp_dir: Path) -> dict | None:
    """One clip's accent flags vs the base voice saying the same text. None if the text has no marker
    words. A single clip has only a few marker words, so its flags are noisier than a platter's."""
    from faily.modules import piper

    if not has_markers(text):
        return None
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = tmp_dir / f"ref_{abs(hash(text)) % 10**10}.wav"
    if not ref_wav.exists():
        piper.infer(text, ref_onnx, ref_wav)
    mine, ref = summarize([measure_clip(path, text)]), summarize([measure_clip(ref_wav, text)])
    out = compare(mine, ref, ref_label)
    out["score"] = score(mine, ref)["score"]
    out["ref_label"] = ref_label
    out["words"] = sorted(set(_words(text)) & _all_words())
    return out


def reference_voice() -> tuple[Path, str] | None:
    """(preview .onnx, label) of the TRAINING tab's base voice — the General American reference — or None."""
    from faily.modules import piper
    from faily.modules.sample_platter import base_voice_key

    key = base_voice_key()
    if key not in piper.BASE_VOICES or not piper.sample_ready(key):
        return None
    return piper.sample_onnx_path(key), piper.BASE_VOICES[key].get("label", key)


def audit_clips(clips: list[tuple[str, Path, str]], on_progress=None, cancel: list | None = None) -> dict:
    """{key: check_clip result, or {"skipped": why}} for inflated clips, against the TRAINING tab's base
    voice (its preview model, rendered on the CPU). Clips whose script has no marker words are skipped."""
    from faily.core.paths import TMP_DIR

    ref = reference_voice()
    if ref is None:
        return {k: {"skipped": "the base voice's preview model isn't downloaded"} for k, _, _ in clips}
    onnx, label = ref
    tmp = TMP_DIR / "accent_ref"
    out = {}
    for i, (k, path, text) in enumerate(clips):
        if cancel and cancel[0]:
            break
        if on_progress:
            on_progress(i, len(clips), Path(path).stem)
        try:
            r = check_clip(Path(path), text, onnx, label, tmp)
            out[k] = r if r is not None else {"skipped": "no marker words in this line"}
        except Exception as exc:                                       # noqa: BLE001
            out[k] = {"skipped": f"couldn't measure: {str(exc)[:120]}"}
    return out


# ── a 0-100 score for the sample platter's ranking ───────────────────────────
# Per marker, how far the configuration has moved IN THE ACCENT DIRECTION, in units of that
# marker's flag threshold: 0 = like the reference, 1 = exactly at the flag line. Moving the other
# way (more glide, a stronger r, a bigger pin-pen gap…) costs nothing. Up to half-way to the
# threshold is the normal spread between two American voices and scores 100; at the threshold 50;
# 1.5x past it 0. (Lessac vs Amy scores ~93 this way; a plain closeness score gave it 43.)

def _drift(k: str, v: float, r: float) -> float:
    if k == "price":
        return max(0.0, 1 - v / r) / 0.5                    # flag at ratio 0.5
    if k == "face":
        return max(0.0, v - r) / 90.0                       # flag at +90 Hz
    if k == "r":
        return max(0.0, 1 - v / r) / 0.5                    # flag at ratio 0.5
    if k == "pinpen":
        return max(0.0, 1 - max(v, 0.0) / r) / 0.6          # flag at ratio 0.4
    if k == "mouth":
        return max(0.0, v - r) / 250.0                      # flag at +250 Hz
    return 0.0


def score(acc: dict | None, ref: dict | None) -> dict:
    """{"score": 0-100 or None, "markers": {marker: 0-100}} — the mean over the markers both sides have
    (same PLAUSIBLE / MIN_REF guards as compare)."""
    per = {}
    for k in MARKERS:
        v = ((acc or {}).get(k) or {}).get("value")
        r = ((ref or {}).get(k) or {}).get("value")
        lo, hi = PLAUSIBLE[k]
        if v is None or r is None or not lo <= v <= hi or not lo <= r <= hi or r < MIN_REF.get(k, -1e9):
            continue
        d = _drift(k, v, r)
        per[k] = round(max(0.0, min(100.0, 100 * (1 - max(0.0, d - 0.5)))), 1)
    return {"score": round(float(np.mean(list(per.values()))), 1) if per else None, "markers": per}
