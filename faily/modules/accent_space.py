"""Accent profile — the whole vowel space plus timing, flapping and intonation, per clip.

The five word markers in accent.py rest on one to three words per clip and compare raw Hz between
different voices. This measures what an accent is made of across EVERY clip:

  * every stressed vowel of every word that the dictionary (CMUdict) knows, found as a syllable
    nucleus inside the word's aligned window (accent.word_windows): F1/F2 at its middle, and for
    diphthongs / dynamic vowels the movement through it. Classes are the standard lexical sets
    (FLEECE KIT DRESS TRAP LOT THOUGHT STRUT FOOT GOOSE | FACE PRICE CHOICE GOAT MOUTH | NURSE) plus
    the vowels before a nasal (KIT+n DRESS+n TRAP+n: the pin-pen merger, the "short a" raising).
  * the voice's own size is divided out: each voice's formants are z-scored over its own vowel
    classes (Lobanov), so a small TTS voice and a large recorded one are compared by the SHAPE of
    their vowel space, not by their vocal tract.
  * timing, which needs no formants: rhythm (nPVI of successive vowel lengths), vowel reduction
    (unstressed / stressed length), the flap in "water / city" (gap between the two vowels), and the
    final pitch movement of a statement (uptalk).

Scoring (`score`) is per clip, then averaged, against a TARGET: the recordings where they show a
class often enough, else the base voice saying the same lines. Takes that each drift a different way
score low even if their median sits on the target. 100 = within half a tolerance, 50 = one away.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# class -> (group, kind). kind: mono / diph / rhotic decides which features make its vector.
CLASSES = {
    "FLEECE": ("vowels", "mono"), "KIT": ("vowels", "mono"), "DRESS": ("vowels", "mono"), "TRAP": ("vowels", "mono"),
    "LOT": ("vowels", "mono"), "THOUGHT": ("vowels", "mono"), "STRUT": ("vowels", "mono"),
    "FOOT": ("vowels", "mono"), "GOOSE": ("vowels", "mono"),
    "FACE": ("glides", "diph"), "PRICE": ("glides", "diph"), "CHOICE": ("glides", "diph"),
    "GOAT": ("glides", "diph"), "MOUTH": ("glides", "diph"),
    "NURSE": ("r", "rhotic"),
    "KIT+n": ("nasals", "mono"), "DRESS+n": ("nasals", "mono"), "TRAP+n": ("nasals", "mono"),
}
ARPA = {"IY": "FLEECE", "IH": "KIT", "EH": "DRESS", "AE": "TRAP", "AA": "LOT", "AO": "THOUGHT", "AH": "STRUT",
        "UH": "FOOT", "UW": "GOOSE", "ER": "NURSE", "EY": "FACE", "AY": "PRICE", "OY": "CHOICE", "OW": "GOAT",
        "AW": "MOUTH"}
NASALS = {"N", "M", "NG"}
VOWELS = set(ARPA) | {"AH"}
TIMING = {"rhythm": 6.0, "reduction": 0.15, "flap": 15.0, "contour": 5.0, "sibilant": 450.0}     # tolerance per timing measure
TIMING_GROUP = {"rhythm": "timing", "reduction": "timing", "flap": "consonants", "sibilant": "consonants", "contour": "intonation"}
GROUPS = ["vowels", "glides", "r", "nasals", "timing", "consonants", "intonation"]
LABELS = {"vowels": "VOWELS", "glides": "GLIDES", "r": "R-COLOUR", "nasals": "BEFORE N", "timing": "TIMING",
          "consonants": "S & FLAP", "intonation": "ENDING"}
MIN_TOL = 0.3             # never tighter than this (z units)
TOL_SCATTER = 1.5          # tolerance = this x the target's own token-to-token scatter for the class
TOL = 0.75                 # vowel-space tolerance: RMS distance in z units that counts as one "flag-width" away
MIN_TARGET = 5             # tokens of a class the recordings need before they define it (else the base voice)
MIN_NORM = 3               # tokens a class needs to count in a voice's normalisation
PEAK_PROMINENCE_DB = 1.5
EXTENT_DB = 6.0            # a nucleus spans the frames within this of its peak
VOWEL_MAX_CLIPS = 40       # recordings measured for the target


@lru_cache(maxsize=1)
def _cmu() -> dict:
    import cmudict
    return cmudict.dict()


def pron(word: str) -> list[str] | None:
    p = _cmu().get(word.lower())
    return p[0] if p else None


def _vowel_info(phones: list[str]) -> list[dict]:
    """The word's vowels in order: {"arpa", "stress", "next", "prev"} (neighbouring phones, None at the word edge)."""
    out = []
    for i, ph in enumerate(phones):
        base = re.sub(r"\d", "", ph)
        if base not in VOWELS:
            continue
        out.append({"arpa": base, "stress": int(ph[-1]) if ph[-1].isdigit() else 0, "i": i,
                    "next": re.sub(r"\d", "", phones[i + 1]) if i + 1 < len(phones) else None,
                    "prev": re.sub(r"\d", "", phones[i - 1]) if i else None})
    return out


def class_of(v: dict) -> str | None:
    """Lexical-set class of a stressed vowel in context, or None when it shouldn't be scored (unstressed, a schwa,
    before L / R where the vowel is coloured by the consonant)."""
    if v["stress"] != 1:
        return None
    base, nxt = v["arpa"], v["next"]
    if base == "AH" and v["stress"] == 0:
        return None
    if base != "ER" and nxt in ("L", "R"):
        return None
    cls = ARPA.get(base)
    if cls and nxt in NASALS and cls + "+n" in CLASSES:
        return cls + "+n"
    return cls


# ── one clip ─────────────────────────────────────────────────────────────────

def _analyse(x: np.ndarray, sr: int):
    """(t, F[n,3], f0[n], intensity_dB[n]) every 10 ms (Praat via parselmouth). F is NaN on unvoiced frames."""
    import parselmouth

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    ceiling = 5500.0 if (len(voiced) and np.median(voiced) > 165) else 5000.0
    # one formant track per ceiling, the median of them per frame: a single ceiling often mis-assigns a
    # formant (F1/F2 swaps, a merged F2/F3) on synthetic voices, and different ceilings err differently
    t = np.array(pitch.xs())
    stack = []
    for ceil in (ceiling - 500, ceiling, ceiling + 500):
        fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=ceil)
        Fc = np.full((len(t), 3), np.nan)
        for i, ti in enumerate(t):
            if f0[i] > 0:
                vals = [fm.get_value_at_time(k, ti) for k in (1, 2, 3)]
                if all(v == v and v > 0 for v in vals):
                    Fc[i] = vals
        stack.append(Fc)
    with np.errstate(all="ignore"):
        F = np.nanmedian(np.stack(stack), axis=0)
    inten = snd.to_intensity(minimum_pitch=100, time_step=0.01)
    db = np.interp(t, np.array(inten.xs()), inten.values[0])
    return t, F, f0, db


def _nuclei(t, db, voiced, a: float, b: float, n: int) -> list[tuple[int, int, int]] | None:
    """The word's `n` syllable nuclei as (first, peak, last) frame indices, or None when fewer than n were found."""
    from scipy.signal import find_peaks

    idx = np.where((t >= a) & (t <= b))[0]
    if len(idx) < 5:
        return None
    lo = idx[0]
    I = np.convolve(db[idx], np.ones(3) / 3, mode="same")
    I = np.where(voiced[idx], I, I - 12.0)                           # unvoiced stretches act as dips
    peaks, _ = find_peaks(I, prominence=PEAK_PROMINENCE_DB, distance=4)
    peaks = [p for p in peaks if voiced[lo + p]]
    if len(peaks) < n:
        return None
    if len(peaks) > n:
        keep = sorted(sorted(peaks, key=lambda p: -I[p])[:n])
        peaks = keep
    out = []
    for k, p in enumerate(peaks):
        left_lim = (peaks[k - 1] + p) // 2 if k else 0
        right_lim = (p + peaks[k + 1]) // 2 if k + 1 < len(peaks) else len(I) - 1
        s = p
        while s > left_lim and voiced[lo + s - 1] and I[s - 1] >= I[p] - EXTENT_DB:
            s -= 1
        e = p
        while e < right_lim and voiced[lo + e + 1] and I[e + 1] >= I[p] - EXTENT_DB:
            e += 1
        out.append((lo + s, lo + p, lo + e))
    return out


def measure_clip(path, text: str) -> dict:
    """One clip's raw accent measurements:
    {"tokens": [{"c": class|None, "w": word, "s": stress, "t0", "t1" (s), "f": [F1m,F2m,F3m,F1on,F2on,F1off,F2off]}],
     "rhythm", "reduction", "flap": [gap ms], "sibilant": [s hiss centre Hz], "contour"} — numbers None when the clip doesn't show them."""
    import librosa
    import soundfile as sf

    from faily.modules import accent as A

    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
    out = {"tokens": [], "rhythm": None, "reduction": None, "flap": [], "sibilant": [], "contour": None}
    windows = A.word_windows(x16, text)
    if not windows:
        return out
    out["sibilant"] = [round(v, 1) for v in A.lisp_values(x, sr, windows)]     # s -> th lisp
    t, F, f0, db = _analyse(x, sr)
    voiced = f0 > 0
    seq = []                                                           # every detected nucleus in time order
    for word, a, b in windows:
        ph = pron(word)
        if not ph:
            continue
        vs = _vowel_info(ph)
        if not vs:
            continue
        nuc = _nuclei(t, db, voiced, a, b, len(vs))
        if nuc is None:
            continue
        toks = []
        for v, (s, p, e) in zip(vs, nuc):
            seg = F[s:e + 1]
            seg = seg[np.all(np.isfinite(seg), axis=1)]
            tok = {"c": class_of(v), "w": word, "s": v["stress"], "t0": round(float(t[s]), 3),
                   "t1": round(float(t[e]), 3), "arpa": v["arpa"], "next": v["next"], "prev": v["prev"], "f": None}
            if len(seg) >= 4 and tok["c"]:
                n = len(seg)
                mid = np.median(seg[int(0.35 * n): max(int(0.35 * n) + 1, int(0.65 * n))], axis=0)
                on = np.median(seg[: max(1, int(0.25 * n))], axis=0)
                off = np.median(seg[int(0.75 * n):], axis=0)
                tok["f"] = [float(mid[0]), float(mid[1]), float(mid[2]), float(on[0]), float(on[1]),
                            float(off[0]), float(off[1])]
            toks.append(tok)
        out["tokens"].extend(toks)
        seq.extend(toks)
        # the flap: stressed vowel, T/D, unstressed vowel inside this word
        for k in range(len(vs) - 1):
            a_, b_ = vs[k], vs[k + 1]
            between = [re.sub(r"\d", "", q) for q in ph[a_["i"] + 1: b_["i"]]]
            if a_["stress"] == 1 and b_["stress"] == 0 and between in (["T"], ["D"]):
                out["flap"].append(round(max(0.0, (toks[k + 1]["t0"] - toks[k]["t1"]) * 1000), 1))
    # rhythm: nPVI over successive nuclei lengths (within 150 ms of each other); reduction: unstressed / stressed
    durs = [(s["t0"], s["t1"], s["t1"] - s["t0"], s["s"]) for s in seq if s["t1"] - s["t0"] > 0.02]
    pairs = [(durs[i][2], durs[i + 1][2]) for i in range(len(durs) - 1) if durs[i + 1][0] - durs[i][1] < 0.15]
    if len(pairs) >= 3:
        out["rhythm"] = round(float(100 * np.mean([abs(a - b) / ((a + b) / 2) for a, b in pairs])), 1)
    st = [d[2] for d in durs if d[3] == 1]
    un = [d[2] for d in durs if d[3] == 0]
    if len(st) >= 2 and len(un) >= 2:
        out["reduction"] = round(float(np.median(un) / np.median(st)), 3)
    # the ending of a statement: pitch movement over its last voiced stretch
    if re.search(r"[.!]['\")\]]*\s*$", text.strip()):
        vi = np.where(voiced)[0]
        if len(vi) > 25:
            run = vi[vi >= vi[-1] - 50]                                 # the last half second
            last = f0[run[run.size * 3 // 4:]]
            first = f0[run[: run.size // 2]]
            first, last = first[first > 0], last[last > 0]
            if len(first) >= 5 and len(last) >= 3:
                out["contour"] = round(float(12 * np.log2(np.median(last) / np.median(first))), 2)
    return out


# ── profiles and scoring ─────────────────────────────────────────────────────

def _by_class(clips: list[dict]) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    for c in clips:
        for tk in c.get("tokens", []):
            if tk.get("c") and tk.get("f"):
                out.setdefault(tk["c"], []).append(tk["f"])
    return out


def _norm(by_class: dict, common: list[str]) -> dict | None:
    """Lobanov parameters of one voice: mean / sd of F1, F2, F3 over its own class medians (middle values)."""
    meds = [np.median(np.array(by_class[c])[:, :3], axis=0) for c in common if len(by_class.get(c, ())) >= MIN_NORM]
    if len(meds) < 5:
        return None
    m = np.array(meds)
    return {"mu": m.mean(axis=0).tolist(), "sd": np.maximum(m.std(axis=0), 1.0).tolist()}


def _vec(f: list[float], kind: str, nm: dict) -> np.ndarray:
    mu, sd = nm["mu"], nm["sd"]
    z = lambda i, v: (v - mu[i]) / sd[i]
    if kind == "diph":
        return np.array([z(0, f[3]), z(1, f[4]), z(0, f[5]), z(1, f[6])])
    if kind == "rhotic":
        return np.array([z(0, f[0]), z(1, f[1]), z(2, f[2])])
    return np.array([z(0, f[0]), z(1, f[1]), (f[5] - f[3]) / sd[0], (f[6] - f[4]) / sd[1]])


def _class_vec(tokens: list[list[float]], kind: str, nm: dict) -> np.ndarray:
    return np.median(np.array([_vec(f, kind, nm) for f in tokens]), axis=0)


def _class_scatter(tokens: list[list[float]], kind: str, nm: dict) -> float:
    """How far a voice's own tokens of a class sit from their median (median RMS distance, z units): the
    natural token-to-token wobble of that class in that voice (formant tracking error included)."""
    V = np.array([_vec(f, kind, nm) for f in tokens])
    return float(np.median(np.sqrt(np.mean((V - np.median(V, axis=0)) ** 2, axis=1))))


def _timing_values(clips: list[dict], k: str) -> list[float]:
    return [v for c in clips for v in ((c.get(k) or []) if k in ("flap", "sibilant") else ([c.get(k)] if c.get(k) is not None else []))]


def _timing_target(clips: list[dict]) -> dict:
    """{measure: (median, n, tolerance)} — the tolerance is the voice's own clip-to-clip wobble (1.5 x its robust
    sd), never under the measure's floor in TIMING."""
    out = {}
    for k, floor in TIMING.items():
        vals = _timing_values(clips, k)
        if vals:
            a = np.asarray(vals, dtype=float)
            sd = 1.4826 * float(np.median(np.abs(a - np.median(a))))
            out[k] = (float(np.median(a)), len(vals), max(floor, TOL_SCATTER * sd))
        else:
            out[k] = None
    return out


def targets(recordings: list[dict], base: list[dict] | None) -> dict:
    """What a platter configuration is scored against: per class the recordings' tokens (>= MIN_TARGET) else the
    base voice's, and per timing measure the same. {"classes": {cls: ("recordings"|"base voice", n)}} + the raw clips."""
    rec, bas = _by_class(recordings or []), _by_class(base or [])
    cls = {}
    for c in CLASSES:
        if len(rec.get(c, ())) >= MIN_TARGET:
            cls[c] = ("recordings", len(rec[c]))
        elif len(bas.get(c, ())) >= MIN_NORM:
            cls[c] = ("base voice", len(bas[c]))
    tim_r, tim_b = _timing_target(recordings or []), _timing_target(base or [])
    tim = {}
    for k in TIMING:
        if tim_r.get(k) and tim_r[k][1] >= 3:
            tim[k] = ("recordings", tim_r[k][1], tim_r[k][0], tim_r[k][2])
        elif tim_b.get(k) and tim_b[k][1] >= 2:
            tim[k] = ("base voice", tim_b[k][1], tim_b[k][0], tim_b[k][2])
    return {"classes": cls, "timing": tim, "recordings": recordings or [], "base": base or []}


def _band(d: float) -> float:
    """distance in tolerances -> 0-100: within half a tolerance 100, one away 50, 1.5 away 0."""
    return round(max(0.0, min(100.0, 100 * (1 - max(0.0, d - 0.5)))), 1)


def score(clips: list[dict], tgt: dict) -> dict | None:
    """The configuration's accent score: {"score", "groups": {group: score}, "classes": {cls: score}, "timing":
    {measure: score}, "n": {cls: tokens}, "from": {item: source}} — None without enough data."""
    mine = _by_class(clips)
    rec, bas = _by_class(tgt.get("recordings") or []), _by_class(tgt.get("base") or [])
    common = [c for c in tgt.get("classes", {}) if len(mine.get(c, ())) >= MIN_NORM]
    nm_me = _norm(mine, common)
    nm_rec = _norm(rec, [c for c in common if tgt["classes"][c][0] == "recordings"] or common)
    nm_bas = _norm(bas, [c for c in common if tgt["classes"][c][0] == "base voice"] or common)
    class_scores: dict[str, float] = {}
    if nm_me:
        tvec, ttol = {}, {}
        for c in common:
            src, _n = tgt["classes"][c]
            pool, nm = (rec, nm_rec) if src == "recordings" else (bas, nm_bas)
            if nm and pool.get(c):
                tvec[c] = _class_vec(pool[c], CLASSES[c][1], nm)
                ttol[c] = max(MIN_TOL, TOL_SCATTER * _class_scatter(pool[c], CLASSES[c][1], nm))
        per: dict[str, list[float]] = {}
        for clip in clips:
            for tk in clip.get("tokens", []):
                c = tk.get("c")
                if c in tvec and tk.get("f"):
                    d = float(np.sqrt(np.mean((_vec(tk["f"], CLASSES[c][1], nm_me) - tvec[c]) ** 2))) / ttol[c]
                    per.setdefault(c, []).append(_band(d))
        class_scores = {c: round(float(np.mean(v)), 1) for c, v in per.items()}
    timing_scores: dict[str, float] = {}
    for k in TIMING:
        t = tgt.get("timing", {}).get(k)
        vals = _timing_values(clips, k) if t else []
        if vals:
            timing_scores[k] = round(float(np.mean([_band(abs(v - t[2]) / t[3]) for v in vals])), 1)
    groups: dict[str, float] = {}
    for g in GROUPS:
        vals = [s for c, s in class_scores.items() if CLASSES[c][0] == g] + \
               [s for k, s in timing_scores.items() if TIMING_GROUP[k] == g]
        if vals:
            groups[g] = round(float(np.mean(vals)), 1)
    if not groups:
        return None
    return {"score": round(float(np.mean(list(groups.values()))), 1), "groups": groups, "classes": class_scores,
            "timing": timing_scores, "n": {c: len(mine.get(c, ())) for c in class_scores},
            "from": {**{c: tgt["classes"][c][0] for c in class_scores},
                     **{k: tgt["timing"][k][0] for k in timing_scores}}}


def baseline(clips: list[tuple]) -> list[dict]:
    """Raw measurements of up to VOWEL_MAX_CLIPS of a character's recordings (evenly spaced), the target's data."""
    use = [(p, t) for p, t in clips if t]
    if len(use) > VOWEL_MAX_CLIPS:
        use = [use[int(i)] for i in np.linspace(0, len(use) - 1, VOWEL_MAX_CLIPS)]
    out = []
    for p, t in use:
        try:
            out.append(measure_clip(p, t))
        except Exception:                                               # noqa: BLE001
            continue
    return out
