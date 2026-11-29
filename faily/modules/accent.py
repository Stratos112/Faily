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
  S -> TH LISP "say / see / sun"      where the s's hiss sits (spectral centre, 2-8 kHz): a lisp (th) hisses lower and flatter.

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
               "Then again, how about ten, down in town? Sally sees seven sunny streets.")

# Each marker: explicit "words", plus optional rules — "contains": pieces a word may contain (the
# measurement then uses just that piece's share of the word: "yesterDAY", "tonIGHt", "arOUnd"), and
# "ends": endings (every word ending in r / re has the r after a vowel, which is what R measures).
# Words are matched after accent._words() normalisation: upper case, apostrophes kept (I'M, I'LL).
_W = lambda s: set(s.split())
MARKERS = {
    "price": {"label": "PRICE GLIDE", "unit": "Hz", "what": "F2 rise through the vowel of “I / my / time / night”",
              "words": _W("I I'M I'LL I'D I'VE MY MINE MYSELF BY BUY BYE WHY HI HIGH HIGHER EYE EYES LIE TIE PIE DIE "
                          "TIME TIMES TINY TIDE TYPE NICE NINE KIND FIND FINE FINAL FIVE SIDE SIZE SIGN SIGH BITE BIKE "
                          "PIPE MIND MILE HIDE HIKE ICE IDEA SKY SPY DRY CRY TRY FLY SHY DIET DIAL TIRED TIGER WIDE "
                          "WIFE LIFE LIKE LIKED NIGHT TIMING DECIDE INSIDE OUTSIDE BESIDE ALIVE ARRIVE DRIVE PRICE TWICE "
                          "ADVICE REPLY APPLY SUPPLY DESIGN"),
              "contains": ("IGH",)},                   # night, right, light, might, tonight, bright…
    "face": {"label": "FACE ONSET", "unit": "Hz", "what": "F1 at the start of the vowel in “day / say / they / make”",
             "words": _W("SAY THEY WAY AWAY MAY MAYBE PAY PLAY STAY OKAY GREY GRAY OBEY CAKE MAKE TAKE BAKE LAKE "
                         "LATE DATE GATE WAIT WEIGHT EIGHT GAME SAME NAME CAME FACE PLACE SPACE CASE BASE SAFE GAVE "
                         "SAVE BRAVE WAVE TABLE PAPER BABY LADY CRAZY LAZY GREAT BREAK STEAK RAIN TRAIN PAIN PLAIN "
                         "MAIL SAIL TAIL MADE PAID AFRAID STATE STAGE PAGE CHANGE STRANGE DANGER ACE RACE ATE SALE "
                         "TAPE SHAPE GRAPE ESCAPE MISTAKE AWAKE"),
             "contains": ("DAY",)},                    # day, today, yesterday, Sunday, days, birthday, holiday…
    "r": {"label": "R COLOURING", "unit": "Hz", "what": "F3 dip at the end of “car / far / here / never”",
          "words": _W("WORD WORDS WORK WORLD BIRD HEARD GIRL TURN LEARN FIRST THIRD EARLY HURT SHIRT START PARK "
                      "PART HEART HARD CARD YARD FORM NORTH HORSE COURSE"),
          "ends": ("R", "RE", "RS", "RES")},           # car, her, never, water, after, other, sure, more, care…
    "pinpen": {"label": "PIN–PEN", "unit": "Hz", "what": "F1 gap between “ten / when / went” and “is / in / it”",
               "words": _W("TEN WHEN THEN PEN MEN AGAIN SPEND SEND END FRIEND FRIENDS BEND LEND SENT WENT RENT TENT "
                           "CENT SPENT MEANT TEMPT MEMBER ENTER CENTER CENTRE GENTLE TWENTY PLENTY SEVEN ELEVEN HEAVEN "
                           "DENVER ENGINE ATTEND EXTEND INTEND DEPEND WEEKEND TEMPLE EMPTY HEN DEN"),
               "kit": _W("IS IN IT IF BIG SIX THIS WITH PIN TIN WIN SIT HIT KID BIT FISH MISS KISS SHIP DID HIM "
                         "GIVE LITTLE SISTER DINNER WINTER LIST GIFT PICK QUICK SICK THICK STILL WILL FILL HILL "
                         "INTO VISIT CITY MINUTE")},
    "mouth": {"label": "MOUTH ONSET", "unit": "Hz", "what": "F2 at the start of the vowel in “how / down / about”",
              "words": _W("HOW NOW DOWN TOWN HOUSE LOUD MOUTH SOUTH COUCH CLOUD PROUD ALLOW COW WOW HOUR OUR POWER "
                          "TOWER FLOWER SHOWER TOWEL BROWN CROWN DOUBT COUNT AMOUNT MOUNTAIN OUNCE BOUNCE"),
              "contains": ("OUND", "OUT")},             # found, around, sound, ground, about, without, shout…
    "lisp": {"label": "S → TH LISP", "unit": "Hz", "what": "where the hiss of the s in “say / see / sun / seven” sits "
             "(a lisp, s → th, drops it)",
             "words": _W("SAY SEE SEEN SO SIT SUN SUNNY SUNDAY SEVEN SALLY SEES SIX SAME SOME SOON SIDE SAID SEND "
                         "SENT SIMPLE SINCE SISTER SMALL SMILE SOFT SONG SORRY SOUND SOUTH SPEAK SPEND STAY STILL "
                         "STORY STREET STREETS STRONG SUMMER"),
             "starts": ("S",), "not_starts": ("SH", "SU", "SCH", "SC")},   # sun/sunny/sunday listed; sure/sugar excluded
}
# Where each flag fires (relative to the reference: the base voice saying the same words). Tuned ~20%
# more sensitive than the first version (2026-11-24, at the user's request). The accent score uses the
# same lines: half-way to a flag still scores 100, at the flag 50.
FLAG_AT = {
    "price": 0.6,           # glide below 60% of the reference's
    "face": 75.0,           # vowel starts > 75 Hz more open (F1)
    "r": 0.6,               # r dip below 60% of the reference's
    "pinpen": 0.42,         # "ten" vs "in" gap below 42% of the reference's (0.5 flagged the American controls:
                            # Lessac's gap is 49% of Amy's — two American voices differ that much here)
    "mouth": 200.0,         # vowel starts > 200 Hz further forward (F2)
    "lisp": 0.88,           # the s's hiss centre below 88% of the reference's (a th hisses lower and flatter)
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


def match(word: str, marker: str) -> tuple[float, float] | None:
    """If `word` counts for `marker`, the stretch of it to measure (fractions of the word, by letters) —
    (0, 1) for a listed word or an ending rule, just the piece for a "contains" rule — else None."""
    m = MARKERS[marker]
    if word in m["words"]:
        return 0.0, 1.0
    for piece in m.get("contains", ()):
        if piece in word:
            return _part_of(word, piece)
    if any(word.endswith(e) for e in m.get("ends", ())) and len(word) >= 3 and word[-3] not in "R":
        return 0.0, 1.0
    if (len(word) >= 3 and any(word.startswith(e) for e in m.get("starts", ()))
            and not any(word.startswith(e) for e in m.get("not_starts", ()))):
        return 0.0, 1.0
    return None


def is_marker(word: str, marker: str) -> bool:
    return match(word, marker) is not None


def _part_of(word: str, piece: str) -> tuple[float, float]:
    """Where `piece` sits inside `word`, as a fraction of its letters — the stretch of the word's frames
    that holds it ("YESTERDAY": the last third). (0, 1) when the word IS the piece."""
    i = word.find(piece)
    if i < 0 or word == piece:
        return 0.0, 1.0
    return i / len(word), min(1.0, (i + len(piece)) / len(word))


def _has_markers(words: list[str]) -> bool:
    return any(is_marker(w, k) for w in words for k in MARKERS) or bool(set(words) & MARKERS["pinpen"]["kit"])


def marker_values(t: np.ndarray, F: np.ndarray, windows: list[tuple[str, float, float]]) -> dict[str, list[float]]:
    """Raw values per marker word, each measured on the stretch of the word `match` names. pin-pen keeps its
    two vowel groups apart ("pinpen" = the DRESS-before-n F1s, "kit" = the KIT F1s); summarize() turns them
    into the gap."""
    out: dict[str, list[float]] = {k: [] for k in MARKERS}
    out["kit"] = []
    out["rw"] = []                      # (word, r dip) pairs: the r dip depends on the word (car ~500, here ~900)

    def part(seg, a0, a1):
        lo = int(a0 * len(seg))
        return seg[lo: max(lo + 1, int(np.ceil(a1 * len(seg))))]

    def frac(seg, a, b):
        lo = int(a * len(seg))
        return seg[lo: max(lo + 1, int(b * len(seg)))]

    for word, a, b in windows:
        seg = _segment(t, F, a, b)
        if len(seg) < 4:
            continue
        if (m := match(word, "price")) is not None and len(v := part(seg, *m)) >= 3:
            out["price"].append(float(np.median(v[int(0.7 * len(v)):, 1]) - np.median(v[: max(1, int(0.3 * len(v))), 1])))
        if (m := match(word, "face")) is not None and len(v := part(seg, *m)) >= 3:
            out["face"].append(float(np.median(frac(v, 0.15, 0.4)[:, 0])))
        if match(word, "pinpen") is not None:
            out["pinpen"].append(float(np.median(frac(seg, 0.25, 0.6)[:, 0])))
        if word in MARKERS["pinpen"]["kit"]:
            out["kit"].append(float(np.median(frac(seg, 0.25, 0.6)[:, 0])))
        if (m := match(word, "mouth")) is not None and len(v := part(seg, *m)) >= 3:
            out["mouth"].append(float(np.median(frac(v, 0.1, 0.35)[:, 1])))
        if match(word, "r") is not None:
            head = seg[: max(1, int(0.4 * len(seg))), 2]
            tail = seg[int(0.6 * len(seg)):, 2]
            if len(tail):
                out["r"].append(float(np.median(head) - np.min(tail)))
                out["rw"].append([word, round(float(np.median(head) - np.min(tail)), 1)])
    return out


SIBILANT_BAND = (2000.0, 8000.0)    # same band for every voice: recordings are often band-limited, so nothing above 8 kHz counts


def sibilant_centroid(x: np.ndarray, sr: int, a: float, b: float) -> float | None:
    """Where the s's hiss sits, for a word starting with s: the spectral centre of gravity (Hz, 2-8 kHz) of the
    first run of hissy frames (more energy above 3 kHz than in the voice range below 1.5 kHz, among the loudest hiss) in the word's first
    quarter second. A clean s hisses at ~5.5-7 kHz; a lisp (th) is flatter and lower. None when no hiss is found."""
    lo_i, hi_i = int(max(0.0, a) * sr), int(min(len(x) / sr, a + 0.25) * sr)
    seg = np.asarray(x[lo_i:hi_i], dtype=np.float64)
    n, hop = int(0.02 * sr), int(0.01 * sr)
    if len(seg) < 4 * n:
        return None
    win = np.hanning(n)
    frames = [np.abs(np.fft.rfft(seg[i:i + n] * win)) ** 2 for i in range(0, len(seg) - n, hop)]
    f = np.fft.rfftfreq(n, 1 / sr)
    P = np.array(frames)
    high = P[:, f >= 3000].sum(axis=1)
    low = P[:, (f >= 100) & (f < 1500)].sum(axis=1)
    hf = high / (high + low + 1e-12)                        # hiss against the voice/room rumble below it
    loud = high >= high.max() * 10 ** (-12 / 10)             # the strong frames of the hiss, not its fringes
    hissy = (hf > 0.5) & loud
    best, i = None, 0
    while i < len(hissy):                                   # the first run of >= 3 hissy frames
        if hissy[i]:
            j = i
            while j < len(hissy) and hissy[j]:
                j += 1
            if j - i >= 3:
                best = (i, j)
                break
            i = j
        else:
            i += 1
    if best is None:
        return None
    band = (f >= SIBILANT_BAND[0]) & (f <= min(SIBILANT_BAND[1], 0.95 * sr / 2))
    spec = P[best[0]:best[1]][:, band].mean(axis=0)
    if spec.sum() <= 0:
        return None
    return float((f[band] * spec).sum() / spec.sum())


def lisp_values(x: np.ndarray, sr: int, windows: list[tuple[str, float, float]]) -> list[float]:
    return [v for word, a, _b in windows if match(word, "lisp") is not None
            and (v := sibilant_centroid(x, sr, a, _b)) is not None]


def measure_clip(path: Path, text: str) -> dict[str, list[float]]:
    """Marker values found in one clip ({marker: [one value per marker word found]})."""
    import librosa
    import soundfile as sf

    if not _has_markers(_words(text)):
        return {k: [] for k in list(MARKERS) + ["kit"]}
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
    windows = word_windows(x16, text)
    if not windows:
        return {k: [] for k in list(MARKERS) + ["kit"]}
    t, F = formant_track(x, sr)
    out = marker_values(t, F, windows)
    out["lisp"] = [round(v, 1) for v in lisp_values(x, sr, windows)]
    return out


def _spread(vals: list[float]) -> float | None:
    """Robust spread (1.4826 x the median absolute deviation) of a voice's own values for a marker."""
    if len(vals) < 3:
        return None
    a = np.asarray(vals, dtype=float)
    return round(float(1.4826 * np.median(np.abs(a - np.median(a)))), 1)


def summarize(per_clip: list[dict[str, list[float]]]) -> dict:
    """{marker: {"value": median, "n": how many words}} over clips."""
    out = {}
    for k in MARKERS:
        vals = [v for d in per_clip for v in d.get(k, [])]
        out[k] = {"value": round(float(np.median(vals)), 1) if vals else None, "n": len(vals),
                  "spread": _spread(vals)}
    by_word: dict[str, list[float]] = {}
    for d in per_clip:
        for w, v in d.get("rw", []):
            by_word.setdefault(w, []).append(v)
    out["r"]["by_word"] = {w: round(float(np.median(v)), 1) for w, v in by_word.items()}
    kit = [v for d in per_clip for v in d.get("kit", [])]
    pp = out["pinpen"]
    pp["value"] = round(pp["value"] - float(np.median(kit)), 1) if pp["value"] is not None and kit else None
    pp["n"] = min(pp["n"], len(kit))
    return out


def baseline(clips: list[tuple[Path, str]]) -> dict:
    """The markers in the character's recordings: up to RECORDING_CLIPS clips whose transcripts have
    marker words."""
    use = [(p, t) for p, t in clips if t and _has_markers(_words(t))]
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
MIN_REF = {"price": 100.0, "pinpen": 80.0, "r": 150.0, "lisp": 4000.0}
PLAUSIBLE = {"price": (-150.0, 1500.0), "face": (250.0, 1200.0), "r": (-150.0, 1600.0),
             "pinpen": (-150.0, 600.0), "mouth": (900.0, 2800.0), "lisp": (3000.0, 7800.0)}


def _same_words(acc: dict | None, ref: dict | None) -> tuple[float, float] | None:
    """The r dip depends on the word ("car" ~500 Hz, "here" ~900 for the same clean voice), so two voices'
    medians over different word mixes aren't comparable: when both sides measured some of the SAME words,
    compare only those (median of each side's per-word values). None when they share none."""
    a = ((acc or {}).get("r") or {}).get("by_word") or {}
    b = ((ref or {}).get("r") or {}).get("by_word") or {}
    shared = [w for w in a if w in b]
    if not shared:
        return None
    return float(np.median([a[w] for w in shared])), float(np.median([b[w] for w in shared]))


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
        if k == "r" and (pair := _same_words(acc, ref)):
            v, r = pair                                    # same words on both sides
            row["value"], row["ref"] = v, r
        lo, hi = PLAUSIBLE[k]
        if v is not None and not lo <= v <= hi:
            v = None                                       # a tracking slip: treat as not measured
        if r is not None and (not lo <= r <= hi or r < MIN_REF.get(k, -1e9)):
            r = None                                       # the reference doesn't show this marker clearly
        if v is not None and r is not None:
            if k == "price":
                if ratio_close(v, r) < FLAG_AT["price"]:
                    row["flag"] = (f"“I / my / why” barely glide ({v:.0f} Hz vs {r:.0f} for {ref_label}) — a flat "
                                   "“ah” (Southern / Appalachian)")
            elif k == "face":
                d = v - r
                if d > FLAG_AT["face"]:
                    row["flag"] = (f"“day / say” start {d:.0f} Hz more open than {ref_label}'s — toward “die” "
                                   "(Australian / British, or the Southern vowel shift)")
            elif k == "r":
                if ratio_close(v, r) < FLAG_AT["r"]:
                    row["flag"] = (f"the r in “car / far / here” is weak ({v:.0f} Hz dip vs {r:.0f} for {ref_label}) "
                                   "— dropped r (Australian / British)")
            elif k == "pinpen":
                if ratio_close(max(v, 1.0), r) < FLAG_AT["pinpen"]:
                    row["flag"] = (f"“ten / when” sound like “tin / win” (vowel gap {v:.0f} Hz vs {r:.0f} for "
                                   f"{ref_label}) — the pin–pen merger (Southern / Appalachian)")
            elif k == "lisp":
                if ratio_close(v, r) < FLAG_AT["lisp"]:
                    row["flag"] = (f"the s in “say / see / sun” hisses low ({v:.0f} Hz vs {r:.0f} for {ref_label}) "
                                   "— a lisp, s drifting toward th")
            elif k == "mouth":
                d = v - r
                if d > FLAG_AT["mouth"]:
                    row["flag"] = (f"“how / down” start {d:.0f} Hz further forward than {ref_label}'s — “haow” "
                                   "(Southern / Appalachian)")
            measured += 1
        if row["flag"]:
            flags.append(row["flag"])
        rows[k] = row
    return {"flags": flags, "measured": measured, "rows": rows}


# ── distance from the TARGET voice (the platter's ACCENT score) ───────────────
# The accent part of a platter configuration is how far its clips are from the voice being matched, in ANY
# direction, clip by clip. Scoring each clip and averaging (rather than scoring the median) is what makes a
# configuration whose takes each drift a different way score badly: every take is far from the target, even
# though their median sits on it.

MIN_TARGET_WORDS = 5               # the recordings define a marker only when this many words showed it


def targets(source: dict | None, base: dict | None) -> dict:
    """{marker: {"value", "tol", "from"}}: what each marker is scored against. The character's recordings
    where they show the marker clearly (enough words, a value a voice can make), otherwise the base voice
    (General American) as the fallback. `tol` is how far counts as one flag-width away: the flag distance,
    or the recordings' own spread when that is wider (at most twice the flag distance)."""
    out = {}
    for k in MARKERS:
        lo, hi = PLAUSIBLE[k]
        for label, summ in (("recordings", source), ("base voice", base)):
            e = (summ or {}).get(k) or {}
            v = e.get("value")
            if v is None or not lo <= v <= hi:
                continue
            if label == "recordings" and (e.get("n") or 0) < MIN_TARGET_WORDS:
                continue
            if label == "base voice" and v < MIN_REF.get(k, -1e9):
                continue
            if k in ("price", "r", "pinpen", "lisp"):
                flag = (1 - FLAG_AT[k]) * max(abs(v), MIN_REF[k])
            else:
                flag = FLAG_AT[k]
            # the recordings' own spread widens the tolerance, but only up to twice the flag distance: casual
            # speech scatters these measures so much (a 550 Hz spread on the "I" glide) that an uncapped
            # tolerance would make the marker accept anything
            tol = min(2 * flag, max(flag, (e.get("spread") or 0.0) if label == "recordings" else 0.0))
            out[k] = {"value": v, "tol": round(tol, 1), "from": label}
            break
    return out


def clip_values(raw: dict[str, list[float]], kit_fallback: float | None = None) -> dict[str, float]:
    """One clip's value per marker (median of its words; pin-pen = its ten/when vowel minus its own kit/in vowel,
    or the pooled kit when the clip has none)."""
    out = {}
    for k in MARKERS:
        vals = raw.get(k) or []
        if not vals:
            continue
        v = float(np.median(vals))
        if k == "pinpen":
            kit = raw.get("kit") or []
            ref = float(np.median(kit)) if kit else kit_fallback
            if ref is None:
                continue
            v -= ref
        out[k] = v
    return out


def distance_score(clips: list[dict[str, float]], tgt: dict) -> dict:
    """{"score": 0-100 or None, "markers": {m: score}, "clips": {m: [per-clip scores]}, "targets": tgt}.
    Per clip and marker: within half a flag-width of the target = 100, one = 50, 1.5 = 0 — above or below.
    A marker's score is the mean over the clips that show it; the overall is the mean of the markers."""
    per: dict[str, list[float]] = {}
    for c in clips:
        for k, v in c.items():
            t = tgt.get(k)
            lo, hi = PLAUSIBLE[k]
            if t is None or not lo <= v <= hi:
                continue
            d = abs(v - t["value"]) / t["tol"]
            per.setdefault(k, []).append(round(max(0.0, min(100.0, 100 * (1 - max(0.0, d - 0.5)))), 1))
    marks = {k: round(float(np.mean(v)), 1) for k, v in per.items()}
    return {"score": round(float(np.mean(list(marks.values()))), 1) if marks else None,
            "markers": marks, "clips": per, "targets": tgt}


# ── single clips (the qualify screen) ────────────────────────────────────────

def has_markers(text: str) -> bool:
    return _has_markers(_words(text))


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
    out["words"] = sorted(w for w in set(_words(text)) if any(is_marker(w, k) for k in MARKERS)
                          or w in MARKERS["pinpen"]["kit"])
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
    if k in ("price", "r", "pinpen", "lisp"):                       # flag below a ratio of the reference
        return max(0.0, 1 - max(v, 0.0) / r) / (1 - FLAG_AT[k])
    if k in ("face", "mouth"):                              # flag above a difference from it
        return max(0.0, v - r) / FLAG_AT[k]
    return 0.0


def score(acc: dict | None, ref: dict | None) -> dict:
    """{"score": 0-100 or None, "markers": {marker: 0-100}} — the mean over the markers both sides have
    (same PLAUSIBLE / MIN_REF guards as compare)."""
    per = {}
    for k in MARKERS:
        v = ((acc or {}).get(k) or {}).get("value")
        r = ((ref or {}).get(k) or {}).get("value")
        if k == "r" and (pair := _same_words(acc, ref)):
            v, r = pair
        lo, hi = PLAUSIBLE[k]
        if v is None or r is None or not lo <= v <= hi or not lo <= r <= hi or r < MIN_REF.get(k, -1e9):
            continue
        d = _drift(k, v, r)
        per[k] = round(max(0.0, min(100.0, 100 * (1 - max(0.0, d - 0.5)))), 1)
    return {"score": round(float(np.mean(list(per.values()))), 1) if per else None, "markers": per}
