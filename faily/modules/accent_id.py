"""Accent identification — a pretrained classifier's view of a clip.

The vowel profile (accent_space.py) says how closely a voice matches a target voice; it cannot tell
accents apart (Piper's US voices scored no closer to each other than to its British ones). This
asks a model that was trained to: CommonAccent's wav2vec2-XLSR classifier (16 English accents, Jzuluaga/
accent-id-commonaccent_xlsr-en-english, SpeechBrain). On the validation voices (scripts/accent_validation.py
plus the classifier run in CLAUDE.md) the US voices got P(us) 0.62-0.95, every British voice <= 0.26.

It has no Southern / Appalachian class (those land in "us" or drift toward "england"/"australia"), so it
is a cross-check on the broad accent, not a replacement for the vowel profile. A clip is a distribution
over the 16 accents; the score is how far it sits from the target's distribution, clip by clip."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SOURCE = "Jzuluaga/accent-id-commonaccent_xlsr-en-english"
LABELS = ["us", "england", "australia", "indian", "canada", "bermuda", "scotland", "african", "ireland",
          "newzealand", "wales", "malaysia", "philippines", "singapore", "hongkong", "southatlandtic"]
MAX_CLIPS = 40                   # recordings classified for the target
MIN_TOL, MAX_TOL = 0.25, 0.5     # total-variation distance that counts as one tolerance away
MIN_SECONDS = 1.0                # shorter clips are too little to classify


def _load():
    import os

    import torch

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    home = Path("models/accent_id").resolve()
    home.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(home)                    # the model's hparams save its wav2vec2 base to ./wav2vec2_checkpoints (cwd-relative)
    try:
        return _foreign(dev, home)
    finally:
        os.chdir(cwd)


def _foreign(dev: str, home: Path):
    from speechbrain.inference.interfaces import foreign_class

    return foreign_class(source=SOURCE, pymodule_file="custom_interface.py",
                         classname="CustomEncoderWav2vec2Classifier", savedir=str(home),
                         run_opts={"device": dev})


def classify(path) -> list[float] | None:
    """The clip's probability over LABELS, or None when it is too short / unreadable."""
    import librosa
    import soundfile as sf
    import torch

    from faily.core.model_manager import manager

    try:
        x, sr = sf.read(str(path), dtype="float32")
    except Exception:                                    # noqa: BLE001
        return None
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < MIN_SECONDS * sr:
        return None
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    clf = manager.load("accent_id", _load)
    with torch.no_grad():
        prob = clf.classify_batch(torch.from_numpy(x).unsqueeze(0))[0].squeeze()
    prob = torch.softmax(prob, -1) if float(prob.min()) < 0 else prob
    p = prob.float().cpu().numpy()
    return [round(float(v), 4) for v in p / max(float(p.sum()), 1e-9)]


def baseline(paths: list) -> list[list[float]]:
    """The classifier's output for up to MAX_CLIPS of the recordings (evenly spaced) — the target."""
    paths = list(paths)
    if len(paths) > MAX_CLIPS:
        paths = [paths[int(i)] for i in np.linspace(0, len(paths) - 1, MAX_CLIPS)]
    return [p for p in (classify(x) for x in paths) if p is not None]


def _tv(p, q) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def score(clips: list[list[float]], target: list[list[float]]) -> dict | None:
    """{"score", "target": mean distribution, "mean": the clips' mean distribution, "spread": clip-to-clip TV
    scatter, "tol"}: each clip's total-variation distance from the target's mean distribution in units of the
    tolerance (1.5 x the recordings' own scatter, between MIN_TOL and MAX_TOL); within half a tolerance 100,
    one away 50, 1.5 away 0. Per clip, then averaged — takes that each land on a different accent score low
    even when their average looks like the target."""
    if not clips or not target:
        return None
    q = np.mean(np.asarray(target), axis=0)
    own = float(np.mean([_tv(p, q) for p in target]))
    tol = min(MAX_TOL, max(MIN_TOL, 1.5 * own))
    ds = [_tv(p, q) / tol for p in clips]
    sc = [round(max(0.0, min(100.0, 100 * (1 - max(0.0, d - 0.5)))), 1) for d in ds]
    m = np.mean(np.asarray(clips), axis=0)
    return {"score": round(float(np.mean(sc)), 1), "target": [round(float(v), 3) for v in q],
            "mean": [round(float(v), 3) for v in m], "tol": round(tol, 2),
            "spread": round(float(np.mean([_tv(p, m) for p in clips])), 3), "clips": sc}


def top(dist: list[float], n: int = 3) -> list[tuple[str, float]]:
    return [(LABELS[i], float(dist[i])) for i in np.argsort(-np.asarray(dist))[:n]]
