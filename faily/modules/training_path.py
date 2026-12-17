"""A recommended training path for a character, from how good its CURRENT clips measured.

The sample platter recommends a path from a sampled configuration (`sample_platter.teachers/recipe`).
This does the same from the clips the character already has — recordings and inflated — using the
scores QUALIFY remembered for them (`qualify_cache`, the SCORES check; the same measures as the
platter's, refitted with the current weights). Nothing is measured here, so it is instant; clips
QUALIFY hasn't scored yet are counted and reported, and the advice says how provisional it is.

What it decides:
  * which clips to leave out of the run (inflated clips that score low, drift in accent, or have
    artifacts) — `weak`;
  * who should teach each part of the model (pronunciation / rhythm / timbre): the recordings, the
    kept inflated clips, or the base voice locked — the platter's `teachers()` fed with the mean
    scores of the kept clips, so the rules and numbers are the same as the platter's;
  * the staged plan (`recipe()`): match settings, learning rate, epochs;
  * per inflated backend, which one the clips teach best from, so the next inflation run can lean on it.
"""
from __future__ import annotations

import numpy as np

from faily.core import refs
from faily.modules import qualify_cache as QC
from faily.modules import sample_platter as SP

MIN_SCORED_SHARE = 0.5          # under this share of active clips scored, the advice is provisional
BACKEND_MARGIN = SP.TEACH_MARGIN
PARTS = tuple(SP.FIT_WEIGHTS)


def _cached_target(name: str) -> dict:
    """The recordings' target measures if the platter already computed them (sample_platter/target.json), else {}.
    Never measures: this runs every time the TRAINING tab is drawn."""
    import json
    try:
        return json.loads((SP.platter_dir(name) / "target.json").read_text())
    except (OSError, ValueError):
        return {}


def _scores(name: str, keys: set[str]) -> dict[str, dict]:
    """Remembered, still valid QUALIFY scores for the given clip keys, refitted with the current weights and
    recordings: {key: entry with "fit", "issues", "accent"}."""
    from faily.modules.qualify import own_clips

    clips = {c.key: c for c in own_clips(name) if c.key in keys}
    have, _todo = QC.split(QC.load(name), "scores", clips)
    target = _cached_target(name)
    if not target:
        return {}                                  # nothing to refit the stored measurements against yet
    W = SP.current_weights()
    out = {}
    for k, e in have.items():
        if isinstance(e, dict) and e.get("summary"):
            e = SP.refit_clip_score(dict(e), target, W)
            if e.get("fit"):
                out[k] = e
    return out


def _mean_parts(entries: list[dict]) -> dict:
    out = {}
    for p in PARTS:
        vals = [e["fit"][p] for e in entries if e["fit"].get(p) is not None]
        out[p] = round(float(np.mean(vals)), 1) if vals else None
    return out


def _why_weak(e: dict) -> str | None:
    """Why an inflated clip shouldn't go into the run, or None."""
    acc = (e.get("accent") or {}).get("score") if not (e.get("accent") or {}).get("skipped") else None
    if acc is not None and acc < SP.ACCENT_DELETE:
        return "accent"
    if e.get("issues"):
        return "artifacts"
    ov = (e.get("fit") or {}).get("overall")
    if ov is not None and ov < SP.CLIP_ATTENTION:
        return "low score"
    return None


def advise(name: str, state: dict | None = None) -> dict | None:
    """{"clips", "scored", "provisional", "weak": {key: reason}, "groups", "backends", "teachers", "stages", "notes"}
    — None for a character without clips."""
    rows = [r for r in refs.clip_rows(name) if r["active"]]
    if not rows:
        return None
    scores = _scores(name, {r["key"] for r in rows})
    state = state if state is not None else SP.load_state(name)
    target = _cached_target(name)
    rec_profile = SP.recordings_profile(target, name)
    base = (state or {}).get("base")

    inflated = [r for r in rows if r["origin"] == "inflated"]
    recordings = [r for r in rows if r["origin"] != "inflated"]
    scored = {r["key"] for r in rows if r["key"] in scores}
    weak = {r["key"]: w for r in inflated if r["key"] in scores and (w := _why_weak(scores[r["key"]]))}
    kept = [scores[r["key"]] for r in inflated if r["key"] in scores and r["key"] not in weak]

    def sec(rs):
        return sum(r["seconds"] for r in rs)

    groups = {
        "recordings": {"clips": len(recordings), "scored": sum(r["key"] in scored for r in recordings),
                       "minutes": round(sec(recordings) / 60, 1),
                       "flagged": sum(bool(scores[r["key"]].get("issues")) for r in recordings if r["key"] in scores)},
        "inflated": {"clips": len(inflated), "scored": sum(r["key"] in scored for r in inflated),
                     "minutes": round(sec(inflated) / 60, 1), "weak": len(weak),
                     "weak_minutes": round(sec([r for r in inflated if r["key"] in weak]) / 60, 1),
                     "kept_minutes": round(sec([r for r in inflated if r["key"] not in weak]) / 60, 1),
                     "parts": _mean_parts(kept)},
    }

    # per inflated backend: the same part means, so the next run can lean on the one that teaches best
    backends = {}
    for b in sorted({r["backend"] or "unknown" for r in inflated}):
        mine = [scores[r["key"]] for r in inflated if (r["backend"] or "unknown") == b
                and r["key"] in scores and r["key"] not in weak]
        total = [r for r in inflated if (r["backend"] or "unknown") == b]
        if mine:
            backends[b] = {"clips": len(total), "kept": len(mine), "weak": sum(r["key"] in weak for r in total),
                           "parts": _mean_parts(mine),
                           "overall": round(float(np.mean([e["fit"]["overall"] for e in mine
                                                           if e["fit"].get("overall") is not None] or [0])), 1)}

    cfg = {"fit": groups["inflated"]["parts"]} if kept else {"fit": {}}
    teach = SP.teachers(cfg, base, rec_profile) if kept or base else {}
    stages = SP.recipe(cfg, base, rec_profile, (base or {}).get("label") or "the base voice") if teach else []

    notes: list[str] = []
    share = len(scored) / len(rows)
    provisional = share < MIN_SCORED_SHARE
    if len(scored) < len(rows):
        notes.append(f"{len(rows) - len(scored)} of {len(rows)} active clips have no remembered score yet — run QUALIFY "
                     "(SCORES) to include them." + (" The advice below is provisional until then." if provisional else ""))
    if not kept and inflated:
        notes.append("No scored inflated clip passed the checks, so the plan can't judge them as teachers.")
    if weak:
        by = {}
        for w in weak.values():
            by[w] = by.get(w, 0) + 1
        notes.append(f"Leave out {len(weak)} inflated clip{'s' if len(weak) != 1 else ''} "
                     f"({', '.join(f'{n} {w}' for w, n in sorted(by.items(), key=lambda kv: -kv[1]))}): "
                     "a model learns the habits they share, not their best moments.")
    kept_min = groups["inflated"]["kept_minutes"] + (groups["recordings"]["minutes"] if rec_profile["clear"] else 0)
    if kept_min < 10:
        notes.append(f"Only {kept_min:.1f} min would remain for stage 1 — add or inflate more before training "
                     "(a recognizable voice usually needs 10+ min).")
    if not rec_profile["clear"]:
        notes.append(f"The recordings are mumbly ({rec_profile['cer']:.0f}% character errors): they stay out of the "
                     "pronunciation and rhythm parts and only colour the timbre.")
    elif not rec_profile["enough"]:
        notes.append("The recordings are short: they can colour the timbre but are too little to teach rhythm alone.")
    if len(backends) > 1:
        best = max(backends, key=lambda b: backends[b]["overall"])
        worst = min(backends, key=lambda b: backends[b]["overall"])
        if backends[best]["overall"] - backends[worst]["overall"] >= BACKEND_MARGIN:
            notes.append(f"Of the inflated backends, {best} teaches best ({backends[best]['overall']:.0f}) and {worst} "
                         f"worst ({backends[worst]['overall']:.0f}); lean the next inflation run on {best}.")
    if rec_profile.get("clear") is False and groups["recordings"]["flagged"]:
        notes.append(f"{groups['recordings']['flagged']} recording clips also have artifact flags.")

    return {"clips": len(rows), "scored": len(scored), "provisional": provisional, "weak": weak,
            "groups": groups, "backends": backends, "teachers": teach, "stages": stages, "notes": notes,
            "recordings": rec_profile}


def apply_stage(plan: dict, stage: int = 0) -> dict:
    """Write a stage's MATCH / learning rate / epochs into the settings the TRAINING tab trains with; returns what was set."""
    from faily.core import settings as S

    st = plan["stages"][stage]
    for aspect, choice in st["match"].items():
        S.set_piper_match(aspect, choice)
    S.set_piper_learning_rate(st["lr"])
    S.set_piper_epochs(st["epochs"])
    return {"match": st["match"], "lr": st["lr"], "epochs": st["epochs"]}


def score_missing(name: str, on_progress=None, cancel: list | None = None) -> int:
    """Run QUALIFY's SCORES check on the active clips that have no valid remembered score, and remember the
    results (the same cache QUALIFY uses). Returns how many clips were scored. Slow (~1 s per clip): call from a thread."""
    from faily.modules.qualify import own_clips

    active = {r["key"] for r in refs.clip_rows(name) if r["active"]}
    clips = {c.key: c for c in own_clips(name) if c.key in active and c.transcript.strip()}
    cache = QC.load(name)
    _have, todo = QC.split(cache, "scores", clips)
    if not todo:
        return 0
    work = [(k, clips[k].audio, clips[k].transcript, clips[k].source == "inflated") for k in sorted(todo)]
    got = SP.score_clips(name, work, on_progress, cancel)
    QC.store(cache, "scores", clips, set(got), got)
    QC.save(name, cache)
    return len(got)
