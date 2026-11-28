"""Import a recording as reference clips: slice it, review the slices in a hidden
staging character, then add the survivors to a new or existing character.

The staging character (outputs/characters/_stage_<id>/, hidden from every
character list) lets the review reuse all of modules/qualify.py unchanged; nothing
touches a real character until commit_stage().
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from faily.core import characters as C
from faily.modules.slicer import Slice

STAGE_PREFIX = "_stage_"


def purge_old_stages(max_age_hours: float = 24.0) -> None:
    """Remove staging directories abandoned by a closed browser tab."""
    if not C.CHARACTERS_DIR.is_dir():
        return
    cutoff = time.time() - max_age_hours * 3600
    for d in C.CHARACTERS_DIR.glob(f"{STAGE_PREFIX}*"):
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def stage_slices(slices: list[tuple[Path, Slice]], source: Path) -> str:
    """Create a staging character holding `slices` (copied in) as ref clips with empty
    transcripts. Returns its name."""
    purge_old_stages()
    name = f"{STAGE_PREFIX}{uuid.uuid4().hex[:8]}"
    d = C.CHARACTERS_DIR / name
    (d / "refs").mkdir(parents=True)
    clips = []
    for i, (wav, sl) in enumerate(slices, 1):
        dest = d / "refs" / f"ref_{i:03d}.wav"
        shutil.copy2(wav, dest)
        clips.append({
            "file": f"refs/{dest.name}", "transcript": "", "source": "import",
            "from": source.name, "start": round(sl.start, 2), "end": round(sl.end, 2),
        })
    (d / "config.json").write_text(json.dumps({
        "name": name, "created": datetime.now().isoformat(), "ref_clips": clips,
    }, indent=2))
    return name


def stage_inflated(candidates: list, name_hint: str = "", target: str | None = None, review_all: bool = False) -> str:
    """Stage freshly inflated clips (InflatedCandidates) so they can go through the
    same qualification as an import before joining the pool. Their script is the transcript;
    source/category are kept so they are still inflated data after commit_stage(). `target` (the
    character they're for) is recorded so an unfinished review can be resumed after a reload
    (unfinished_reviews)."""
    purge_old_stages()
    name = f"{STAGE_PREFIX}{uuid.uuid4().hex[:8]}"
    d = C.CHARACTERS_DIR / name
    (d / "refs").mkdir(parents=True)
    clips = []
    for i, cand in enumerate(candidates, 1):
        dest = d / "refs" / f"ref_{i:03d}{cand.path.suffix}"
        shutil.copy2(cand.path, dest)
        clips.append({
            "file": f"refs/{dest.name}", "transcript": " ".join(cand.text.split()),
            "source": "inflated", "category": cand.category,
            "backend": getattr(cand, "backend", ""), "batch": getattr(cand, "batch", ""),
        })
    (d / "config.json").write_text(json.dumps({
        "name": name, "created": datetime.now().isoformat(), "ref_clips": clips,
        **({"stage_target": target, "stage_kind": "inflated"} if target else {}),
        **({"review_all": True} if review_all else {}),        # reviewed by hand: show EVERY clip, not just flagged ones
    }, indent=2))
    return name


def unfinished_reviews(target: str) -> list[dict]:
    """Staged inflated clips for `target` whose review was never finished (page reloaded, server
    restarted): [{"stage", "clips", "created"}], newest first. They stay on disk for 24 h after their
    last change (purge_old_stages)."""
    out = []
    for d in C.CHARACTERS_DIR.glob(f"{STAGE_PREFIX}*"):
        try:
            cfg = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            continue
        if cfg.get("stage_target") == target and cfg.get("stage_kind") == "inflated" and cfg.get("ref_clips"):
            out.append({"stage": d.name, "clips": len(cfg["ref_clips"]), "created": cfg.get("created", "")})
    return sorted(out, key=lambda r: r["created"], reverse=True)


def touch_stage(stage: str) -> None:
    """Keep a stage that's being worked on from being purged as abandoned."""
    try:
        os.utime(C.CHARACTERS_DIR / stage)
    except OSError:
        pass


def move_clips(stage: str, keys: list[str]) -> str:
    """Move the staged clips whose file keys are in `keys` into a new staging character and
    return its name. The rest stay in `stage`."""
    purge_old_stages()
    src = C.CHARACTERS_DIR / stage
    cfg = json.loads((src / "config.json").read_text())
    moving = [rc for rc in cfg.get("ref_clips", []) if rc["file"] in set(keys)]
    staying = [rc for rc in cfg.get("ref_clips", []) if rc["file"] not in set(keys)]
    name = f"{STAGE_PREFIX}{uuid.uuid4().hex[:8]}"
    dst = C.CHARACTERS_DIR / name
    (dst / "refs").mkdir(parents=True)
    for rc in moving:
        shutil.move(str(src / rc["file"]), str(dst / rc["file"]))
    (dst / "config.json").write_text(json.dumps({
        "name": name, "created": datetime.now().isoformat(), "ref_clips": moving,
    }, indent=2))
    cfg["ref_clips"] = staying
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    return name


def discard_stage(stage: str) -> None:
    if stage.startswith(STAGE_PREFIX):
        shutil.rmtree(C.CHARACTERS_DIR / stage, ignore_errors=True)


def draft_name() -> str:
    """A name for a character still being put together (ADD CHARACTER dialog). Nothing is
    created yet: the first commit_stage(stage, draft, is_new=True) creates it, and it stays
    hidden (and is purged with the stages if abandoned) until promote_draft()."""
    purge_old_stages()
    return f"{STAGE_PREFIX}new_{uuid.uuid4().hex[:8]}"


def check_character_name(name: str) -> str:
    """The stripped name, or ValueError if it can't be a character folder."""
    name = (name or "").strip()
    if not name:
        raise ValueError("Enter a character name")
    if name.startswith("_") or name in (".", "..") or any(ch in name for ch in '/\\:*?"<>|'):
        raise ValueError(f"“{name}” can't be used as a character name")
    if C.get_character(name) is not None:
        raise FileExistsError(f"A character called “{name}” already exists")
    return name


def promote_draft(draft: str, name: str) -> str:
    """Turn the hidden draft character into the visible character `name`. Returns the name."""
    if not draft.startswith(STAGE_PREFIX) or C.get_character(draft) is None:
        raise FileNotFoundError("That draft has no clips yet")
    name = check_character_name(name)
    (C.CHARACTERS_DIR / draft).rename(C.CHARACTERS_DIR / name)
    cfg = C.get_character(name)
    cfg["name"] = name
    C._cfg(name).write_text(json.dumps(cfg, indent=2))
    return name


def record_review(stage: str, key: str, decision: str | None) -> None:
    """Remember what the review decided for a staged clip ("accepted" / "kept"), in the stage's config, so a
    resumed review doesn't ask again and the end can add just the reviewed clips."""
    p = C.CHARACTERS_DIR / stage / "config.json"
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError):
        return
    review = cfg.setdefault("review", {})
    if decision:
        review[key] = decision
    else:
        review.pop(key, None)
    p.write_text(json.dumps(cfg, indent=2))


def review_all(stage: str) -> bool:
    """The batch was sent to review BY HAND: the review steps through every clip, not only flagged ones."""
    try:
        return bool(json.loads((C.CHARACTERS_DIR / stage / "config.json").read_text()).get("review_all"))
    except (OSError, ValueError):
        return False


def review_decisions(stage: str) -> dict[str, str]:
    try:
        return dict(json.loads((C.CHARACTERS_DIR / stage / "config.json").read_text()).get("review") or {})
    except (OSError, ValueError):
        return {}


def commit_stage(stage: str, target: str, is_new: bool, keys: set[str] | None = None) -> dict:
    """Move the staged clips into character `target` — all of them, or only those whose file key is in
    `keys` (the rest are discarded with the stage).
    New character: its primary reference is the first clip and the rest are ref clips.
    Existing: every clip is added as a ref clip. Returns counts and deletes the stage."""
    from faily.modules.qualify import own_clips

    clips = [c for c in own_clips(stage) if keys is None or c.key in keys]
    # inflated clips staged by stage_inflated() stay inflated (source/category); imports are "import"
    tags = {e["audio"]: (e.get("source") or "import", e.get("category", ""), e.get("backend", ""), e.get("batch", ""))
            for e in C.get_ref_chain(stage) if e["owner"] == stage}
    if not clips:
        discard_stage(stage)
        return {"added": 0, "no_transcript": 0}
    if is_new:
        if C.get_character(target) is not None:
            raise FileExistsError(f"A character called '{target}' already exists")
        first, rest = clips[0], clips[1:]
        C.save_character(target, first.audio, first.transcript)
    else:
        if C.get_character(target) is None:
            raise FileNotFoundError(f"Character '{target}' not found")
        rest = clips
    for c in rest:
        source, category, backend, batch = tags.get(c.audio, ("import", "", "", ""))
        C.add_ref_clip(target, c.audio, c.transcript, source=source, category=category, backend=backend, batch=batch)
    result = {"added": len(clips), "no_transcript": sum(1 for c in clips if not c.transcript.strip())}
    discard_stage(stage)
    return result
