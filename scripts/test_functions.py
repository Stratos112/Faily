"""Function-level test suite: cheap, CPU-only, no model loads, no network, no GPU.

Covers the pure logic and file handling across the project — output layout and migration,
characters (refs, sub-characters, favorites, library import/export), cleanup, settings,
Piper model registry and helpers, the qualify / slicer / edit audio code, inflation sampling,
spoken-form text normalisation, the import staging flow, vc helpers (with the model call
faked), the model manager's eviction logic, rvc DSP helpers, auth middleware, and a
no-stale-references guard. Model-backed behaviour lives in test_zero_shot.py.

Everything runs in a temporary working directory, so the real outputs/, models/ and config/
are never touched.

Regression tests (tagged @regression) guard problems that were found and fixed once. This
suite NEVER fixes anything: when one fails it prints what it protects, what failed, and a
PROPOSED FIX for a person (or Claude) to apply. Add --report FILE to also write that report
as markdown.

  .venv/bin/python scripts/test_functions.py            # all
  .venv/bin/python scripts/test_functions.py -v         # one line per test
  .venv/bin/python scripts/test_functions.py TestPaths TestLibrary
  .venv/bin/python scripts/test_functions.py -k split   # name filter
  .venv/bin/python scripts/test_functions.py --report test_report.md
Exit status is non-zero if anything fails.
"""
import asyncio
import collections
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent

# ── sandbox: modules bind relative paths ("outputs/…", "models/…", "faily/data/…") at import ──
SANDBOX = Path(tempfile.mkdtemp(prefix="faily_functest_"))
os.environ["FAILY_CONFIG_DIR"] = str(SANDBOX / "config")
os.environ.pop("FAILY_PASSWORD", None)
sys.path.insert(0, str(ROOT))
(SANDBOX / "faily").mkdir()
(SANDBOX / "faily" / "data").symlink_to(ROOT / "faily" / "data")      # the script bank is read relative to cwd
os.chdir(SANDBOX)

import logging                                        # noqa: E402
import numpy as np                                    # noqa: E402
import soundfile as sf                                # noqa: E402

import faily                                          # noqa: E402,F401  (sets HF_HOME etc.)
from faily.core import characters as C                # noqa: E402
from faily.core import cleanup as CL                  # noqa: E402
from faily.core import paths as P                     # noqa: E402
from faily.core import piper_models as PM             # noqa: E402
from faily.core import settings as S                  # noqa: E402

logging.getLogger("faily").setLevel(logging.ERROR)     # expected warnings (OOM retry tests) stay out of the output

SR = 16000
OUT = Path("outputs")


# ── helpers ───────────────────────────────────────────────────────────────────

def speechish(seconds: float, sr: int = SR, level: float = 0.3, pauses=(), seed: int = 0) -> np.ndarray:
    """A voiced-sounding signal: a 150 Hz harmonic stack, syllable-rate modulated, over a quiet
    noise floor. `pauses` = [(start_s, end_s)] silences cut into it."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 150 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k for k in range(1, 8))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.5 * t) ** 2
    x = level * sig * env / 2.0 + 0.0005 * rng.standard_normal(len(t))
    for a, b in pauses:
        x[int(a * sr):int(b * sr)] = 0.0005 * rng.standard_normal(max(int(b * sr) - int(a * sr), 0))
    return x.astype("float32")


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")
    return path


def reset_outputs():
    shutil.rmtree(OUT, ignore_errors=True)
    for f in Path(os.environ["FAILY_CONFIG_DIR"]).glob("*"):         # keep the dir: modules hold paths into it
        f.unlink()
    P.ensure_layout()


def make_char(name: str, *, refs: int = 0, seconds: float = 3.0, inflated: int = 0, parent: str | None = None,
              level: float = 0.3) -> dict:
    """A saved character with a primary reference plus `refs` live and `inflated` generated clips."""
    tmp = SANDBOX / "_fixtures"
    base = write_wav(tmp / f"{name}_primary.wav", speechish(seconds, level=level))
    if parent:
        cfg = C.save_sub_character(name, parent, "xtts_v2", 0.7, 1.0)
    else:
        cfg = C.save_character(name, base, f"{name} primary line.")
    for i in range(refs):
        clip = write_wav(tmp / f"{name}_r{i}.wav", speechish(seconds, level=level, seed=i + 1))
        C.add_ref_clip(name, clip, f"{name} live line {i}.")
    for i in range(inflated):
        clip = write_wav(tmp / f"{name}_i{i}.wav", speechish(seconds, level=level, seed=100 + i))
        C.add_ref_clip(name, clip, f"{name} inflated line {i}.", source="inflated", category="neutral")
    return C.get_character(name) or cfg


# ── regression tagging and reporting (read-only: the suite never edits the project) ──

def regression(issue: str, fix: str):
    """Tag a test as guarding a previously fixed problem. `issue` = what broke and why it
    mattered; `fix` = what to do if it breaks again (shown in the report, never applied)."""
    def deco(fn):
        fn._regression = (issue, fix)
        return fn
    return deco


class ReportingResult(unittest.TextTestResult):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.findings: list[tuple[unittest.TestCase, str]] = []

    def _note(self, test, err):
        last = [ln for ln in self._exc_info_to_string(err, test).strip().splitlines() if ln.strip()][-1]
        self.findings.append((test, last.strip()))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._note(test, err)

    def addError(self, test, err):
        super().addError(test, err)
        self._note(test, err)


def _report_text(result) -> str:
    regs, others = [], []
    for test, what in result.findings:
        meta = getattr(getattr(test, test._testMethodName, None), "_regression", None)
        (regs if meta else others).append((test, what, meta))
    if not regs and not others:
        return ""
    out = ["", "=" * 72, "FINDINGS  (nothing was changed — these are proposals for you to act on)", "=" * 72]
    if regs:
        out.append(f"\nREGRESSIONS — {len(regs)} previously fixed problem(s) came back:")
        for test, what, (issue, fix) in regs:
            out += [f"\n  ✗ {test.id().split('.', 1)[-1]}", f"    Protects : {issue}",
                    f"    Failed   : {what}", f"    Proposed : {fix}"]
    if others:
        out.append(f"\nOTHER FAILURES — {len(others)} (no canned proposal; see the traceback above):")
        for test, what, _ in others:
            out += [f"\n  ✗ {test.id().split('.', 1)[-1]}", f"    Failed   : {what}"]
    return "\n".join(out) + "\n"


class ReportingRunner(unittest.TextTestRunner):
    report_path: str | None = None

    def __init__(self, *a, **kw):
        kw.setdefault("resultclass", ReportingResult)
        super().__init__(*a, **kw)

    def run(self, test):
        result = super().run(test)
        text = _report_text(result)
        if text:
            print(text, file=self.stream)
        if self.report_path:
            body = text or "\nAll tests passed — no findings.\n"
            Path(self.report_path).write_text(
                f"# Faily function-test report\n\nRan {result.testsRun} tests.\n```\n{body}\n```\n", encoding="utf-8")
        return result


class Sandboxed(unittest.TestCase):
    def setUp(self):
        reset_outputs()


# ═════════════════════════════════════════════════════════════════════════════
class TestPaths(Sandboxed):
    def test_layout_has_exactly_three_folders(self):
        self.assertEqual(sorted(p.name for p in OUT.iterdir()), ["characters", "foley", "misc"])

    def test_history_dir_saved_character(self):
        make_char("alice")
        self.assertEqual(P.history_dir("alice"), P.CHARACTERS_DIR / "alice" / "history")

    def test_history_dir_unknown_goes_to_misc(self):
        self.assertEqual(P.history_dir("nobody"), P.MISC_DIR)
        self.assertEqual(P.history_dir(None), P.MISC_DIR)

    def test_history_dir_ignores_staging_characters(self):
        d = P.CHARACTERS_DIR / "_stage_x"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        self.assertEqual(P.history_dir("_stage_x"), P.MISC_DIR)

    def test_history_dir_via_reference_owner(self):
        make_char("alice", refs=1)
        ref = P.CHARACTERS_DIR / "alice" / "refs" / "ref_001.wav"
        self.assertEqual(P.history_dir("unsaved name", ref), P.CHARACTERS_DIR / "alice" / "history")
        self.assertEqual(P.history_dir(None, SANDBOX / "elsewhere.wav"), P.MISC_DIR)

    def test_owner_of(self):
        make_char("alice")
        self.assertEqual(P.owner_of(P.CHARACTERS_DIR / "alice" / "ref.wav"), "alice")
        self.assertIsNone(P.owner_of(P.MISC_DIR / "x.wav"))
        self.assertIsNone(P.owner_of(None))

    def test_owner_from_filename_prefers_longest_prefix(self):
        names = ["e-girl", "e-girl-two"]
        self.assertEqual(P._owner_from_filename("e_girl_two_dark_can_001", names), "e-girl-two")
        self.assertEqual(P._owner_from_filename("piper_e-girl_m003_Hello", names), "e-girl")
        self.assertEqual(P._owner_from_filename("speak_e-girl_line", names), "e-girl")
        self.assertIsNone(P._owner_from_filename("random_clip_001", names))

    @regression(
        'Old outputs/vc, tts, sfx, edit, mix folders must fold into characters/foley/misc, and a second run must do nothing.',
        'Review core/paths.migrate_legacy_layout against the failing path.')
    def test_migrate_legacy_layout_and_idempotent(self):
        make_char("e-girl")
        for rel in ["vc/e_girl_dark_can_001.wav", "vc/piper_e-girl_Hello.wav", "vc/other_clip_001.wav",
                    "vc/refs/up.wav", "vc/_import_tmp/a.wav", "tts/t.wav", "sfx/s.wav", "mix/m.wav",
                    "edit/_preview_1.wav", "base_voice_samples/lessac.wav", "_model_try/e-girl_m001.wav",
                    "_experiments/ab/x.onnx"]:
            write_wav(OUT / rel, speechish(0.2)) if rel.endswith(".wav") else (OUT / rel).parent.mkdir(parents=True, exist_ok=True) or (OUT / rel).write_text("x")
        moved = P.migrate_legacy_layout()
        self.assertGreater(moved, 0)
        chars = P.CHARACTERS_DIR / "e-girl"
        self.assertTrue((chars / "history" / "e_girl_dark_can_001.wav").exists())
        self.assertTrue((chars / "history" / "piper_e-girl_Hello.wav").exists())
        self.assertTrue((chars / "model_try" / "e-girl_m001.wav").exists())
        self.assertTrue((P.MISC_DIR / "other_clip_001.wav").exists())
        self.assertTrue((P.UPLOADS_DIR / "up.wav").exists())
        self.assertTrue((P.FOLEY_DIR / "s.wav").exists())
        self.assertTrue((P.MIX_DIR / "m.wav").exists())
        self.assertTrue((P.MISC_DIR / "t.wav").exists())
        self.assertTrue((P.MISC_DIR / "base_voice_samples" / "lessac.wav").exists())
        self.assertTrue((P.MISC_DIR / "_experiments").is_dir())
        self.assertTrue((P.TMP_DIR / "_import_tmp").exists())
        self.assertEqual(sorted(p.name for p in OUT.iterdir()), ["characters", "foley", "misc"])
        self.assertEqual(P.migrate_legacy_layout(), 0)

    @regression(
        'Moving legacy output files must never overwrite a file that is already in the new layout.',
        'Keep the numbering loop in core/paths._move.')
    def test_migrate_never_overwrites(self):
        make_char("alice")
        hist = P.CHARACTERS_DIR / "alice" / "history"
        write_wav(hist / "alice_clip_001.wav", speechish(0.2))
        write_wav(OUT / "vc" / "alice_clip_001.wav", speechish(0.3))
        P.migrate_legacy_layout()
        self.assertEqual(len(list(hist.glob("*.wav"))), 2)


# ═════════════════════════════════════════════════════════════════════════════
class TestCharacters(Sandboxed):
    def test_save_and_get(self):
        cfg = make_char("alice")
        self.assertEqual(cfg["name"], "alice")
        self.assertEqual([c["name"] for c in C.list_characters()], ["alice"])
        self.assertTrue((C.CHARACTERS_DIR / "alice" / cfg["ref_audio"]).exists())
        self.assertIsNone(C.get_character("ghost"))

    def test_list_hides_staging_and_broken(self):
        make_char("alice")
        (C.CHARACTERS_DIR / "_stage_1").mkdir()
        (C.CHARACTERS_DIR / "_stage_1" / "config.json").write_text("{}")
        (C.CHARACTERS_DIR / "broken").mkdir()
        (C.CHARACTERS_DIR / "broken" / "config.json").write_text("not json")
        self.assertEqual([c["name"] for c in C.list_characters()], ["alice"])

    def test_add_ref_clip_numbers_and_tags(self):
        make_char("alice", refs=2, inflated=1)
        cfg = C.get_character("alice")
        self.assertEqual([rc["file"] for rc in cfg["ref_clips"]], ["refs/ref_001.wav", "refs/ref_002.wav", "refs/ref_003.wav"])
        self.assertEqual(cfg["ref_clips"][2]["source"], "inflated")
        with self.assertRaises(FileNotFoundError):
            C.add_ref_clip("ghost", SANDBOX / "x.wav")

    def test_chain_order_and_live_only(self):
        make_char("alice", refs=2, inflated=2)
        chain = C.get_ref_chain("alice")
        self.assertEqual(len(chain), 5)
        self.assertEqual(chain[0]["file_key"], None)             # primary first
        self.assertEqual(len(C.get_ref_chain("alice", live_only=True)), 3)

    def test_exclude_and_include_excluded(self):
        make_char("alice", refs=2)
        C.set_ref_clip_excluded("alice", "refs/ref_001.wav", True)
        self.assertEqual(len(C.get_ref_chain("alice")), 2)
        self.assertEqual(len(C.get_ref_chain("alice", include_excluded=True)), 3)
        C.set_ref_clip_excluded("alice", "refs/ref_001.wav", False)
        self.assertEqual(len(C.get_ref_chain("alice")), 3)

    def test_sub_character_inherits_parent_chain(self):
        make_char("alice", refs=1)
        make_char("alice-angry", parent="alice")
        chain = C.get_ref_chain("alice-angry")
        self.assertEqual(len(chain), 2)
        self.assertTrue(all(e["owner"] == "alice" for e in chain))
        self.assertEqual(C.get_ref_path("alice-angry"), C.get_ref_path("alice"))

    def test_chain_survives_parent_cycle(self):
        make_char("a")
        make_char("b", parent="a")
        cfg = json.loads(C._cfg("a").read_text()); cfg["parent"] = "b"
        C._cfg("a").write_text(json.dumps(cfg))
        self.assertTrue(C.get_ref_chain("a") is not None)         # no infinite loop

    def test_remove_ref_clip_deletes_file(self):
        make_char("alice", refs=1)
        f = C.CHARACTERS_DIR / "alice" / "refs" / "ref_001.wav"
        self.assertTrue(f.exists())
        C.remove_ref_clip("alice", "refs/ref_001.wav")
        self.assertFalse(f.exists())
        self.assertEqual(C.get_character("alice")["ref_clips"], [])

    def test_update_ref_clip_rename_and_transcript(self):
        make_char("alice", refs=1)
        C.update_ref_clip("alice", "refs/ref_001.wav", new_stem="renamed", new_transcript="new words")
        rc = C.get_character("alice")["ref_clips"][0]
        self.assertEqual(rc["file"], "refs/renamed.wav")
        self.assertEqual(rc["transcript"], "new words")
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "refs" / "renamed.wav").exists())

    def test_rename_ref_audio(self):
        make_char("alice")
        new = C.rename_ref_audio("alice", "voice")
        self.assertEqual(new.name, "voice.wav")
        self.assertEqual(C.get_character("alice")["ref_audio"], "voice.wav")
        with self.assertRaises(FileExistsError):
            make_char("bob")
            write_wav(C.CHARACTERS_DIR / "bob" / "taken.wav", speechish(0.2))
            C.rename_ref_audio("bob", "taken")

    def test_metadata_only_touches_safe_fields(self):
        make_char("alice")
        cfg = C.update_character_metadata("alice", {"transcript": "hi", "name": "hacked", "ref_audio": "x", "speed": 1.2})
        self.assertEqual(cfg["transcript"], "hi")
        self.assertEqual(cfg["name"], "alice")
        self.assertNotEqual(cfg["ref_audio"], "x")
        with self.assertRaises(FileNotFoundError):
            C.update_character_metadata("ghost", {})

    def test_favorites_and_clips(self):
        make_char("alice")
        clip = write_wav(SANDBOX / "gen.wav", speechish(0.5))
        C.add_clip_to_favorites("alice", clip)
        C.add_clip_to_character("alice", clip)
        self.assertEqual([p.name for p in C.list_character_favorites("alice")], ["gen.wav"])
        self.assertEqual([p.name for p in C.list_character_clips("alice")], ["gen.wav"])
        new = C.rename_character_file("alice", "favorites", "gen.wav", "best")
        self.assertEqual(new.name, "best.wav")
        with self.assertRaises(FileNotFoundError):
            C.rename_character_file("alice", "favorites", "gen.wav", "x")
        self.assertEqual(C.list_character_favorites("ghost"), [])

    def test_delete_character(self):
        make_char("alice")
        C.delete_character("alice")
        self.assertIsNone(C.get_character("alice"))
        C.delete_character("alice")                                # idempotent

    def test_set_models(self):
        make_char("alice")
        self.assertEqual(C.set_piper_model("alice", "x/model.onnx")["piper_model"], "x/model.onnx")
        self.assertEqual(C.set_rvc_model("alice", "x/m.npz")["rvc_model"], "x/m.npz")

    def test_migrate_legacy_tags(self):
        make_char("alice", refs=2)
        cfg = C.get_character("alice")
        cfg["ref_clips"][0]["source"] = "buffer"
        C._cfg("alice").write_text(json.dumps(cfg))
        self.assertEqual(C.migrate_legacy_tags(), 1)
        self.assertEqual(C.get_character("alice")["ref_clips"][0]["source"], "inflated")
        self.assertEqual(C.migrate_legacy_tags(), 0)

    def test_clip_quality_issues(self):
        natural = speechish(3.0, pauses=[(1.0, 1.4)])              # real speech has pauses to measure the noise floor from
        self.assertEqual(C.clip_quality_issues(write_wav(SANDBOX / "ok.wav", natural)), [])
        self.assertTrue(any("short" in i for i in C.clip_quality_issues(write_wav(SANDBOX / "s.wav", speechish(0.4)))))
        self.assertIn("clipping", C.clip_quality_issues(write_wav(SANDBOX / "c.wav", np.clip(speechish(3.0) * 6, -1, 1))))
        self.assertIn("very quiet", C.clip_quality_issues(write_wav(SANDBOX / "q.wav", speechish(3.0, level=0.004))))
        noisy = speechish(3.0, pauses=[(1.0, 1.4)]) + 0.05 * np.random.default_rng(1).standard_normal(3 * SR).astype("float32")
        self.assertTrue(any("noisy" in i for i in C.clip_quality_issues(write_wav(SANDBOX / "n.wav", noisy))))

    def test_split_long_ref_clip(self):
        make_char("alice")
        x = speechish(24.0, pauses=[(6.0, 6.5), (12.0, 12.6), (18.0, 18.5)])
        long_clip = write_wav(SANDBOX / "long.wav", x)
        C.add_ref_clip("alice", long_clip, "One sentence here. Two sentences there. Three is the charm. And four to finish.",
                       source="inflated", category="neutral")
        n = C.split_long_ref_clip("alice", "refs/ref_001.wav", 6.0)
        self.assertGreaterEqual(n, 2)
        clips = C.get_character("alice")["ref_clips"]
        self.assertEqual(len(clips), n)
        self.assertTrue(all(rc["source"] == "inflated" and rc["transcript"] for rc in clips))
        self.assertTrue(all((C.CHARACTERS_DIR / "alice" / rc["file"]).exists() for rc in clips))

    def test_split_needs_two_sentences(self):
        make_char("alice")
        C.add_ref_clip("alice", write_wav(SANDBOX / "l.wav", speechish(20.0)), "Just one long sentence")
        self.assertEqual(C.split_long_ref_clip("alice", "refs/ref_001.wav", 6.0), 0)
        with self.assertRaises(ValueError):
            C.split_long_ref_clip("alice", "refs/nope.wav", 6.0)


class TestBuildRefAudio(Sandboxed):
    def test_single_clip_returned_directly(self):
        make_char("alice", seconds=4.0)
        with C.build_ref_audio("alice") as (ref, text):
            self.assertEqual(ref, C.get_ref_path("alice"))
            self.assertIn("primary", text)

    def test_concatenates_and_cleans_up_temp(self):
        make_char("alice", refs=3, seconds=4.0)
        with C.build_ref_audio("alice") as (ref, text):
            self.assertTrue(ref.exists())
            self.assertAlmostEqual(sf.info(str(ref)).duration, 16.0, delta=0.2)
            self.assertEqual(len(text.split(" line ")), 4)
            tmp = ref
        self.assertFalse(tmp.exists())

    @regression(
        'Reference audio length must be bounded by default for every backend.',
        'Check DEFAULT_REF_SECONDS handling at the top of core/characters.build_ref_audio.')
    def test_default_cap_bounds_total_duration(self):
        make_char("alice", refs=30, seconds=4.0)                  # 124 s of audio
        with C.build_ref_audio("alice") as (ref, _):
            self.assertLessEqual(sf.info(str(ref)).duration, C.DEFAULT_REF_SECONDS + 0.2)
            self.assertGreater(sf.info(str(ref)).duration, 20)

    def test_explicit_cap_and_f5_cap(self):
        make_char("alice", refs=10, seconds=4.0)
        with C.build_ref_audio("alice", max_duration=C.F5_REF_SECONDS) as (ref, _):
            self.assertLessEqual(sf.info(str(ref)).duration, C.F5_REF_SECONDS + 0.2)

    @regression(
        'The first chain clip (18 s) was always included even over the cap, so F5 got audio longer than the part its transcript described.',
        'In core/characters.build_ref_audio skip clips longer than max_duration; fall back to chain[:1] only if none fit.')
    def test_overlong_clips_are_skipped_not_truncated(self):
        make_char("alice", seconds=18.0)                          # primary is 18 s: over an 11 s cap
        for i in range(3):
            C.add_ref_clip("alice", write_wav(SANDBOX / f"s{i}.wav", speechish(4.0, seed=i)), f"short {i}.")
        with C.build_ref_audio("alice", max_duration=11.0) as (ref, text):
            self.assertLessEqual(sf.info(str(ref)).duration, 11.2)
            self.assertNotIn("primary", text)                     # transcript matches the audio actually used

    @regression(
        'A character whose only usable clip is huge still loaded the whole file.',
        'Keep the single-clip branch in build_ref_audio that reads only max_duration seconds and returns an empty transcript.')
    def test_single_enormous_clip_is_trimmed_and_transcript_dropped(self):
        make_char("alice", seconds=200.0)
        with C.build_ref_audio("alice", max_duration=11.0) as (ref, text):
            self.assertLessEqual(sf.info(str(ref)).duration, 11.2)
            self.assertEqual(text, "")
            tmp = ref
        self.assertFalse(tmp.exists())

    def test_require_transcript_drops_untranscribed(self):
        make_char("alice", refs=1)
        C.add_ref_clip("alice", write_wav(SANDBOX / "n.wav", speechish(2.0)), "")
        with C.build_ref_audio("alice", require_transcript=True, max_duration=0) as (ref, text):
            self.assertNotIn("  ", text)
            self.assertAlmostEqual(sf.info(str(ref)).duration, 6.0, delta=0.2)   # the untranscribed 2 s clip left out

    def test_mixed_sample_rates_are_matched(self):
        make_char("alice")
        C.add_ref_clip("alice", write_wav(SANDBOX / "hi.wav", speechish(2.0, sr=24000, seed=3), sr=24000), "hi.")
        with C.build_ref_audio("alice") as (ref, _):
            info = sf.info(str(ref))
            self.assertEqual(info.samplerate, SR)
            self.assertAlmostEqual(info.duration, 5.0, delta=0.2)

    @regression(
        "The 30 s DEFAULT_REF_SECONDS cap applied to Chatterbox/XTTS too: Chatterbox averages its speaker embedding "
        "over the whole reference, so zero-shot clones from SPEAK got audibly worse.",
        "Keep REF_SECONDS in core/characters.py giving chatterbox/xtts_v2 minutes of reference, and SPEAK / inflation "
        "passing max_duration=ref_seconds(backend).")
    def test_zero_shot_backends_get_more_than_the_default(self):
        for b in ("chatterbox", "xtts_v2"):
            self.assertGreaterEqual(C.ref_seconds(b), 300.0)
        self.assertEqual(C.ref_seconds("freevc"), C.DEFAULT_REF_SECONDS)
        self.assertEqual(C.ref_seconds(None), C.DEFAULT_REF_SECONDS)
        make_char("alice", refs=30, seconds=4.0)                  # 124 s of audio
        with C.build_ref_audio("alice", max_duration=C.ref_seconds("chatterbox")) as (ref, text):
            self.assertAlmostEqual(sf.info(str(ref)).duration, 124.0, delta=0.5)
            self.assertEqual(len(text.split(" line ")), 31)

    def test_edge_silence_is_cut_so_more_clips_fit(self):
        make_char("alice", seconds=4.0)
        quiet = lambda s: np.zeros(int(s * SR), dtype="float32")
        for i in range(3):        # 3 s of speech inside 1.2 s of silence each side: 5.4 s raw, ~3.25 s packed
            C.add_ref_clip("alice", write_wav(SANDBOX / f"p{i}.wav",
                                              np.concatenate([quiet(1.2), speechish(3.0, seed=i), quiet(1.2)])), f"pad {i}.")
        with C.build_ref_audio("alice", max_duration=C.F5_REF_SECONDS) as (ref, text):
            dur = sf.info(str(ref)).duration
            self.assertLessEqual(dur, C.F5_REF_SECONDS + 0.05)
            self.assertEqual(text.count("pad "), 2, text)          # raw lengths would fit only one beside the primary
            self.assertGreater(dur, 10.0)

    def test_single_padded_clip_is_trimmed_not_returned_raw(self):
        make_char("alice", seconds=4.0)
        cfg = C.get_character("alice"); path = C.get_ref_path("alice")
        write_wav(path, np.concatenate([np.zeros(SR * 3, dtype="float32"), speechish(4.0), np.zeros(SR * 3, dtype="float32")]))
        with C.build_ref_audio("alice", max_duration=C.F5_REF_SECONDS) as (ref, text):
            self.assertNotEqual(ref, path)
            self.assertAlmostEqual(sf.info(str(ref)).duration, 4.24, delta=0.05)
            self.assertIn("primary", text)

    def test_no_clips_yields_none(self):
        make_char("alice")
        cfg = C.get_character("alice"); cfg.pop("ref_audio"); C._cfg("alice").write_text(json.dumps(cfg))
        with C.build_ref_audio("alice") as (ref, text):
            self.assertIsNone(ref)
            self.assertEqual(text, "")


# ═════════════════════════════════════════════════════════════════════════════
class TestLibrary(Sandboxed):
    def setUp(self):
        super().setUp()
        self.other = SANDBOX / "other_machine" / "outputs"
        shutil.rmtree(self.other.parent, ignore_errors=True)
        lib = self.other / "characters"
        lib.mkdir(parents=True)
        # build a library elsewhere by pointing the module at it for a moment
        with mock.patch.object(C, "CHARACTERS_DIR", lib):
            make_char("alice", refs=1)
            make_char("alice-angry", parent="alice")
            make_char("bob")
        (lib / "alice" / "models" / "m001").mkdir(parents=True)
        (lib / "alice" / "models" / "m001" / "model.onnx").write_text("x")
        (lib / "alice" / "piper_train").mkdir()
        (lib / "alice" / "piper_train" / "ckpt").write_text("x")
        cfg = json.loads((lib / "alice" / "config.json").read_text())
        cfg["piper_model"] = "C:\\old\\outputs\\characters\\alice\\models\\m001\\model.onnx"
        (lib / "alice" / "config.json").write_text(json.dumps(cfg))

    def test_resolve_accepts_outputs_or_characters_folder(self):
        self.assertEqual(C.resolve_library(self.other), self.other / "characters")
        self.assertEqual(C.resolve_library(self.other / "characters"), self.other / "characters")
        with self.assertRaises(FileNotFoundError):
            C.resolve_library(SANDBOX / "nope")

    def test_scan(self):
        found = {c["name"]: c for c in C.scan_library(self.other)}
        self.assertEqual(sorted(found), ["alice", "alice-angry", "bob"])
        self.assertTrue(found["alice"]["has_model"])
        self.assertEqual(found["alice-angry"]["parent"], "alice")
        self.assertFalse(found["bob"]["here"])
        make_char("bob")
        self.assertTrue({c["name"]: c for c in C.scan_library(self.other)}["bob"]["here"])

    @regression(
        'Imported characters need their parents, and piper_model paths must be rewritten to the new library.',
        'Check core/characters._with_ancestors and _repoint_models.')
    def test_import_brings_ancestors_and_repoints_models(self):
        res = C.import_characters(self.other, ["alice-angry"])
        self.assertEqual(res["imported"], ["alice", "alice-angry"])
        cfg = C.get_character("alice")
        self.assertEqual(cfg["piper_model"], "outputs/characters/alice/models/m001/model.onnx")
        self.assertTrue(Path(cfg["piper_model"]).exists())

    def test_import_skips_existing_unless_overwrite(self):
        make_char("bob")
        self.assertEqual(C.import_characters(self.other, ["bob"]), {"imported": [], "skipped": ["bob"]})
        (C.CHARACTERS_DIR / "bob" / "marker").write_text("x")
        self.assertEqual(C.import_characters(self.other, ["bob"], overwrite=True)["imported"], ["bob"])
        self.assertFalse((C.CHARACTERS_DIR / "bob" / "marker").exists())

    def test_import_can_leave_training_data_behind(self):
        C.import_characters(self.other, ["alice"], include_training=False)
        self.assertFalse((C.CHARACTERS_DIR / "alice" / "piper_train").exists())
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "models").exists())
        shutil.rmtree(C.CHARACTERS_DIR / "alice")
        C.import_characters(self.other, ["alice"])
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "piper_train").exists())

    def test_import_from_self_refused(self):
        with self.assertRaises(ValueError):
            C.import_characters(C.CHARACTERS_DIR, ["x"])

    def test_export_roundtrip(self):
        make_char("carol", refs=1)
        dest = SANDBOX / "backup"
        self.assertEqual(C.export_characters(dest, ["carol"])["exported"], ["carol"])
        self.assertEqual(C.export_characters(dest, ["carol"])["skipped"], ["carol"])
        self.assertTrue((dest / "carol" / "config.json").exists())
        self.assertEqual([c["name"] for c in C.scan_library(dest)], ["carol"])
        with self.assertRaises(ValueError):
            C.export_characters(C.CHARACTERS_DIR, ["carol"])

    def test_repoint_models_variants(self):
        cfg = {"piper_model": "/mnt/x/outputs/characters/old/models/m002/model.onnx", "rvc_model": "weird/path.npz"}
        C._repoint_models(cfg, "old", "new")
        self.assertEqual(cfg["piper_model"], "outputs/characters/new/models/m002/model.onnx")
        self.assertEqual(cfg["rvc_model"], "weird/path.npz")        # no recognisable marker: left alone


# ═════════════════════════════════════════════════════════════════════════════
class TestCleanup(Sandboxed):
    def _populate(self):
        make_char("alice", refs=1)
        d = C.CHARACTERS_DIR / "alice"
        write_wav(d / "history" / "h.wav", speechish(1.0))
        write_wav(d / "favorites" / "f.wav", speechish(1.0))
        write_wav(d / "model_try" / "t.wav", speechish(1.0))
        write_wav(d / "refs_trash" / "x.wav", speechish(1.0))
        write_wav(d / "refs_original" / "o.wav", speechish(1.0))
        (d / "piper_train").mkdir(); (d / "piper_train" / "c").write_bytes(b"x" * 1000)
        for mid in ("m001", "m002"):
            (d / "models" / mid).mkdir(parents=True)
            (d / "models" / mid / "model.onnx").write_bytes(b"x" * 100)
        C.set_piper_model("alice", str(d / "models" / "m002" / "model.onnx"))
        write_wav(P.MISC_DIR / "loose.wav", speechish(1.0))
        write_wav(P.TMP_DIR / "s" / "a.wav", speechish(1.0))
        write_wav(P.FOLEY_DIR / "sfx.wav", speechish(1.0))

    def test_open_library_validation(self):
        with self.assertRaises(FileNotFoundError):
            CL.open_library(SANDBOX / "ghost")
        empty = SANDBOX / "empty"; empty.mkdir()
        with self.assertRaises(ValueError):
            CL.open_library(empty)
        make_char("alice")
        self.assertIsNotNone(CL.open_library(OUT).characters)
        self.assertIsNotNone(CL.open_library(OUT / "characters").characters)
        self.assertIsNone(CL.open_library(OUT / "characters").foley)

    def test_scan_reports_sizes(self):
        self._populate()
        by = {c["key"]: c for c in CL.scan(OUT)}
        self.assertGreater(by["history"]["bytes"], 0)
        self.assertEqual(by["old_models"]["items"], 1)              # m001 only: m002 is active
        self.assertEqual(by["training"]["bytes"], 1000)
        self.assertEqual(by["foley"]["items"], 1)
        self.assertEqual(by["stale"]["items"], 0)

    def test_clean_history_keeps_favorites_and_refs(self):
        self._populate()
        res = CL.clean(OUT, ["history", "model_try", "tmp"])
        d = C.CHARACTERS_DIR / "alice"
        self.assertFalse((d / "history").exists())
        self.assertFalse((d / "model_try").exists())
        self.assertFalse(P.TMP_DIR.exists())
        self.assertTrue((d / "favorites" / "f.wav").exists())
        self.assertTrue((d / "refs" / "ref_001.wav").exists())
        self.assertGreater(res["freed"], 0)

    @regression(
        "Unused saved models must always keep each character's active model.",
        'Check core/cleanup._unused_models matching against config piper_model.')
    def test_unused_models_never_removes_active(self):
        self._populate()
        CL.clean(OUT, ["old_models"])
        d = C.CHARACTERS_DIR / "alice" / "models"
        self.assertTrue((d / "m002").exists())
        self.assertFalse((d / "m001").exists())

    @regression(
        'Cleanup must not delete the workspace of a character that is training right now.',
        'Keep skip_training=True on the training, candidates and old-model finders in core/cleanup.')
    def test_active_training_is_protected(self):
        self._populate()
        from faily.modules import piper
        piper._write_status(C.CHARACTERS_DIR / "alice", state="training")
        CL.clean(OUT, ["training", "old_models"])
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "piper_train").exists())
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "models" / "m001").exists())

    def test_misc_and_foley(self):
        self._populate()
        CL.clean(OUT, ["misc", "foley"])
        self.assertFalse((P.MISC_DIR / "loose.wav").exists())
        self.assertEqual(list(P.FOLEY_DIR.iterdir()), [])

    def test_unknown_keys_do_nothing_and_human(self):
        self._populate()
        self.assertEqual(CL.clean(OUT, ["bogus"]), {"freed": 0, "removed": 0})
        self.assertEqual(CL.human(500), "500 B")
        self.assertEqual(CL.human(2048), "2.0 KB")
        self.assertEqual(CL.human(5 * 2**30), "5.0 GB")


# ═════════════════════════════════════════════════════════════════════════════
class TestSettings(Sandboxed):
    def test_defaults(self):
        self.assertEqual(S.get_piper_epochs(), 10)
        self.assertEqual(S.get_zero_shot_reference(), "all")
        self.assertAlmostEqual(S.get_piper_learning_rate(), 5e-5)

    def test_roundtrip(self):
        S.set_piper_epochs(42); S.set_piper_learning_rate(1e-4); S.set_zero_shot_reference("live")
        S.set_default_base_voice("lessac")
        S.set_piper_match("rhythm", "reference")
        self.assertEqual(S.get_piper_epochs(), 42)
        self.assertAlmostEqual(S.get_piper_learning_rate(), 1e-4)
        self.assertEqual(S.get_zero_shot_reference(), "live")
        self.assertEqual(S.get_default_base_voice(), "lessac")
        self.assertEqual(S.get_piper_match()["rhythm"], "reference")

    def test_corrupt_file_falls_back_to_defaults(self):
        S._SETTINGS_FILE.write_text("{{{")
        self.assertEqual(S.load_settings()["piper_epochs"], 10)

    def test_hf_token(self):
        from faily.core import hf_token as H
        self.assertFalse(H.has_hf_token())
        H.save_hf_token("hf_abc")
        self.assertTrue(H.has_hf_token())
        self.assertEqual(H.get_hf_token(), "hf_abc")
        H.clear_hf_token()
        self.assertIsNone(H.get_hf_token())


# ═════════════════════════════════════════════════════════════════════════════
class TestPiperModels(Sandboxed):
    def _fake_model(self, tag="a"):
        d = SANDBOX / f"train_{tag}"; d.mkdir(exist_ok=True)
        (d / "m.onnx").write_text(tag); (d / "m.onnx.json").write_text("{}")
        (d / "m.ckpt").write_text("ckpt" + tag)
        return d / "m.onnx", d / "m.ckpt"

    @regression(
        'Models saved within the same second listed oldest-first (sorted only by a 1 s timestamp).',
        'Sort by (created, id) descending in core/piper_models.list_models.')
    def test_save_activate_list(self):
        make_char("alice")
        onnx, ckpt = self._fake_model("1")
        m = PM.save_model("alice", onnx=onnx, ckpt=ckpt, meta={"epoch": 10})
        self.assertEqual(m["id"], "m001")
        self.assertTrue(m["active"])
        self.assertEqual(m["name"], "Model 1")
        self.assertIsNotNone(m["ckpt"])
        self.assertEqual(PM.active_model_id("alice"), "m001")
        onnx2, _ = self._fake_model("2")
        m2 = PM.save_model("alice", onnx=onnx2, ckpt=None, meta={"epoch": 20}, activate=False)
        self.assertEqual(m2["id"], "m002")
        self.assertFalse(m2["active"])
        self.assertEqual([x["id"] for x in PM.list_models("alice")], ["m002", "m001"])   # newest first

    def test_training_history_saved_with_model(self):
        make_char("alice")
        hist = {"loss": {"epochs": [2000, 2001, 2002], "gen": [50.0, 48.0, 47.5], "val": [60.0, None, 58.0],
                         "parts": {"loss_mel": [30.0, 29.0, 28.5]}, "trend": ""},
                "checkpoints": [{"epoch": 2001, "pitch": 240.0, "match": 88.0, "pronunciation": 91.0}],
                "reference": {"base": {"pitch": 197.0, "label": "Amy"}, "target": {"pitch": 250.0}},
                "saved_epoch": 2001}
        m = PM.save_model("alice", onnx=self._fake_model("1")[0], ckpt=None, meta={"epoch": 2001}, history=hist)
        self.assertEqual(PM.load_training_history(m), hist)
        self.assertNotIn("checkpoints", m)                               # kept out of meta.json
        m2 = PM.save_model("alice", onnx=self._fake_model("2")[0], ckpt=None, meta={})
        self.assertIsNone(PM.load_training_history(m2))                  # older / imported models: nothing
        old = {"epochs": [1, 2], "gen": [3.0, 2.0], "val": [4.0, 3.0], "trend": "", "saved_epoch": 2}
        (Path(m2["dir"]) / "loss_history.json").write_text(json.dumps(old))   # the short-lived loss-only file
        self.assertEqual(PM.load_training_history(m2)["loss"]["gen"], [3.0, 2.0])
        self.assertEqual(PM.load_training_history(m2)["saved_epoch"], 2)

    def test_set_active_and_missing(self):
        make_char("alice")
        PM.save_model("alice", onnx=self._fake_model("1")[0], ckpt=None, meta={})
        PM.save_model("alice", onnx=self._fake_model("2")[0], ckpt=None, meta={})
        PM.set_active("alice", "m001")
        self.assertEqual(PM.active_model_id("alice"), "m001")
        with self.assertRaises(FileNotFoundError):
            PM.set_active("alice", "m099")

    def test_delete_active_reassigns(self):
        make_char("alice")
        PM.save_model("alice", onnx=self._fake_model("1")[0], ckpt=None, meta={})
        PM.save_model("alice", onnx=self._fake_model("2")[0], ckpt=None, meta={})
        PM.delete_model("alice", "m002")
        self.assertEqual(PM.active_model_id("alice"), "m001")
        PM.delete_model("alice", "m001")
        self.assertIsNone(PM.active_model_id("alice"))
        self.assertEqual(C.get_character("alice")["piper_model"], "")

    def test_replace_keeps_name_and_activity(self):
        make_char("alice")
        PM.save_model("alice", onnx=self._fake_model("1")[0], ckpt=None, meta={"name": "Keeper"})
        new = PM.save_model("alice", onnx=self._fake_model("2")[0], ckpt=None, meta={}, activate=False, replace_id="m001")
        self.assertEqual(new["name"], "Keeper")
        self.assertTrue(new["active"])
        self.assertEqual([m["id"] for m in PM.list_models("alice")], [new["id"]])

    def test_update_meta_and_delete_checkpoint(self):
        make_char("alice")
        onnx, ckpt = self._fake_model("1")
        PM.save_model("alice", onnx=onnx, ckpt=ckpt, meta={})
        PM.update_meta("alice", "m001", name="Renamed", note="x")
        self.assertEqual(PM.get_model("alice", "m001")["name"], "Renamed")
        PM.delete_checkpoint("alice", "m001")
        self.assertIsNone(PM.get_model("alice", "m001")["ckpt"])
        self.assertIsNone(PM.get_model("alice", "m404"))

    def test_failed_save_leaves_nothing_behind(self):
        make_char("alice")
        with self.assertRaises(FileNotFoundError):
            PM.save_model("alice", onnx=SANDBOX / "missing.onnx", ckpt=None, meta={})
        self.assertEqual(PM.list_models("alice"), [])
        self.assertEqual(list(PM.models_root("alice").glob("*")), [])


class TestPiperHelpers(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.modules import piper
        self.piper = piper

    def test_match_aspects_and_frozen_modules(self):
        p = self.piper
        self.assertEqual(set(p.DEFAULT_MATCH), set(p.MATCH_ASPECTS))
        self.assertEqual(set(S._DEFAULTS[f"piper_match_{a}"] for a in p.MATCH_ASPECTS), set(p.DEFAULT_MATCH.values()))
        all_ref = {a: "reference" for a in p.MATCH_ASPECTS}
        self.assertEqual(p.frozen_modules(all_ref), "")
        frozen = p.frozen_modules({**all_ref, "rhythm": "base"}).split(",")
        self.assertEqual(sorted(frozen), sorted(p.MATCH_ASPECTS["rhythm"]["modules"]))
        with self.assertRaises(ValueError):
            p.frozen_modules({a: "base" for a in p.MATCH_ASPECTS})

    @regression(
        'Two concurrent piper.infer() renders of the same out_path must not share a scratch dir '
        '(the first to finish deleted it under the other: FileNotFoundError ..._piper_tmp_preview_epoch_N/s000_0.wav).',
        'Use a per-call tempfile.mkdtemp scratch dir in modules/piper.infer and write out_path via rename.')
    def test_concurrent_infer_same_output(self):
        import threading
        out = SANDBOX / "cands" / "preview_epoch_7.wav"
        gate = threading.Barrier(2)
        first = threading.Event()
        lock = threading.Lock()

        def fake_raw(text, model, take, *a):
            gate.wait(timeout=5)                         # both calls are inside their scratch dirs at once
            with lock:
                late = first.is_set()
                first.set()
            if late:
                time.sleep(0.4)                          # the other render finishes (and cleans up) meanwhile
            sf.write(str(take), speechish(1.0), 22050)  # like the piper CLI: no mkdir of the scratch dir
            return take

        errors = []

        def run():
            try:
                self.piper.infer("Hello there.", SANDBOX / "m.onnx", out)
            except Exception as exc:
                errors.append(exc)

        with mock.patch.object(self.piper, "_infer_raw", side_effect=fake_raw), \
                mock.patch.object(self.piper, "_bad_take", return_value=None):
            ts = [threading.Thread(target=run) for _ in range(2)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(10)
        self.assertEqual(errors, [])
        self.assertTrue(out.exists())
        self.assertEqual([p.name for p in out.parent.iterdir()], [out.name])     # no scratch / .part left

    @regression(
        'Every Piper model trained from Amy had a grainy "bit-crushed" tone: Faily fine-tuned from the old '
        'amy checkpoint (epoch=6679, now 404 upstream), while rhasspy had retrained the voice (MRD + SDP) '
        'and the preview .onnx was already the new, clean one.',
        'BASE_VOICES amy/ryan/hfc_female point at the current checkpoints with "convert": True '
        '(scripts/convert_piper_checkpoint.py), and base_voice_ready/base_voice_paths use ckpt_filename, '
        'not whatever *.ckpt is in the folder.')
    def test_base_voice_current_checkpoint(self):
        p = self.piper
        for key in ("amy", "ryan", "hfc_female"):
            v = p.BASE_VOICES[key]
            self.assertTrue(v.get("convert"), key)
            self.assertTrue(v["ckpt_url"].endswith("/" + v["ckpt_filename"]), key)
        self.assertNotIn("6679", p.BASE_VOICES["amy"]["ckpt_url"])
        with mock.patch.object(p, "PIPER_CKPTS", SANDBOX / "ckpts"):
            d = p.base_voice_dir("amy"); d.mkdir(parents=True)
            (d / "en_US-amy-medium.onnx.json").write_text("{}")
            (d / "epoch=6679-step=1554200.ckpt").write_text("old")       # superseded download
            (d / (p.BASE_VOICES["amy"]["ckpt_filename"] + ".upstream")).write_text("raw")
            self.assertFalse(p.base_voice_ready("amy"))                      # old / unconverted don't count
            (d / p.BASE_VOICES["amy"]["ckpt_filename"]).write_text("new")
            self.assertTrue(p.base_voice_ready("amy"))
            self.assertEqual(p.base_voice_paths("amy")[0].name, p.BASE_VOICES["amy"]["ckpt_filename"])

    def test_convert_lightning2_checkpoint(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("convert_ckpt", ROOT / "scripts" / "convert_piper_checkpoint.py")
        conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
        new = {
            "epoch": 1999, "global_step": 164000, "pytorch-lightning_version": "2.6.6",
            "state_dict": {"model_g.dec.conv_pre.weight": 1, "model_d.discriminators.0.w": 2,
                           "model_mrd.discriminators.0.w": 3},
            "loops": {"fit_loop": {}}, "callbacks": {"x": 1}, "optimizer_states": [{"a": 1}, {"b": 2}],
            "lr_schedulers": [{}, {}], "hparams_name": "kwargs",
            "hyper_parameters": {"hidden_channels": 192, "use_mrd": True, "_instantiator": "lightning.x"},
        }
        self.assertTrue(conv.is_lightning2(new))
        out = conv.convert(new)
        self.assertFalse(conv.is_lightning2(out))
        self.assertEqual(set(out["state_dict"]), {"model_g.dec.conv_pre.weight", "model_d.discriminators.0.w"})
        self.assertEqual((out["optimizer_states"], out["lr_schedulers"]), ([], []))   # keys must exist for Lightning 1.7
        self.assertEqual((out["epoch"], out["global_step"]), (1999, 164000))
        # Lightning 1.7 restarts at epoch 0 unless the fit loop's processed counter is restored too
        self.assertEqual(out["loops"]["fit_loop"]["epoch_progress"]["current"]["processed"], 1999)
        self.assertEqual(out["loops"]["fit_loop"]["epoch_progress"]["current"]["completed"], 1999)
        self.assertNotIn("_instantiator", out["hyper_parameters"])
        self.assertEqual(out["hyper_parameters"]["hidden_channels"], 192)

    def test_training_clips_use_the_active_flag(self):
        chain = [{"source": "", "active": True}, {"source": "inflated", "active": False}, {"source": "import"}]
        kept = self.piper.training_clips(chain)
        self.assertEqual(len(kept), 2)                                  # a clip with no flag counts as active
        self.assertNotIn({"source": "inflated", "active": False}, kept)

    def test_sentences(self):
        self.assertEqual(self.piper._sentences("Hi there. How are you? Fine!\nNext line"),
                         ["Hi there.", "How are you?", "Fine!", "Next line"])
        self.assertEqual(self.piper._sentences("   "), [])

    def test_bad_take_detection(self):
        sr = 22050
        bt = self.piper._bad_take
        good = speechish(2.0, sr=sr)
        self.assertIsNone(bt(good, sr, 30, 1.0))
        self.assertEqual(bt(np.zeros(100, dtype="float32"), sr, 30, 1.0), "empty")
        self.assertIn("runaway", bt(speechish(30.0, sr=sr), sr, 10, 1.0))
        noise = (0.3 * np.random.default_rng(0).standard_normal(sr * 2)).astype("float32")
        self.assertEqual(bt(noise, sr, 40, 1.0), "white-noise burst")
        clipped = np.clip(speechish(2.0, sr=sr) * 20, -1, 1)
        self.assertEqual(bt(clipped.astype("float32"), sr, 40, 1.0), "clipping")

    def test_training_status_roundtrip_and_stale_detection(self):
        make_char("alice")
        d = C.CHARACTERS_DIR / "alice"
        self.assertIsNone(self.piper.read_training_status(d))
        self.piper._write_status(d, state="training", epoch=3)
        st = self.piper.read_training_status(d)
        self.assertEqual((st["state"], st["epoch"]), ("training", 3))
        self.assertEqual(self.piper.training_in_progress(C.CHARACTERS_DIR), "alice")
        # a run recorded by a previous server process is reported as interrupted
        raw = json.loads(self.piper._status_path(d).read_text()); raw["server"] = "old-process"
        self.piper._status_path(d).write_text(json.dumps(raw))
        self.assertEqual(self.piper.read_training_status(d)["state"], "interrupted")
        self.assertIsNone(self.piper.training_in_progress(C.CHARACTERS_DIR))

    def test_request_stop(self):
        make_char("alice")
        d = C.CHARACTERS_DIR / "alice"
        with mock.patch.object(self.piper, "stop_patch_applied", return_value=False):
            self.assertFalse(self.piper.request_stop(d))
        with mock.patch.object(self.piper, "stop_patch_applied", return_value=True):
            self.assertTrue(self.piper.request_stop(d))
        self.assertTrue((d / "piper_train" / "STOP_REQUEST").exists())
        self.assertTrue(self.piper.read_training_status(d)["stopping"])

    def test_list_candidates_sorted_by_epoch(self):
        make_char("alice")
        d = C.CHARACTERS_DIR / "alice"
        for e in (120, 7, 55):
            (d / "piper_candidates").mkdir(exist_ok=True)
            (d / "piper_candidates" / f"epoch_{e:05d}.onnx").write_text("x")
        (d / "piper_candidates" / "notes.txt").write_text("x")
        self.assertEqual([e for e, _ in self.piper.list_candidates(d)], [7, 55, 120])

    def test_read_loss_history_empty(self):
        make_char("alice")
        h = self.piper.read_loss_history(C.CHARACTERS_DIR / "alice")
        self.assertIsInstance(h, dict)


# ═════════════════════════════════════════════════════════════════════════════
class TestQualify(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.modules import qualify
        self.Q = qualify

    def test_normalize_words(self):
        n = self.Q.normalize_words
        self.assertEqual(n("Um, I'm gonna go-to the store."), n("i'm going to go to the store"))
        self.assertEqual(n("Hmm... uh, okay."), ["okay"] if "okay" in n("okay") else n("okay"))
        self.assertEqual(n("It’s 5 p.m."), n("it's 5pm"))

    def test_has_filler(self):
        self.assertTrue(self.Q.has_filler("well, um, yes"))
        self.assertTrue(self.Q.has_filler("mhm"))
        self.assertFalse(self.Q.has_filler("a clean sentence"))

    def test_word_error_rate(self):
        w = self.Q.word_error_rate
        self.assertEqual(w(["a", "b", "c"], ["a", "b", "c"]), 0.0)
        self.assertAlmostEqual(w(["a", "b", "c", "d"], ["a", "x", "c", "d"]), 0.25)
        self.assertEqual(w([], []), 0.0)
        self.assertEqual(w([], ["a"]), 1.0)
        self.assertEqual(w(["a", "b"], []), 1.0)

    def test_count_and_diff_words(self):
        self.assertEqual(self.Q.count_differences("Hello there friend", "hello there, friend"), 0)
        self.assertEqual(self.Q.count_differences("hello there friend", "hello big friend"), 1)
        d = self.Q.diff_words("hello there friend", "hello big new friend")
        self.assertEqual([w for w, _ in d], ["hello", "big", "new", "friend"])
        self.assertEqual(d[0][1], "same")
        self.assertIn(d[1][1], ("added", "changed"))

    def test_process_audio_gain_trim_fade_mute(self):
        x = speechish(2.0)
        y = self.Q.process_audio(x, SR, gain_db=6.0)
        self.assertAlmostEqual(float(np.abs(y).max() / np.abs(x).max()), 2.0, delta=0.05)
        self.assertEqual(len(self.Q.process_audio(x, SR, trim_start=0.5, trim_end=1.5)), SR)
        self.assertTrue(np.abs(self.Q.process_audio(x * 5, SR, gain_db=20)).max() <= 1.0)
        f = self.Q.process_audio(np.ones(SR, dtype="float32"), SR, fade=(0.1, 0.1))
        self.assertLess(f[0], 0.01); self.assertLess(f[-1], 0.01); self.assertAlmostEqual(float(f[SR // 2]), 1.0, places=3)
        m = self.Q.process_audio(np.ones(SR, dtype="float32"), SR, mute=((0.4, 0.6),))
        self.assertLess(abs(float(m[SR // 2])), 0.01)
        self.assertAlmostEqual(float(m[int(0.1 * SR)]), 1.0, places=3)
        self.assertEqual(len(m), SR)                                # muting never shifts timing

    def test_speech_level_tracks_gain(self):
        a = self.Q.speech_rms_db(speechish(3.0, level=0.1), SR)
        b = self.Q.speech_rms_db(speechish(3.0, level=0.2), SR)
        self.assertAlmostEqual(b - a, 6.0, delta=1.0)

    def test_analyze_volume(self):
        ok = write_wav(SANDBOX / "ok.wav", speechish(3.0, level=0.15))
        level = self.Q.speech_rms_db(speechish(3.0, level=0.15), SR)
        self.assertTrue(self.Q.analyze_volume(ok, level)["ok"])
        r = self.Q.analyze_volume(ok, level + 9.0)                  # set is much louder than this clip
        self.assertFalse(r["ok"]); self.assertGreater(r["gain_db"], 0)
        r = self.Q.analyze_volume(ok, level - 9.0)
        self.assertFalse(r["ok"]); self.assertLess(r["gain_db"], 0)
        clipped = write_wav(SANDBOX / "c.wav", np.clip(speechish(3.0) * 8, -1, 1))
        self.assertTrue(any("clipping" in i for i in self.Q.analyze_volume(clipped, -20)["issues"]))

    def test_analyze_trim(self):
        x = np.concatenate([np.zeros(int(1.5 * SR), "float32") + 0.0005, speechish(2.0), np.zeros(int(1.5 * SR), "float32") + 0.0005])
        r = self.Q.analyze_trim(write_wav(SANDBOX / "t.wav", x))
        self.assertFalse(r["ok"])
        self.assertGreater(r["trim_start"], 0.8); self.assertLess(r["trim_end"], 4.5)
        tight = self.Q.analyze_trim(write_wav(SANDBOX / "tight.wav", speechish(2.0)))
        self.assertTrue(tight["ok"])
        self.assertTrue(self.Q.analyze_trim(write_wav(SANDBOX / "tiny.wav", speechish(0.3)))["ok"])

    def test_analyze_transcript_with_fake_asr(self):
        wav = write_wav(SANDBOX / "a.wav", speechish(2.0))
        same = self.Q.analyze_transcript(wav, "the quick brown fox", lambda x, sr: "The quick brown fox.")
        diff = self.Q.analyze_transcript(wav, "the quick brown fox", lambda x, sr: "a slow red dog")
        self.assertTrue(same is None or same.get("ok", True))
        self.assertTrue(diff is not None and not diff.get("ok", False))

    def test_own_clips_skip_inherited(self):
        make_char("alice", refs=1)
        make_char("kid", parent="alice")
        self.assertEqual(len(self.Q.own_clips("alice")), 2)
        self.assertEqual(self.Q.own_clips("kid"), [])

    def test_apply_audio_fix_backs_up_original(self):
        make_char("alice", refs=1)
        clip = self.Q.own_clips("alice")[1]
        before = sf.info(str(clip.audio)).duration
        self.Q.apply_audio_fix("alice", clip, gain_db=-6.0, trim_start=0.5)
        self.assertAlmostEqual(sf.info(str(clip.audio)).duration, before - 0.5, delta=0.01)
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "refs_original" / clip.audio.name).exists())
        self.assertIs(self.Q.apply_audio_fix("alice", clip), clip)            # no-op

    def test_set_transcript_logs_change(self):
        make_char("alice", refs=1)
        clip = self.Q.own_clips("alice")[1]
        self.Q.set_transcript("alice", clip, "  new   words  ")
        self.assertEqual(C.get_character("alice")["ref_clips"][0]["transcript"], "new words")
        log = json.loads((C.CHARACTERS_DIR / "alice" / "refs_original" / "transcript_changes.json").read_text())
        self.assertEqual(log[0]["after"], "new words")
        prim = self.Q.own_clips("alice")[0]
        self.Q.set_transcript("alice", prim, "primary now")
        self.assertEqual(C.get_character("alice")["transcript"], "primary now")

    def test_delete_clip_goes_to_trash_and_primary_is_protected(self):
        make_char("alice", refs=1)
        clips = self.Q.own_clips("alice")
        self.assertFalse(self.Q.delete_clip("alice", clips[0]))
        self.assertTrue(self.Q.delete_clip("alice", clips[1]))
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "refs_trash" / clips[1].audio.name).exists())
        self.assertEqual(C.get_character("alice")["ref_clips"], [])

    def test_delete_inflated_clips(self):
        make_char("alice", refs=1, inflated=3)
        self.assertEqual(self.Q.delete_inflated_clips("alice"), 3)
        self.assertEqual(len(C.get_character("alice")["ref_clips"]), 1)
        self.assertEqual(self.Q.delete_inflated_clips("alice"), 0)


# ═════════════════════════════════════════════════════════════════════════════
class TestSlicerAndEdit(Sandboxed):
    def test_presets(self):
        from faily.modules import slicer
        for target, lo, hi in slicer.PRESETS.values():
            self.assertTrue(lo < target < hi)

    def test_find_slices_respects_bounds(self):
        from faily.modules import slicer
        pauses = [(i * 4.0 + 3.4, i * 4.0 + 4.0) for i in range(6)]
        x = speechish(24.0, pauses=pauses)
        sl = slicer.find_slices(x, SR, target=7.0, min_len=2.5, max_len=12.0)
        self.assertGreaterEqual(len(sl), 2)
        self.assertTrue(all(s.duration <= 12.5 for s in sl))
        self.assertTrue(all(a.end <= b.start + 0.01 for a, b in zip(sl, sl[1:])))
        self.assertEqual(slicer.find_slices(np.zeros(SR, "float32"), SR), [])
        self.assertEqual(slicer.find_slices(speechish(0.05), SR), [])

    def test_unbroken_speech_is_force_cut(self):
        from faily.modules import slicer
        dips = [(i * 0.8 + 0.70, i * 0.8 + 0.80) for i in range(37)]       # word gaps (0.1 s) shorter than a pause
        sl = slicer.find_slices(speechish(30.0, pauses=dips), SR, max_len=12.0)
        self.assertGreaterEqual(len(sl), 3)
        self.assertTrue(all(s.duration <= 12.5 for s in sl))

    @regression(
        'find_slices returned nothing for recordings with under ~10% silence, so Split and Import silently produced no clips.',
        'In modules/slicer.find_slices cap the activity threshold at top-10 dB: min(max(floor+10, top-30), top-10), keeping the digital-silence guard.')
    def test_dense_speech_with_almost_no_silence_still_slices(self):
        from faily.modules import slicer
        sl = slicer.find_slices(speechish(30.0), SR, max_len=12.0)         # flat and continuous: no quiet frames at all
        self.assertGreaterEqual(len(sl), 3)
        self.assertTrue(all(s.duration <= 12.5 for s in sl))

    def test_split_file_writes_16bit_mono(self):
        from faily.modules import slicer
        src = write_wav(SANDBOX / "long.wav", speechish(20.0, pauses=[(5.0, 5.7), (9.5, 10.3), (14.0, 14.8), (18.0, 19.0)]))
        out = slicer.split_file(src, SANDBOX / "slices", "medium")
        self.assertGreaterEqual(len(out), 2)
        for wav, sl in out:
            info = sf.info(str(wav))
            self.assertEqual((info.channels, info.subtype), (1, "PCM_16"))
            self.assertAlmostEqual(info.duration, sl.duration, delta=0.1)

    def test_audio_info_and_ensure_stereo(self):
        from faily.modules import edit
        p = write_wav(SANDBOX / "m.wav", speechish(1.0))
        self.assertEqual(edit.audio_info(p)["channels"], 1)
        edit.ensure_stereo(p)
        self.assertEqual(edit.audio_info(p)["channels"], 2)
        edit.ensure_stereo(p)                                        # no-op when already stereo
        self.assertEqual(edit.audio_info(p)["channels"], 2)

    def test_find_silence_splits(self):
        from faily.modules import edit
        x = speechish(12.0, pauses=[(4.0, 4.5), (8.0, 8.5)])
        cuts = edit.find_silence_splits(x, SR, 2)
        self.assertEqual(len(cuts), 2)
        self.assertTrue(4.0 * SR <= cuts[0] <= 4.5 * SR and 8.0 * SR <= cuts[1] <= 8.5 * SR)
        self.assertEqual(edit.find_silence_splits(speechish(12.0), SR, 2), [])      # no gaps: no cuts
        self.assertEqual(edit.find_silence_splits(x, SR, 0), [])

    def test_apply_edits(self):
        from faily.modules import edit
        src = write_wav(SANDBOX / "src.wav", speechish(3.0))
        out = SANDBOX / "o.wav"
        edit.apply_edits(src, out, volume_db=-6.0)
        a, b = sf.read(str(src))[0], sf.read(str(out))[0]
        self.assertAlmostEqual(float(np.abs(b).max() / np.abs(a).max()), 0.5, delta=0.05)
        edit.apply_edits(src, out, trim_start=0.5, trim_end=0.5)
        self.assertAlmostEqual(sf.info(str(out)).duration, 2.0, delta=0.02)
        edit.apply_edits(src, out, speed=2.0)
        self.assertAlmostEqual(sf.info(str(out)).duration, 1.5, delta=0.1)
        edit.apply_edits(src, out, stereo=True)
        self.assertEqual(sf.info(str(out)).channels, 2)
        edit.apply_edits(out, SANDBOX / "mono.wav", mono=True)
        self.assertEqual(sf.info(str(SANDBOX / "mono.wav")).channels, 1)
        edit.apply_edits(src, out, highpass=True, highpass_hz=200.0)
        self.assertTrue(np.isfinite(sf.read(str(out))[0]).all())

    @regression(
        'apply_edits reused the name mono for locals, so trim-silence crashed and speed/denoise silently cancelled the mono downmix.',
        'Never reuse parameter names for locals in modules/edit.apply_edits (use names like level / single).')
    def test_apply_edits_mono_flag_survives_other_edits(self):
        from faily.modules import edit
        stereo = write_wav(SANDBOX / "st.wav", np.stack([speechish(2.0), speechish(2.0, seed=5)], axis=1))
        out = SANDBOX / "ost.wav"
        for extra in ({"speed": 1.25}, {"trim_silence": True}, {"denoise": True, "denoise_strength": 0.3}):
            edit.apply_edits(stereo, out, mono=True, **extra)
            self.assertEqual(sf.info(str(out)).channels, 1, f"mono=True lost when combined with {extra}")

    @regression(
        'apply_edits crashed (truth value of an array is ambiguous) whenever trim-silence was on, because a local variable overwrote the mono parameter.',
        'In modules/edit.apply_edits rename the local mono used for silence detection and speed to a different name.')
    def test_apply_edits_pitch_silence_denoise_run(self):
        from faily.modules import edit
        padded = np.concatenate([np.zeros(SR, "float32"), speechish(1.0), np.zeros(SR, "float32")])
        src = write_wav(SANDBOX / "p.wav", padded)
        out = SANDBOX / "o2.wav"
        edit.apply_edits(src, out, trim_silence=True)
        self.assertLess(sf.info(str(out)).duration, 2.0)
        edit.apply_edits(src, out, pitch_semitones=2.0)
        self.assertGreater(sf.info(str(out)).duration, 1.5)
        edit.apply_edits(src, out, denoise=True, denoise_strength=0.5)
        self.assertTrue(np.isfinite(sf.read(str(out))[0]).all())

    def test_mix_tracks(self):
        from faily.modules import edit
        a = write_wav(SANDBOX / "a.wav", speechish(2.0))
        b = write_wav(SANDBOX / "b.wav", speechish(1.0, sr=8000, seed=2), sr=8000)
        out = edit.mix_tracks([
            {"path": a, "vol": 1.0, "muted": False, "offset": 0.0},
            {"path": b, "vol": 0.5, "muted": False, "offset": 1.5},
            {"path": a, "vol": 1.0, "muted": True, "offset": 0.0},
        ], SANDBOX / "mix.wav")
        info = sf.info(str(out))
        self.assertAlmostEqual(info.duration, 2.5, delta=0.1)
        self.assertEqual(info.samplerate, SR)
        data = sf.read(str(out))[0]
        self.assertLessEqual(float(np.abs(data).max()), 1.0)


# ═════════════════════════════════════════════════════════════════════════════
class TestImporter(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.modules import importer, slicer
        self.I, self.slicer = importer, slicer

    def _staged(self, n=3):
        src = write_wav(SANDBOX / "recording.wav", speechish(30.0, pauses=[(i * 5 + 4.2, i * 5 + 4.9) for i in range(6)]))
        pieces = self.slicer.split_file(src, SANDBOX / "sl", "short")
        return self.I.stage_slices(pieces[:n], src), src

    def test_stage_is_hidden_and_has_clips(self):
        stage, _ = self._staged()
        self.assertTrue(stage.startswith(self.I.STAGE_PREFIX))
        self.assertEqual(C.list_characters(), [])
        self.assertEqual(len(C.get_character(stage)["ref_clips"]), 3)

    def test_commit_new_character(self):
        stage, _ = self._staged()
        cfg = C.get_character(stage)
        for rc in cfg["ref_clips"]:
            rc["transcript"] = "hello there"
        C._cfg(stage).write_text(json.dumps(cfg))
        res = self.I.commit_stage(stage, "fresh", is_new=True)
        self.assertEqual(res, {"added": 3, "no_transcript": 0})
        self.assertIsNone(C.get_character(stage))
        fresh = C.get_character("fresh")
        self.assertEqual(len(fresh["ref_clips"]), 2)               # first clip became the primary
        self.assertIn("ref_audio", fresh)

    def test_commit_existing_and_conflicts(self):
        make_char("alice")
        stage, _ = self._staged()
        res = self.I.commit_stage(stage, "alice", is_new=False)
        self.assertEqual(res["added"], 3)
        self.assertEqual(res["no_transcript"], 3)
        self.assertEqual(len(C.get_character("alice")["ref_clips"]), 3)
        stage2, _ = self._staged()
        with self.assertRaises(FileExistsError):
            self.I.commit_stage(stage2, "alice", is_new=True)
        with self.assertRaises(FileNotFoundError):
            self.I.commit_stage(stage2, "ghost", is_new=False)

    @regression(
        'Inflated clips lost their source and category tags when committed from staging.',
        "Check importer.stage_inflated tags and commit_stage's use of get_ref_chain tags.")
    def test_inflated_clips_stay_inflated_after_commit(self):
        from faily.modules.inflation import InflatedCandidate
        make_char("alice")
        wav = write_wav(SANDBOX / "inf.wav", speechish(2.0))
        stage = self.I.stage_inflated([InflatedCandidate(category="neutral", text="Say  this.", path=wav, issues=[])])
        self.I.commit_stage(stage, "alice", is_new=False)
        rc = C.get_character("alice")["ref_clips"][0]
        self.assertEqual((rc["source"], rc["category"], rc["transcript"]), ("inflated", "neutral", "Say this."))

    def test_move_clips_and_discard(self):
        stage, _ = self._staged()
        keys = [rc["file"] for rc in C.get_character(stage)["ref_clips"]][:1]
        other = self.I.move_clips(stage, keys)
        self.assertEqual(len(C.get_character(other)["ref_clips"]), 1)
        self.assertEqual(len(C.get_character(stage)["ref_clips"]), 2)
        self.I.discard_stage(other)
        self.assertIsNone(C.get_character(other))
        self.I.discard_stage("alice")                              # only _stage_ folders can be discarded
        make_char("alice")
        self.I.discard_stage("alice")
        self.assertIsNotNone(C.get_character("alice"))

    def test_draft_character_build_and_promote(self):
        draft = self.I.draft_name()
        self.assertTrue(draft.startswith(self.I.STAGE_PREFIX))
        with self.assertRaises(FileNotFoundError):
            self.I.promote_draft(draft, "fresh")                   # nothing committed yet
        stage, _ = self._staged(2)
        self.I.commit_stage(stage, draft, is_new=True)             # first upload creates the draft
        stage2, _ = self._staged(2)
        self.I.commit_stage(stage2, draft, is_new=False)           # later uploads add to it
        self.assertEqual(C.list_characters(), [])                  # still hidden
        make_char("alice")
        for bad in ("", "  ", "_x", "a/b", "alice"):
            with self.assertRaises((ValueError, FileExistsError)):
                self.I.promote_draft(draft, bad)
        self.assertEqual(self.I.promote_draft(draft, " fresh "), "fresh")
        self.assertIsNone(C.get_character(draft))
        fresh = C.get_character("fresh")
        self.assertEqual(fresh["name"], "fresh")
        self.assertEqual(len(C.get_ref_chain("fresh")), 4)
        self.assertEqual(sorted(c["name"] for c in C.list_characters()), ["alice", "fresh"])

    def test_purge_old_stages(self):
        stage, _ = self._staged()
        old = time.time() - 3 * 86400
        os.utime(C.CHARACTERS_DIR / stage / "config.json", (old, old))
        os.utime(C.CHARACTERS_DIR / stage, (old, old))
        self.I.purge_old_stages(max_age_hours=24)
        self.assertFalse((C.CHARACTERS_DIR / stage).exists())


# ═════════════════════════════════════════════════════════════════════════════
class TestInflation(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.modules import inflation
        self.inf = inflation
        self.bank = inflation.load_script_bank()

    def test_bank_matches_categories(self):
        self.assertEqual(set(self.bank), set(self.inf.CATEGORIES))
        self.assertTrue(all(len(v) > 0 for v in self.bank.values()))
        self.assertTrue(all(isinstance(t, str) and t.strip() for v in self.bank.values() for t in v))

    def test_bank_parsing_and_extra_files(self):
        d = SANDBOX / "bank"; d.mkdir()
        (d / "scripts.txt").write_text("# comment\nstray line\n## one\nA\n\nB\n# note\n## two\nC\n")
        (d / "scripts_more.txt").write_text("## one\nD\n")
        bank = self.inf.load_script_bank(d / "scripts.txt")
        self.assertEqual(bank, {"one": ["A", "B", "D"], "two": ["C"]})
        with self.assertRaises(FileNotFoundError):
            self.inf.load_script_bank(d / "missing.txt")

    def test_start_class(self):
        sc = self.inf.start_class
        cases = {"The cat": "the", "This one": "th", "Think hard": "th", "Apple pie": "vowel", "Hour of need": "vowel",
                 "Mary had": "sonorant", "Whole lot": "sonorant", "Knife edge": "sonorant", "One day": "sonorant",
                 "Use it": "sonorant", "Sam said": "fricative", "Photo": "fricative", "Cell phone": "fricative",
                 "Dog days": "stop", "Quick": "stop", "42 reasons": "sonorant", "": "sonorant"}
        for text, want in cases.items():
            self.assertEqual(sc(text), want, text)

    def test_allocate_counts(self):
        a = self.inf._allocate_counts
        self.assertEqual(sum(a({"x": 1, "y": 1, "z": 1}, 100).values()), 100)
        self.assertEqual(a({"x": 3, "y": 1}, 8), {"x": 6, "y": 2})
        self.assertNotIn("z", a({"x": 1, "z": 0}, 5))
        self.assertEqual(a({"x": 0}, 5), {})
        self.assertEqual(a({"x": 1}, 0), {})

    def test_balanced_order_is_a_permutation(self):
        import random
        texts = [f"{w} line {i}" for i, w in enumerate(["The", "Apple", "Mary", "Sam", "Dog", "This"] * 10)]
        out = self.inf._balanced_order(texts, random.Random(1))
        self.assertEqual(sorted(out), sorted(texts))
        head = [self.inf.start_class(t) for t in out[:12]]
        self.assertGreaterEqual(len(set(head)), 4)                  # openings are mixed, not clustered

    def test_sample_lines_exact_distinct_and_excluded(self):
        import random
        weights = {k: 1.0 for k in self.inf.CATEGORIES}
        lines = self.inf.sample_lines(self.bank, weights, 60, random.Random(3))
        self.assertEqual(len(lines), 60)
        keys = [self.inf._norm(l.text) for l in lines]
        self.assertEqual(len(set(keys)), 60)
        again = self.inf.sample_lines(self.bank, weights, 60, random.Random(4), exclude=set(keys))
        self.assertFalse(set(keys) & {self.inf._norm(l.text) for l in again})

    def test_sample_lines_zero_weight_excluded_and_shortfall_redistributed(self):
        import random
        tiny = {"a": ["a1", "a2"], "b": [f"b{i}" for i in range(20)], "c": ["c1", "c2", "c3"]}
        out = self.inf.sample_lines(tiny, {"a": 1, "b": 1, "c": 0}, 10, random.Random(0))
        self.assertEqual(len(out), 10)
        self.assertNotIn("c", {l.category for l in out})
        self.assertEqual(sum(1 for l in out if l.category == "a"), 2)     # a ran out; b made up the rest
        all_out = self.inf.sample_lines(tiny, {"a": 1, "b": 1, "c": 1}, 999, random.Random(0))
        self.assertEqual(len(all_out), 25)                                # can't exceed what exists

    def test_sample_lines_drops_cross_category_duplicates(self):
        import random
        dup = {"a": ["Same line", "Other"], "b": ["same   LINE", "Third"]}
        out = self.inf.sample_lines(dup, {"a": 1, "b": 1}, 10, random.Random(0))
        self.assertEqual(len(out), 3)

    def test_used_inflated_lines_walks_ancestors(self):
        make_char("alice", inflated=2)
        make_char("kid", parent="alice")
        used = self.inf.used_inflated_lines("kid")
        self.assertEqual(used, {self.inf._norm("alice inflated line 0."), self.inf._norm("alice inflated line 1.")})
        self.assertEqual(self.inf.used_inflated_lines("ghost"), set())

    def test_generate_batch_with_fake_generator(self):
        make_char("alice", refs=1)
        gen_calls = []

        def fake_generate(text, ref, progress, out_dir, backend, p1, p2, ref_text, char_name):
            gen_calls.append((text, backend, char_name))
            if text == "boom":
                raise RuntimeError("synthetic failure")
            return write_wav(Path(out_dir) / f"{len(gen_calls)}.wav", speechish(2.0))

        lines = [self.inf.ScriptLine("neutral", t) for t in ("one", "boom", "three")]
        errors, progress = [], []
        with mock.patch.object(self.inf, "generate", fake_generate):
            cands = asyncio.run(self.inf.generate_batch(
                "alice", lines, "xtts_v2", 0.7, 1.0, SANDBOX / "stg", [False],
                lambda i, n, l: progress.append((i, n)), lambda i, l, e: errors.append(str(e))))
        self.assertEqual([c.text for c in cands], ["one", "three"])
        self.assertEqual(errors, ["synthetic failure"])
        self.assertEqual(progress[-1], (3, 3))
        cancel = [True]
        with mock.patch.object(self.inf, "generate", fake_generate):
            none = asyncio.run(self.inf.generate_batch("alice", lines, "xtts_v2", 0.7, 1.0, SANDBOX / "stg2", cancel,
                                                       lambda *a: None, lambda *a: None))
        self.assertEqual(none, [])


class TestSpokenForm(unittest.TestCase):
    def setUp(self):
        from faily.modules import autoqualify
        self.aq = autoqualify

    def spoken(self, s, **kw):
        return " ".join(w for w, _ in self.aq.spoken_tokens(s, **kw))

    def test_currency_percent_ordinal(self):
        self.assertEqual(self.spoken("$63.47"), "sixty three dollars and forty seven cents")
        self.assertEqual(self.spoken("$1"), "one dollar")
        self.assertEqual(self.spoken("50%"), "fifty percent")
        self.assertEqual(self.spoken("the 3rd"), "the third")
        self.assertEqual(self.spoken("$2 million"), "two million dollars")

    def test_years_numbers_fractions(self):
        self.assertEqual(self.spoken("1999"), "nineteen ninety nine")
        self.assertEqual(self.spoken("1999", year_style=False), "one thousand nine hundred ninety nine")
        self.assertEqual(self.spoken("42"), "forty two")
        self.assertEqual(self.spoken("3.5"), "three point five")
        self.assertEqual(self.spoken("-4"), "minus four")
        self.assertEqual(self.spoken("1/2"), "one half")

    def test_time_and_abbreviations(self):
        self.assertEqual(self.spoken("3:30"), "three thirty")
        self.assertEqual(self.spoken("3:05"), "three oh five")
        self.assertEqual(self.spoken("Dr. Smith"), "doctor Smith")
        self.assertEqual(self.spoken("rock & roll"), "rock and roll")

    @regression(
        'spoken_tokens returned the closing quote instead of the sentence punctuation before it (a quoted exclamation), so end-of-sentence tail sizing missed.',
        'Use _last_punct(trail) in modules/autoqualify.spoken_tokens for every punct assignment.')
    def test_punctuation_is_carried_per_token(self):
        toks = self.aq.spoken_tokens('He said, "go!"')
        self.assertEqual([w for w, _ in toks], ["He", "said", "go"])
        self.assertEqual([p for _, p in toks], ["", ",", "!"])

    def test_room_seat_gate_labels(self):
        self.assertEqual(self.spoken("room 101B."), "room one oh one B")     # 3 digits: read as digits
        self.assertEqual(self.spoken("Seat 14C"), "Seat fourteen C")
        self.assertEqual(self.spoken("gate B12"), "gate B twelve")
        self.assertEqual(self.spoken("B207"), "B two oh seven")

    def test_phone_digits_and_hyphens(self):
        self.assertEqual(self.spoken("555-0142"), "five five five oh one four two")
        self.assertEqual(self.spoken("well-known"), "well known")

    @regression(
        'Script-bank tokens like B12, 14C, 101B kept raw digits, which the aligner cannot use.',
        'Keep the letter+digit branch in modules/autoqualify.spoken_tokens, or reword the offending bank lines.')
    def test_every_bank_line_tokenizes(self):
        from faily.modules.inflation import load_script_bank
        os.chdir(ROOT)
        try:
            bank = load_script_bank()
        finally:
            os.chdir(SANDBOX)
        for cat, lines in bank.items():
            for line in lines:
                toks = self.aq.spoken_tokens(line)
                self.assertTrue(toks, line)
                self.assertFalse(any(any(ch.isdigit() for ch in w) for w, _ in toks), f"digits survive in {line!r}")


class TestNoiseAudit(unittest.TestCase):
    def test_returns_info_and_finds_breath_before_speech(self):
        from faily.modules import inflation_audit as A
        rng = np.random.default_rng(0)
        hiss = 0.04 * rng.standard_normal(int(0.4 * SR)).astype("float32")
        x = np.concatenate([np.zeros(int(0.3 * SR), "float32") + 0.0003 * rng.standard_normal(int(0.3 * SR)).astype("float32"),
                            hiss, 0.0003 * rng.standard_normal(int(0.4 * SR)).astype("float32"), speechish(2.0)])
        events, info = A.find_noise_events(x.astype("float32"), SR)
        self.assertTrue({"floor_db", "speech_db", "snr_db", "voiced_start", "voiced_end"} <= set(info))
        self.assertTrue(any(e.where == "start" for e in events), events)

    def test_clean_speech_has_no_events(self):
        from faily.modules import inflation_audit as A
        events, info = A.find_noise_events(speechish(3.0, pauses=[(0.0, 0.4), (1.4, 1.8), (2.6, 3.0)]), SR)
        self.assertEqual([e for e in events if e.where != "inside"], [])
        self.assertGreater(info["snr_db"], 15)

    def test_silence_is_reported_as_no_speech(self):
        from faily.modules import inflation_audit as A
        events, info = A.find_noise_events(np.zeros(SR, "float32") + 1e-5, SR)
        self.assertTrue(info.get("no_speech"))

    def test_word_diff_helpers(self):
        from faily.modules import inflation_audit as A
        self.assertEqual(A._wer(["a", "b"], ["a", "b"]), 0.0)
        self.assertGreater(A._wer(["a", "b"], ["a", "c"]), 0.0)


# ═════════════════════════════════════════════════════════════════════════════
class TestVCHelpers(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.modules import vc
        self.vc = vc

    def test_backends_are_well_formed(self):
        self.assertEqual(list(self.vc.BACKENDS), ["xtts_v2", "f5_tts", "chatterbox"])
        for key, b in self.vc.BACKENDS.items():
            self.assertTrue({"label", "desc", "text_hint", "split_chars", "param1", "param2"} <= set(b), key)
            for p in (b["param1"], b["param2"]):
                self.assertTrue(p["min"] <= p["default"] <= p["max"], key)
                self.assertGreater(p["step"], 0)
        self.assertEqual(set(self.vc.STAGE2_BACKENDS), {"freevc", "openvoice", "seedvc"})

    def test_clip_names(self):
        d = SANDBOX / "names"; d.mkdir()
        n1 = self.vc._make_clip_name("E-Girl", "Dark Mood", "Hello world", d)
        self.assertEqual(n1, "e_girl_dark_hello_001.wav")
        (d / n1).write_bytes(b"x")
        self.assertEqual(self.vc._make_clip_name("E-Girl", "Dark Mood", "Hello world", d), "e_girl_dark_hello_002.wav")
        self.assertEqual(self.vc._make_clip_name(None, "", "", d), "clip_001.wav")
        self.assertTrue(self.vc._make_clip_name("x" * 40, "", "", d).startswith("x" * 16 + "_"))

    def test_split_text(self):
        s = self.vc._split_text_for_generation
        self.assertEqual(s("Short line.", 100), ["Short line."])
        text = "First sentence here. Second sentence there. Third one now."
        chunks = s(text, 45)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 45 for c in chunks))
        self.assertEqual(" ".join(chunks), text)
        long_word_sentence = " ".join(["word"] * 40)
        self.assertTrue(all(len(c) <= 30 for c in s(long_word_sentence, 30)))
        self.assertEqual(s("  spaced \n  out  ", 100), ["spaced out"])

    def test_ideal_max_chars(self):
        ref = write_wav(SANDBOX / "r.wav", speechish(8.0))
        self.assertEqual(self.vc._ideal_max_chars("xtts_v2", ref), self.vc.BACKENDS["xtts_v2"]["split_chars"])
        self.assertEqual(self.vc._ideal_max_chars("f5_tts", ref), int(8.0 * 15 * 2.5))
        self.assertEqual(self.vc._ideal_max_chars("f5_tts", None), self.vc.BACKENDS["f5_tts"]["split_chars"])

    def test_normalize_audio(self):
        p = write_wav(SANDBOX / "n.wav", speechish(2.0, level=0.05))
        self.vc._normalize_audio(p, -18.0)
        x = sf.read(str(p))[0]
        self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(x ** 2))), -18.0, delta=1.0)

    def test_dispatch_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            self.vc._dispatch_generate("nope", "t", None, SANDBOX / "o.wav", 1, 1, "")

    @regression(
        "Generated clips must be filed under the saved character's history (or misc when there is none), including when the reference came from a character.",
        'Use paths.history_dir(char_name, ref_path) when output_dir is None in modules/vc.generate and tune_generate.')
    def test_generate_routes_output_by_character(self):
        make_char("alice", refs=1)
        ref = C.get_ref_path("alice")
        fake = lambda backend, text, ref_path, out, *a: write_wav(out, speechish(1.5))
        with mock.patch.object(self.vc, "_dispatch_generate", fake):
            for_char = self.vc.generate("Hello there.", ref, None, None, "xtts_v2", char_name="alice")
            unsaved = self.vc.generate("Hello there.", SANDBOX / "x.wav", None, None, "xtts_v2", char_name="nobody")
            via_ref = self.vc.generate("Hello there.", ref, None, None, "xtts_v2")
        self.assertEqual(for_char.parent, P.CHARACTERS_DIR / "alice" / "history")
        self.assertEqual(unsaved.parent, P.MISC_DIR)
        self.assertEqual(via_ref.parent, P.CHARACTERS_DIR / "alice" / "history")
        self.assertTrue(for_char.name.startswith("alice_xtts_hello_"), for_char.name)

    def test_generate_chunks_long_text(self):
        calls = []

        def fake(backend, text, ref_path, out, *a):
            calls.append(text)
            return write_wav(out, speechish(1.2, seed=len(calls)))

        long_text = ". ".join(f"This is sentence number {i} of the long passage" for i in range(30)) + "."
        with mock.patch.object(self.vc, "_dispatch_generate", fake):
            out = self.vc.generate(long_text, SANDBOX / "r.wav", None, SANDBOX / "chunked", "xtts_v2")
        self.assertGreater(len(calls), 3)
        self.assertTrue(all(len(c) <= self.vc.BACKENDS["xtts_v2"]["split_chars"] for c in calls))
        self.assertGreater(sf.info(str(out)).duration, len(calls) * 0.8)
        self.assertEqual(list((SANDBOX / "chunked").glob("_*")), [])              # chunk scratch files cleaned up

    @regression(
        'F5 references over 12 s must be trimmed with a matching transcript.',
        'See modules/vc._f5_short_reference.')
    def test_f5_short_reference_trims_long_audio(self):
        long_ref = write_wav(SANDBOX / "long_ref.wav", speechish(18.0, pauses=[(10.0, 10.4)]))
        with mock.patch("faily.modules.asr.transcribe", return_value="trimmed words"):
            path, text, tmp = self.vc._f5_short_reference(long_ref, "full transcript of everything")
        self.assertEqual(text, "trimmed words")
        self.assertLessEqual(sf.info(str(path)).duration, 12.0)
        self.assertEqual(path, tmp)
        short = write_wav(SANDBOX / "short_ref.wav", speechish(6.0))
        self.assertEqual(self.vc._f5_short_reference(short, "keep")[1:], ("keep", None))

    @regression(
        'F5 must be given a seed CPython accepts as PYTHONHASHSEED (its default draw, up to sys.maxsize, '
        'leaked into os.environ and made every later piper_venv subprocess die: "Piper not ready — '
        'Python runtime state: preinitialized").',
        'Pass seed=_f5_seed() (0..2**32-1) to tts.infer in modules/vc._f5_infer.')
    def test_f5_seed_is_valid_hashseed(self):
        captured = {}
        fake = mock.Mock()
        fake.infer.side_effect = lambda **kw: captured.update(kw) or (np.zeros(2400, dtype=np.float32), 24000, None)
        with mock.patch.object(self.vc.manager, "load", return_value=fake):
            self.vc._f5_infer("hi", SANDBOX / "r.wav", SANDBOX / "f5_seed.wav", 8, 1.0, "ref")
        self.assertIn("seed", captured)
        self.assertTrue(0 <= captured["seed"] <= 2**32 - 1)

    @regression(
        "FreeVC's speaker encoder is cached locally; a present file must never trigger a download.",
        'In modules/vc._freevc_speaker_encoder return the cached file when it exists and is over 1 MB.')
    def test_freevc_speaker_encoder_uses_local_copy_without_network(self):
        dest = self.vc.VC_MODELS_DIR / "coqui" / "freevc_speaker_encoder.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"0" * 1_100_000)
        with mock.patch("urllib.request.urlretrieve", side_effect=AssertionError("must not download")):
            self.assertEqual(self.vc._freevc_speaker_encoder(), str(dest.resolve()))

    @regression(
        'Transient DNS failures during the one-time FreeVC encoder download killed the run.',
        'Keep the 4-attempt retry with back-off in modules/vc._freevc_speaker_encoder.')
    def test_freevc_speaker_encoder_retries_flaky_network(self):
        dest = self.vc.VC_MODELS_DIR / "coqui" / "freevc_speaker_encoder.pt"
        dest.unlink(missing_ok=True)
        attempts = []

        def flaky(url, to):
            attempts.append(1)
            if len(attempts) < 3:
                raise OSError("dns")
            Path(to).write_bytes(b"0" * 1_100_000)

        with mock.patch("urllib.request.urlretrieve", flaky), mock.patch.object(self.vc.time, "sleep"):
            self.vc._freevc_speaker_encoder()
        self.assertEqual(len(attempts), 3)
        self.assertTrue(dest.exists())


# ═════════════════════════════════════════════════════════════════════════════
class TestModelManager(unittest.TestCase):
    def setUp(self):
        from faily.core.model_manager import ModelManager
        self.mm = ModelManager()
        self.mm.device = "cpu"

    def test_load_caches_and_unload(self):
        calls = []
        loader = lambda: calls.append(1) or object()
        a = self.mm.load("a", loader)
        self.assertIs(self.mm.load("a", loader), a)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.mm.loaded, ["a"])
        self.mm.unload("a"); self.mm.unload("a")
        self.assertEqual(self.mm.loaded, [])

    def test_unload_all(self):
        for k in "abc":
            self.mm.load(k, object)
        self.mm.unload_all()
        self.assertEqual(self.mm.loaded, [])

    def test_lru_eviction_under_vram_pressure(self):
        self.mm.device = "cuda"
        self.mm.vram_reserve_gb = 6.0
        free = [10.0]
        self.mm._free_vram_gb = lambda: free[0]
        self.mm.load("a", object); time.sleep(0.01)
        self.mm.load("b", object); time.sleep(0.01)
        self.mm.load("a", object); time.sleep(0.01)              # touch a: b is now least recently used
        free[0] = 2.0
        orig_unload = self.mm.unload
        self.mm.unload = lambda k: (orig_unload(k), free.__setitem__(0, free[0] + 5))[0]
        self.mm.load("c", object)
        self.assertNotIn("b", self.mm.loaded)
        self.assertIn("a", self.mm.loaded)
        self.assertIn("c", self.mm.loaded)

    @regression(
        'A CUDA OOM during a model load must drop other models and retry once.',
        'Keep the OutOfMemoryError handler in ModelManager.load.')
    def test_oom_retries_once_after_unloading_everything(self):
        import torch
        self.mm.load("old", object)
        attempts = []

        def loader():
            attempts.append(1)
            if len(attempts) == 1:
                raise torch.cuda.OutOfMemoryError("oom")
            return "ok"

        self.assertEqual(self.mm.load("new", loader), "ok")
        self.assertEqual(self.mm.loaded, ["new"])
        self.assertEqual(len(attempts), 2)

    def test_free_vram_is_none_off_cuda(self):
        self.assertIsNone(self.mm._free_vram_gb())


class TestRvcDsp(unittest.TestCase):
    def setUp(self):
        from faily.modules import rvc
        self.rvc = rvc

    def test_f0_tracks_pitch(self):
        t = np.arange(int(1.0 * self.rvc._SR)) / self.rvc._SR
        f0 = self.rvc._voiced_f0((0.3 * np.sin(2 * np.pi * 180 * t)).astype("float32"))
        self.assertGreater(len(f0), 10)
        self.assertAlmostEqual(float(np.median(f0)), 180.0, delta=8.0)
        self.assertEqual(len(self.rvc._voiced_f0(np.zeros(self.rvc._SR, "float32"))), 0)

    def test_envelope_helpers(self):
        a = speechish(1.5, sr=self.rvc._SR)
        env = self.rvc._mean_log_envelope(a)
        self.assertEqual(env.ndim, 1)
        out = self.rvc._envelope_transfer(a, env + 1.0, 0.5, 3)
        self.assertAlmostEqual(len(out) / len(a), 1.0, delta=0.02)        # STFT framing may pad slightly
        self.assertTrue(np.isfinite(out).all())

    def test_pitch_shift_preserves_length_roughly(self):
        a = speechish(1.0, sr=self.rvc._SR)
        self.assertAlmostEqual(len(self.rvc._shift_pitch(a, 3.0)) / len(a), 1.0, delta=0.1)


# ═════════════════════════════════════════════════════════════════════════════
class TestAppPieces(Sandboxed):
    def test_every_module_imports(self):
        import importlib
        import pkgutil
        failures = []
        for pkg_name in ("faily.core", "faily.modules", "faily.ui", "faily.ui.tabs"):
            pkg = importlib.import_module(pkg_name)
            for mod in pkgutil.iter_modules(pkg.__path__):
                try:
                    importlib.import_module(f"{pkg_name}.{mod.name}")
                except Exception as exc:                       # noqa: BLE001
                    failures.append(f"{pkg_name}.{mod.name}: {type(exc).__name__}: {exc}")
        self.assertEqual(failures, [])

    def test_basic_auth_middleware(self):
        from faily.ui.app import _BasicAuth
        import base64
        sent = []

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})

        async def send(msg):
            sent.append(msg)

        mw = _BasicAuth(inner, "faily", "secret")
        good = base64.b64encode(b"faily:secret")

        def call(headers, scope_type="http"):
            sent.clear()
            asyncio.run(mw({"type": scope_type, "headers": headers}, None, send))
            return sent[0].get("status")

        self.assertEqual(call([]), 401)
        self.assertEqual(call([(b"authorization", b"Basic " + base64.b64encode(b"faily:wrong"))]), 401)
        self.assertEqual(call([(b"authorization", b"Basic " + good)]), 200)
        self.assertEqual(call([], scope_type="websocket"), 200)                # websockets pass through
        self.assertTrue(any(h[0] == b"www-authenticate" for h in (call([]) or [], ) and sent[0]["headers"]))

    def test_component_helpers(self):
        from faily.ui import components as comp
        p = P.CHARACTERS_DIR / "alice" / "history" / "a.wav"
        write_wav(p, speechish(0.2))
        self.assertTrue(comp.output_url(p).startswith("/outputs/characters/alice/history/a.wav?v="))
        self.assertEqual(comp.output_url(OUT / "nothere.wav"), "/outputs/nothere.wav")
        make_char("alice", refs=2, inflated=1)
        self.assertEqual(comp.ref_counts_text("alice"), "3 recordings · 1 inflated")
        S.set_zero_shot_reference("live")
        self.assertTrue(comp.ref_live_only())
        S.set_zero_shot_reference("all")
        self.assertFalse(comp.ref_live_only())

    def test_tts_and_foley_write_to_their_folders(self):
        from faily.modules import foley, tts
        self.assertEqual(foley.SFX_OUTPUT_DIR, P.FOLEY_DIR)
        self.assertEqual(tts.TTS_OUTPUT_DIR, P.MISC_DIR)


# ═════════════════════════════════════════════════════════════════════════════
class TestRegressions(Sandboxed):
    """One test per problem that bit us and was fixed. Each failure message says what to do."""

    def setUp(self):
        super().setUp()
        from faily.modules import vc
        self.vc = vc

    # ── server crash: giant reference chains ────────────────────────────────
    @regression(
        "Zero-shot (XTTS) on a character with thousands of clips built a multi-hour reference file; XTTS loaded and "
        "resampled all of it in RAM and the OOM killer took the whole server down (exit 137).",
        "Make sure build_ref_audio() applies DEFAULT_REF_SECONDS whenever max_duration is None (core/characters.py), "
        "and that no caller disables the cap. Never concatenate the whole chain.")
    def test_huge_chain_is_capped_and_cheap(self):
        make_char("big")
        d = SANDBOX / "many"
        for i in range(400):
            write_wav(d / f"c{i}.wav", speechish(0.5, seed=i))
            C.add_ref_clip("big", d / f"c{i}.wav", f"clip {i}.")
        self.assertEqual(len(C.get_ref_chain("big")), 401)                  # ~200 s of audio on offer
        t0 = time.time()
        with C.build_ref_audio("big") as (ref, text):
            took = time.time() - t0
            self.assertLessEqual(sf.info(str(ref)).duration, C.DEFAULT_REF_SECONDS + 0.2)
            self.assertLess(os.path.getsize(ref), 2_000_000)
        self.assertLess(took, 5.0, "building the reference should not scale with the chain length")

    @regression(
        "A refactor could drop the cap by passing max_duration=0 (which disables it) from a UI or generation path.",
        "Remove the max_duration=0 argument at the call site named in the failure; 0 is only for tests.")
    def test_no_caller_disables_the_reference_cap(self):
        offenders = []
        for f in (ROOT / "faily").rglob("*.py"):
            if re.search(r"build_ref_audio\([^)]*max_duration\s*=\s*0\b", f.read_text()):
                offenders.append(str(f.relative_to(ROOT)))
        self.assertEqual(offenders, [])

    # ── F5-TTS speaking the reference transcript ───────────────────────────
    @regression(
        "F5-TTS clips any reference over 12 s itself but keeps the full transcript, so the transcript's tail was "
        "spoken into every output.",
        "Keep F5_REF_SECONDS under 12 and REF_SECONDS['f5_tts'] == F5_REF_SECONDS (core/characters.py), and make the "
        "zero-shot call sites (ui/tabs/speak_tab.py, modules/inflation.py) pass max_duration=ref_seconds(backend).")
    def test_f5_reference_budget_is_wired_everywhere(self):
        self.assertLess(C.F5_REF_SECONDS, 12.0)
        self.assertEqual(C.ref_seconds("f5_tts"), C.F5_REF_SECONDS)
        for rel in ("faily/ui/tabs/speak_tab.py", "faily/modules/inflation.py"):
            src = (ROOT / rel).read_text()
            self.assertIn("ref_seconds(", src, f"{rel} no longer applies the per-backend reference budget")

    @regression(
        "XTTS keeps only max_ref_len (10 s) of each reference FILE, so one long concatenated reference was heard as its "
        "first 10 s; the rest of the voice never reached the speaker embedding.",
        "Keep _xtts_generate -> _split_reference (modules/vc.py): pass a long reference as a list of max_ref_len pieces "
        "(XTTS averages their speaker embeddings) and delete the pieces afterwards.")
    def test_xtts_gets_long_reference_as_pieces(self):
        ref = write_wav(SANDBOX / "long.wav", speechish(42.0))
        seen = {}

        class FakeTTS:
            synthesizer = type("S", (), {"tts_model": type("M", (), {"config": type("Cfg", (), {"max_ref_len": 10})()})()})()

            def tts_to_file(self, speaker_wav, **kw):
                seen["wav"] = speaker_wav
                seen["durs"] = [sf.info(p).duration for p in speaker_wav]

        with mock.patch.object(self.vc.manager, "load", lambda key, fn: FakeTTS()):
            self.vc._xtts_generate("hello", ref, SANDBOX / "o.wav", 0.7, 1.0)
        self.assertEqual(len(seen["wav"]), 4)                              # 10 + 10 + 10 + 12 (the 2 s tail joins the last)
        self.assertAlmostEqual(sum(seen["durs"]), 42.0, delta=0.05)
        self.assertTrue(all(3.0 <= d <= 13.0 for d in seen["durs"]), seen["durs"])
        self.assertFalse(any(Path(p).exists() for p in seen["wav"]), "pieces must be cleaned up")
        short = write_wav(SANDBOX / "short.wav", speechish(8.0))
        with mock.patch.object(self.vc.manager, "load", lambda key, fn: type("T", (), {"tts_to_file": lambda self, speaker_wav, **kw: seen.update(wav=speaker_wav)})()):
            self.vc._xtts_generate("hello", short, SANDBOX / "o.wav", 0.7, 1.0)
        self.assertEqual(seen["wav"], str(short))

    @regression(
        "If a long reference still reaches F5, the audio must be cut and its transcript regenerated to match, "
        "otherwise text without audio gets spoken.",
        "Restore _f5_generate -> _f5_short_reference (modules/vc.py): trim at the quietest point under 12 s, "
        "re-transcribe the kept audio, and delete the temp file afterwards.")
    def test_f5_backstop_trims_and_retranscribes(self):
        ref = write_wav(SANDBOX / "r.wav", speechish(18.0, pauses=[(10.0, 10.4)]))
        seen = {}

        def fake_infer(text, ref_path, out, steps, speed, ref_text=""):
            seen.update(path=Path(ref_path), dur=sf.info(str(ref_path)).duration, text=ref_text)

        with mock.patch.object(self.vc, "_f5_infer", fake_infer), \
             mock.patch("faily.modules.asr.transcribe", return_value="what was kept"):
            self.vc._f5_generate("hello", ref, SANDBOX / "o.wav", 32, 1.0, "the long original transcript")
        self.assertLessEqual(seen["dur"], 12.0)
        self.assertEqual(seen["text"], "what was kept")
        self.assertFalse(seen["path"].exists(), "temporary trimmed reference was left behind")

    # ── FreeVC download failure ────────────────────────────────────────────
    @regression(
        "FreeVC crashed on first use: Coqui hands a GitHub release URL to fsspec, whose exists() check fails on "
        "GitHub's signed redirect, so the speaker encoder never downloaded.",
        "Keep _load_freevc patching FreeVC.load_pretrained_speaker_encoder to load our locally downloaded copy "
        "(_freevc_speaker_encoder). If Coqui renamed that method, patch its new equivalent.")
    def test_freevc_is_patched_to_use_local_encoder(self):
        import inspect
        src = inspect.getsource(self.vc._load_freevc)
        self.assertIn("_freevc_speaker_encoder", src)
        self.assertIn("load_pretrained_speaker_encoder", src)
        self.vc._patch_xtts_transformers()                       # coqui can't even import without this shim
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                  # coqui's import is noisy
                self.vc._coqui_env()                             # same order as _load_freevc
                from TTS.vc.models import freevc as fv
        except Exception as exc:                                  # noqa: BLE001
            self.skipTest(f"coqui TTS not importable here: {exc}")
        self.assertTrue(hasattr(fv.FreeVC, "load_pretrained_speaker_encoder"),
                        "coqui renamed FreeVC.load_pretrained_speaker_encoder: update the patch in _load_freevc")
        self.assertTrue(hasattr(fv, "SpeakerEncoderEx"), "coqui renamed SpeakerEncoderEx: update _load_freevc")

    # ── Parler sampling / budget / fragments ───────────────────────────────
    def _fake_parler(self, durations):
        import torch
        from types import SimpleNamespace

        class Model:
            config = SimpleNamespace(sampling_rate=44100)

            def __init__(self):
                self.calls = []

            def generate(self, **kw):
                self.calls.append(kw)
                dur = durations[min(len(self.calls) - 1, len(durations) - 1)]
                return torch.zeros(1, 1, int(dur * 44100))

        class Tok:
            def __call__(self, s, return_tensors=None):
                return SimpleNamespace(input_ids=torch.ones(1, max(len(s.split()), 1), dtype=torch.long))

        model = Model()
        fake_manager = SimpleNamespace(load=lambda key, loader: (model, Tok()), device="cpu")
        return model, mock.patch.object(self.vc, "manager", fake_manager)

    @regression(
        "Parler speech came out mushy (WER ~0.5): transformers 5 no longer defaults to top_k=50 when sampling "
        "audio codes.",
        "Pass top_k=50 explicitly in _parler_generate's model.generate(...) call (modules/vc.py).")
    def test_parler_samples_with_top_k(self):
        model, patch = self._fake_parler([6.0])
        with patch:
            self.vc._parler_generate("A short line of text.", SANDBOX / "p.wav", "a calm voice")
        self.assertEqual(model.calls[0].get("top_k"), 50)

    @regression(
        "Parler's default 500-token budget is only ~5.8 s of speech, so longer lines were silently cut off.",
        "In _parler_generate keep max_new_tokens = max(user value, chars/13*86*1.4) clamped to 2600.")
    def test_parler_token_budget_scales_with_text(self):
        model, patch = self._fake_parler([30.0])
        long_text = "word " * 120
        with patch:
            self.vc._parler_generate(long_text, SANDBOX / "p.wav", "voice", max_new_tokens=500)
        self.assertGreater(model.calls[0]["max_new_tokens"], 1500)
        self.assertLessEqual(model.calls[0]["max_new_tokens"], 2600)
        model2, patch2 = self._fake_parler([2.0])
        with patch2:
            self.vc._parler_generate("Hi.", SANDBOX / "p2.wav", "voice", max_new_tokens=500)
        self.assertEqual(model2.calls[0]["max_new_tokens"], 500)

    @regression(
        "Parler occasionally stopped after a fraction of the line (e.g. 'the quick brown fog'), failing the whole "
        "two-stage clip.",
        "Keep the retry loop in _parler_generate: regenerate (max 3 attempts) when the clip is under half the "
        "expected length (len(text)/15 s).")
    def test_parler_retries_fragments_but_gives_up(self):
        text = "x" * 150                                              # expects ~10 s
        model, patch = self._fake_parler([1.0, 9.0])
        with patch:
            self.vc._parler_generate(text, SANDBOX / "a.wav", "voice")
        self.assertEqual(len(model.calls), 2)
        self.assertGreater(sf.info(str(SANDBOX / "a.wav")).duration, 8.0)
        model, patch = self._fake_parler([1.0])
        with patch:
            self.vc._parler_generate(text, SANDBOX / "b.wav", "voice")
        self.assertEqual(len(model.calls), 3)                          # bounded: never loops forever
        model, patch = self._fake_parler([9.0])
        with patch:
            self.vc._parler_generate(text, SANDBOX / "c.wav", "voice")
        self.assertEqual(len(model.calls), 1)

    # ── two-stage pipeline wiring ───────────────────────────────────────────
    @regression(
        "TUNE/EXPRESSION runs stage-1 Parler then a voice converter; each converter must be reachable, the scratch "
        "file removed, and the result filed under the character.",
        "Check tune_generate's stage-2 if/elif chain against STAGE2_BACKENDS (modules/vc.py) and keep the "
        "try/finally that deletes the _s1_ file.")
    def test_tune_generate_routes_every_stage2_backend(self):
        make_char("alice", refs=1)
        ref = C.get_ref_path("alice")
        targets = {"freevc": "_freevc_convert", "openvoice": "_openvoice_convert", "seedvc": "_seedvc_convert"}
        self.assertEqual(set(targets), set(self.vc.STAGE2_BACKENDS), "a stage-2 backend was added/removed")
        stage1_paths = []

        def fake_parler(text, out, style_prompt, max_new_tokens=500):
            stage1_paths.append(Path(out))
            write_wav(Path(out), speechish(1.5))

        for key in targets:
            called = []

            def good(src, tgt, out, *a, _k=key, **k):
                called.append(_k)
                shutil.copy(src, out)

            def bad(*a, _k=key, **k):
                self.fail(f"wrong converter called while testing {_k}")

            with mock.patch.object(self.vc, "_parler_generate", fake_parler), \
                 mock.patch.multiple(self.vc, **{fn: (good if k == key else bad) for k, fn in targets.items()}):
                out = self.vc.tune_generate("Hello there.", "calm", "parler", ref, None, None,
                                            char_name="alice", stage2_backend=key, verify_stage1=False)
            self.assertEqual(called, [key])
            self.assertEqual(out.parent, P.CHARACTERS_DIR / "alice" / "history")
            self.assertEqual(sf.info(str(out)).channels, 2)
            self.assertFalse(stage1_paths[-1].exists(), "stage-1 scratch file not removed")

    @regression("A failing converter must not leave the stage-1 scratch clip in the character's history.",
                "Keep the try/finally around stage 2 in tune_generate (modules/vc.py).")
    def test_tune_generate_cleans_up_when_stage2_fails(self):
        make_char("alice", refs=1)
        made = []

        def fake_parler(t, o, **k):
            made.append(Path(o))
            write_wav(Path(o), speechish(1.0))

        with mock.patch.object(self.vc, "_parler_generate", fake_parler), \
             mock.patch.object(self.vc, "_freevc_convert", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.vc.tune_generate("Hi.", "calm", "parler", C.get_ref_path("alice"), None, None,
                                      char_name="alice", verify_stage1=False)
        self.assertFalse(made[0].exists())
        with mock.patch.object(self.vc, "_parler_generate", fake_parler):
            with self.assertRaises(ValueError):
                self.vc.tune_generate("Hi.", "calm", "parler", C.get_ref_path("alice"), None, None,
                                      char_name="alice", stage2_backend="nope", verify_stage1=False)
        self.assertFalse(made[-1].exists())

    # ── glued long-text pauses ───────────────────────────────────────────────
    @regression("Long lines generated in chunks must be joined with punctuation-sized pauses, not run together.",
                "Check _pause_after / _PAUSE_AFTER and the gap insertion in _generate_chunked (modules/vc.py).")
    def test_chunked_output_has_pauses_between_chunks(self):
        def fake(backend, text, ref_path, out, *a):
            pad = np.zeros(int(0.2 * SR), "float32")
            write_wav(out, np.concatenate([pad, speechish(1.0), pad]))

        text = " ".join(f"Sentence number {i} is a fairly ordinary line of text." for i in range(12))
        with mock.patch.object(self.vc, "_dispatch_generate", fake):
            out = self.vc.generate(text, SANDBOX / "r.wav", None, SANDBOX / "ch", "xtts_v2")
        n_chunks = len(self.vc._split_text_for_generation(text, self.vc.BACKENDS["xtts_v2"]["split_chars"]))
        self.assertGreaterEqual(n_chunks, 2)
        # each chunk is 1.4 s with 0.2 s edge silence that gets trimmed; pauses (>= 0.25 s) are re-added between chunks
        self.assertGreater(sf.info(str(out)).duration, n_chunks * 1.0 + (n_chunks - 1) * 0.25)

    # ── compatibility shims for the transformers/torchaudio stack ───────────
    @regression("torchcodec is unreliable here, so torchaudio.load is replaced with a soundfile loader at import.",
                "Re-run _patch_torchaudio() (modules/vc.py) at import; check torchaudio didn't change load()'s "
                "(waveform, sample_rate) return shape.")
    def test_torchaudio_load_uses_soundfile(self):
        import torchaudio
        wav = write_wav(SANDBOX / "t.wav", speechish(0.5))
        data, sr = torchaudio.load(str(wav))
        self.assertEqual((data.shape[0], sr), (1, SR))
        self.assertEqual(data.shape[1], int(0.5 * SR))
        self.assertTrue(getattr(torchaudio, "_faily_patched", False))

    @regression("transformers' ASR pipeline decodes audio via ffmpeg_read, which needs ffmpeg/torchcodec; we swap in soundfile.",
                "Keep _patch_ffmpeg_read() (modules/vc.py); check transformers.pipelines.audio_utils.ffmpeg_read still exists.")
    def test_ffmpeg_read_patch_decodes_wav_bytes(self):
        import io
        import transformers.pipelines.audio_utils as au
        self.vc._patch_ffmpeg_read()
        buf = io.BytesIO()
        sf.write(buf, speechish(1.0, sr=22050), 22050, format="WAV")
        out = au.ffmpeg_read(buf.getvalue(), 16000)
        self.assertAlmostEqual(len(out) / 16000, 1.0, delta=0.02)

    @regression("coqui-tts refuses to import on torch >= 2.9 when torchcodec is absent, and setup_linux.sh uninstalls torchcodec.",
                "Keep vc._import_coqui_without_torchcodec() (called from _coqui_env) reporting torchcodec as present only during coqui's import.")
    def test_coqui_imports_without_torchcodec(self):
        import importlib.util
        import sys
        import transformers.utils.import_utils as iu
        if importlib.util.find_spec("TTS") is None:
            self.skipTest("coqui-tts not installed")
        real = iu.is_torchcodec_available
        self.vc._patch_xtts_transformers()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.vc._coqui_env()
        self.assertIn("TTS", sys.modules, "coqui-tts failed to import: XTTS v2 / FreeVC unusable")
        self.assertIs(iu.is_torchcodec_available, real,
                      "transformers' torchcodec check must be restored after coqui's import")

    @regression("coqui-tts imports pytorch_utils.isin_mps_friendly, which transformers 5 removed.",
                "Keep _patch_xtts_transformers() (modules/vc.py) restoring pytorch_utils.isin_mps_friendly before TTS loads.")
    def test_transformers_isin_shim(self):
        import transformers.pytorch_utils as pu
        saved = getattr(pu, "isin_mps_friendly", None)
        if hasattr(pu, "isin_mps_friendly"):
            del pu.isin_mps_friendly
        try:
            self.vc._patch_xtts_transformers()
            self.assertTrue(hasattr(pu, "isin_mps_friendly"))
        finally:
            if saved is not None:
                pu.isin_mps_friendly = saved

    # ── inflation / data generation ─────────────────────────────────────────
    @regression("Inflated clips must be cloned from the real recordings only; cloning inflated clips compounds drift.",
                "In modules/inflation.generate_batch keep build_ref_audio(..., live_only=True).")
    def test_inflation_clones_from_live_recordings_only(self):
        from contextlib import contextmanager
        from faily.modules import inflation
        make_char("alice", refs=1)
        seen = []

        @contextmanager
        def fake_build(name, **kw):
            seen.append(kw)
            yield (C.get_ref_path(name), "text")

        gen = lambda text, ref, progress, out_dir, *a: write_wav(Path(out_dir) / "x.wav", speechish(1.5))
        for backend, expect_cap in (("xtts_v2", C.REF_SECONDS["xtts_v2"]), ("f5_tts", C.F5_REF_SECONDS)):
            with mock.patch.object(inflation, "build_ref_audio", fake_build), mock.patch.object(inflation, "generate", gen):
                asyncio.run(inflation.generate_batch("alice", [inflation.ScriptLine("neutral", "hi")], backend, 1, 1,
                                                     SANDBOX / "s", [False], lambda *a: None, lambda *a: None))
            self.assertTrue(seen[-1]["live_only"] is True)
            self.assertEqual(seen[-1]["max_duration"], expect_cap)

    # ── cleanup safety ──────────────────────────────────────────────────────
    @regression("Cleanup must never follow a symlink out of the library and delete someone else's files.",
                "In core/cleanup.clean, delete symlinks with unlink() and only rmtree real directories; "
                "_size() must use lstat and os.walk(followlinks=False).")
    def test_cleanup_does_not_follow_symlinks(self):
        make_char("alice")
        outside = SANDBOX / "precious"
        outside.mkdir()
        (outside / "keep.txt").write_text("irreplaceable")
        (C.CHARACTERS_DIR / "alice" / "history").symlink_to(outside, target_is_directory=True)
        by = {c["key"]: c for c in CL.scan(OUT)}
        self.assertLess(by["history"]["bytes"], 1000)                  # the link, not the target
        CL.clean(OUT, ["history"])
        self.assertEqual((outside / "keep.txt").read_text(), "irreplaceable")

    @regression("Cleanup offered to delete references, favorites, configs and the active model; it must not.",
                "Remove the offending category from cleanup.CATEGORIES (core/cleanup.py) or fix its finder.")
    def test_cleanup_never_touches_protected_data(self):
        make_char("alice", refs=2, inflated=1)
        d = C.CHARACTERS_DIR / "alice"
        write_wav(d / "favorites" / "f.wav", speechish(0.5))
        (d / "models" / "m001").mkdir(parents=True)
        (d / "models" / "m001" / "model.onnx").write_text("x")
        C.set_piper_model("alice", str(d / "models" / "m001" / "model.onnx"))
        before = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        CL.clean(OUT, [c[0] for c in CL.CATEGORIES])                  # tick EVERYTHING
        after = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        for keep in ("config.json", "ref.wav", "refs/ref_001.wav", "refs/ref_002.wav", "refs/ref_003.wav",
                     "favorites/f.wav", "models/m001/model.onnx"):
            self.assertIn(keep, after, f"cleanup deleted {keep}")
        self.assertTrue(set(after) <= set(before))

    # ── library import/export ────────────────────────────────────────────────
    @regression("Importing from another library must only read it; and an export/import round trip must be lossless.",
                "In core/characters.import_characters/export_characters copy with copytree and never write into the source.")
    def test_library_import_is_read_only_and_lossless(self):
        src = SANDBOX / "src_lib" / "characters"
        src.mkdir(parents=True)
        with mock.patch.object(C, "CHARACTERS_DIR", src):
            make_char("zed", refs=2, inflated=1)
        snap = lambda root: {str(p.relative_to(root)): p.stat().st_size for p in root.rglob("*") if p.is_file()}
        before = snap(src / "zed")
        C.import_characters(src, ["zed"])
        self.assertEqual(snap(src / "zed"), before)
        self.assertEqual(snap(C.CHARACTERS_DIR / "zed"), before)
        back = SANDBOX / "roundtrip"
        C.export_characters(back, ["zed"])
        self.assertEqual(snap(back / "zed"), before)

    # ── output layout stays at three folders ────────────────────────────────
    @regression("outputs/ should only ever contain characters/, foley/ and misc/ — old per-feature folders must not be recreated.",
                "In ui/app.py run() call migrate_legacy_layout() then ensure_layout(), and don't mkdir vc/tts/sfx/edit/mix/speak.")
    def test_app_startup_keeps_three_folder_layout(self):
        src = (ROOT / "faily/ui/app.py").read_text()
        self.assertIn("migrate_legacy_layout()", src)
        self.assertIn("ensure_layout()", src)
        self.assertLess(src.index("migrate_legacy_layout()"), src.index("ensure_layout()"))
        self.assertIsNone(re.search(r'OUTPUTS\s*/\s*"(vc|tts|sfx|edit|mix|speak)"', src))

    @regression("Generation modules route files through core/paths.py so nothing lands in a stray folder.",
                "Use paths.history_dir()/MISC_DIR/FOLEY_DIR/TMP_DIR instead of a literal outputs/<subfolder> path.")
    def test_no_literal_output_subfolder_paths_outside_paths_module(self):
        offenders = []
        for f in (ROOT / "faily").rglob("*.py"):
            if f.name == "paths.py":
                continue
            for n, line in enumerate(f.read_text().splitlines(), 1):
                if re.search(r'Path\("outputs/', line.split("#")[0]):
                    offenders.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()[:80]}")
        self.assertEqual(offenders, [])

    # ── convert-to-wav fix keeps config consistent ─────────────────────────
    @regression("Fixing a non-WAV clip writes a WAV and must repoint the character's config at it (and keep a backup).",
                "Keep the non-wav branch of qualify.apply_audio_fix: write .wav, update ref_audio/ref_clips, unlink the original.")
    def test_apply_audio_fix_converts_mp3_and_repoints_config(self):
        make_char("alice")
        mp3 = SANDBOX / "c.mp3"
        try:
            sf.write(str(mp3), speechish(2.0), SR, format="MP3")
        except Exception as exc:                                    # noqa: BLE001
            self.skipTest(f"this libsndfile can't write MP3: {exc}")
        C.add_ref_clip("alice", mp3, "mp3 clip.")
        from faily.modules import qualify
        clip = qualify.own_clips("alice")[1]
        self.assertEqual(clip.audio.suffix, ".mp3")
        new = qualify.apply_audio_fix("alice", clip, gain_db=-3.0)
        self.assertEqual(new.audio.suffix, ".wav")
        self.assertFalse(clip.audio.exists())
        self.assertEqual(C.get_character("alice")["ref_clips"][0]["file"], new.key)
        self.assertTrue((C.CHARACTERS_DIR / "alice" / "refs_original" / clip.audio.name).exists())

    # ── manager / test harness drift ────────────────────────────────────────
    @regression("A model loader may itself load a sub-model; the manager lock must be reentrant.",
                "Keep ModelManager._lock an RLock (core/model_manager.py).")
    def test_manager_loader_can_load_submodel(self):
        from faily.core.model_manager import ModelManager
        mm = ModelManager()
        mm.device = "cpu"
        self.assertEqual(mm.load("outer", lambda: mm.load("inner", lambda: "sub") + "+main"), "sub+main")
        self.assertEqual(sorted(mm.loaded), ["inner", "outer"])

    # ── stage-1 verification, Parler cache, reference ranking, launcher ─────
    @regression("Parler takes are random; a bad take (dropped or garbled words) was converted faithfully and shipped.",
                "Keep tune_generate calling _parler_generate_checked (modules/vc.py): up to PARLER_TRIES takes, "
                "stop at the first with WER <= PARLER_MAX_WER, otherwise keep the best.")
    def test_stage1_is_checked_and_best_take_kept(self):
        take_no = []

        def fake_parler(text, out, style_prompt, max_new_tokens=500):
            take_no.append(Path(out))
            write_wav(Path(out), speechish(1.0 + 0.1 * len(take_no)))      # length tells us which take survived

        heard = iter(["a slow red dog", "hello there friend", "hello"])      # take 2 is the best of the three
        with mock.patch.object(self.vc, "_parler_generate", fake_parler), \
             mock.patch("faily.modules.asr.transcribe", lambda a, sr: next(heard)):
            out = SANDBOX / "stage1.wav"
            # a perfect take would stop early, so demand more than a perfect take can give
            wer = self.vc._parler_generate_checked("hello there friend", out, "calm", max_wer=-1.0)
        self.assertEqual(len(take_no), 3)
        self.assertEqual(wer, 0.0)
        self.assertAlmostEqual(sf.info(str(out)).duration, 1.2, delta=0.02)      # the 2nd take
        self.assertEqual([p for p in take_no if p.exists()], [], "rejected takes were left behind")

    def test_stage1_stops_at_first_good_take(self):
        calls = []

        def fake(t, o, s_, n=500):
            calls.append(1)
            write_wav(Path(o), speechish(1.0))

        with mock.patch.object(self.vc, "_parler_generate", fake), \
             mock.patch("faily.modules.asr.transcribe", return_value="hello there friend"):
            self.vc._parler_generate_checked("Hello there, friend!", SANDBOX / "ok.wav", "calm")
        self.assertEqual(len(calls), 1)

    def test_tune_generate_verifies_by_default_and_can_skip(self):
        make_char("alice", refs=1)
        ref = C.get_ref_path("alice")
        checked = []

        def fake_checked(text, out, style, n=500, **k):
            checked.append(1)
            write_wav(Path(out), speechish(1.0))
            return 0.0

        copy = lambda src, tgt, out, *a, **k: shutil.copy(src, out)
        with mock.patch.object(self.vc, "_parler_generate_checked", fake_checked), \
             mock.patch.object(self.vc, "_parler_generate", lambda t, o, **k: write_wav(Path(o), speechish(1.0))), \
             mock.patch.object(self.vc, "_freevc_convert", copy):
            self.vc.tune_generate("Hi.", "calm", "parler", ref, None, None, char_name="alice")
            self.assertEqual(len(checked), 1)
            self.vc.tune_generate("Hi.", "calm", "parler", ref, None, None, char_name="alice", verify_stage1=False)
            self.assertEqual(len(checked), 1)

    @regression("Parler ran without a KV cache (about 1.7x slower) because transformers 5 removed "
                "EncoderDecoderCache.from_legacy_cache.",
                "Keep _patch_parler_cache() (called from _load_parler) and use_cache=True in _parler_generate.")
    def test_parler_cache_enabled_with_shim(self):
        import transformers.cache_utils as cu
        model, patch = self._fake_parler([6.0])
        with patch:
            self.vc._parler_generate("A short line of text.", SANDBOX / "p.wav", "voice")
        self.assertTrue(model.calls[0]["use_cache"])
        saved = cu.EncoderDecoderCache.__dict__.get("from_legacy_cache")
        if saved is not None:
            delattr(cu.EncoderDecoderCache, "from_legacy_cache")
        try:
            self.vc._patch_parler_cache()
            cache = cu.EncoderDecoderCache.from_legacy_cache(None)
            self.assertIsInstance(cache, cu.EncoderDecoderCache)
        finally:
            if saved is not None:
                cu.EncoderDecoderCache.from_legacy_cache = saved

    # reference selection ---------------------------------------------------
    def _ranked_char(self, name="ranked"):
        """A primary + 4 clean, 4 noisy and 3 very short clips."""
        make_char(name, seconds=5.0)
        rng = np.random.default_rng(1)
        d = SANDBOX / f"{name}_clips"
        for i in range(4):
            C.add_ref_clip(name, write_wav(d / f"clean{i}.wav", speechish(5.0, pauses=[(2.0, 2.4)], seed=10 + i)), f"clean {i}.")
        for i in range(4):
            noisy = speechish(5.0, pauses=[(2.0, 2.4)], seed=20 + i) + 0.08 * rng.standard_normal(5 * SR).astype("float32")
            C.add_ref_clip(name, write_wav(d / f"noisy{i}.wav", noisy), f"noisy {i}.")
        for i in range(3):
            C.add_ref_clip(name, write_wav(d / f"short{i}.wav", speechish(1.0, seed=30 + i)), f"short {i}.")

    @regression("The reference was always the first clips in file order (cloning from the same early recordings), "
                "regardless of quality.",
                "In core/characters.build_ref_audio call _rank_reference_clips() when the chain is longer than "
                "_REF_RANK_MIN_CHAIN, before filling the duration budget.")
    def test_reference_prefers_clean_clips_over_noisy_and_short(self):
        self._ranked_char()
        with C.build_ref_audio("ranked", max_duration=15.0) as (ref, text):
            self.assertNotIn("noisy", text)
            self.assertNotIn("short", text)
            self.assertIn("clean", text)
            self.assertLessEqual(sf.info(str(ref)).duration, 15.2)

    @regression("A reference whose transcript does not fit its audio (mostly silence, or text from other audio) made "
                "F5-TTS size its output wrongly: 59 s outputs with the reference text spoken inside.",
                "Keep the characters-per-second plausibility term (fit) in core/characters._rank_reference_clips; "
                "normal speech is about 9-22 characters per second.")
    def test_reference_skips_clips_whose_transcript_does_not_fit_the_audio(self):
        self._ranked_char()
        d = SANDBOX / "ranked_clips"
        for i in range(3):          # pristine 8 s audio, but the transcript is one word: ~0.5 chars/s
            C.add_ref_clip("ranked", write_wav(d / f"sparse{i}.wav", speechish(8.0, pauses=[(3.0, 3.4)], seed=50 + i)), "Hi.")
        with C.build_ref_audio("ranked", max_duration=15.0) as (_, text):
            self.assertNotIn("Hi.", text)
            self.assertIn("clean", text)
        with C.build_ref_audio("ranked", require_transcript=True, max_duration=C.F5_REF_SECONDS) as (_, text):
            self.assertNotIn("Hi.", text)

    def test_reference_choice_is_stable_and_cached(self):
        self._ranked_char()
        with C.build_ref_audio("ranked", max_duration=15.0) as (_, first):
            pass
        cache = C.CHARACTERS_DIR / "ranked" / C._REF_SCORES_FILE
        self.assertTrue(cache.exists())
        with mock.patch.object(C, "_clip_features", side_effect=AssertionError("scores should come from the cache")):
            with C.build_ref_audio("ranked", max_duration=15.0) as (_, second):
                pass
        self.assertEqual(first, second)
        # editing a clip invalidates only its own cache entry
        write_wav(C.CHARACTERS_DIR / "ranked" / "refs" / "ref_001.wav", speechish(5.0, seed=99))
        calls = []
        real = C._clip_features
        with mock.patch.object(C, "_clip_features", lambda p: (calls.append(Path(p).name), real(p))[1]):
            C._rank_reference_clips(C.get_ref_chain("ranked"))
        self.assertEqual(calls, ["ref_001.wav"])

    def test_reference_ranking_failure_falls_back_to_file_order(self):
        self._ranked_char()
        with mock.patch.object(C, "_clip_features", side_effect=RuntimeError("broken")):
            with C.build_ref_audio("ranked", max_duration=15.0) as (ref, text):
                self.assertTrue(text.startswith("ranked primary line."))
                self.assertLessEqual(sf.info(str(ref)).duration, 15.2)

    def test_short_chains_are_not_ranked(self):
        make_char("small", refs=3)
        with mock.patch.object(C, "_rank_reference_clips", side_effect=AssertionError("should not rank")):
            with C.build_ref_audio("small") as (_, text):
                self.assertIn("primary", text)

    # launcher --------------------------------------------------------------
    @regression("`python3 main.py` from a plain shell used the system Python, which has none of the dependencies.",
                "Keep _use_project_python() at the top of main.py: outside any virtualenv, os.execv into .venv/bin/python.")
    def test_main_relaunches_under_project_venv(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("faily_main", ROOT / "main.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        fake_root = SANDBOX / "proj"
        (fake_root / ".venv" / "bin").mkdir(parents=True)
        (fake_root / ".venv" / "bin" / "python").write_text("")
        self.assertEqual(m._project_python(fake_root), fake_root / ".venv" / "bin" / "python")
        self.assertIsNone(m._project_python(SANDBOX / "no_venv_here"))
        with mock.patch.object(m, "_project_python", return_value=Path("/x/.venv/bin/python")), \
             mock.patch.object(m.os, "execv") as execv:
            with mock.patch.object(m.sys, "prefix", "/usr"), mock.patch.object(m.sys, "base_prefix", "/usr"):
                m._use_project_python()
                execv.assert_called_once()
                self.assertEqual(execv.call_args[0][0], "/x/.venv/bin/python")
            execv.reset_mock()
            with mock.patch.object(m.sys, "prefix", "/proj/.venv"), mock.patch.object(m.sys, "base_prefix", "/usr"):
                m._use_project_python()                                  # already in a venv
            with mock.patch.dict(m.os.environ, {"FAILY_NO_REEXEC": "1"}), \
                 mock.patch.object(m.sys, "prefix", "/usr"), mock.patch.object(m.sys, "base_prefix", "/usr"):
                m._use_project_python()                                  # explicitly disabled
            execv.assert_not_called()

    @regression("The zero-shot suite's case list drifted out of step with the real backends (e.g. after removing one).",
                "Update _cases() in scripts/test_zero_shot.py to match vc.BACKENDS / STAGE2_BACKENDS.")
    def test_zero_shot_suite_cases_match_backends(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("zs", ROOT / "scripts" / "test_zero_shot.py")
        zs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(zs)
        cases = zs._cases()
        for c in cases:
            base = c.split(":", 1)[1] if ":" in c else c
            if c.startswith(("tune:", "vc:")):
                self.assertIn(base, self.vc.STAGE2_BACKENDS, c)
            elif c != "parler":
                self.assertIn(base, self.vc.BACKENDS, c)
        for b in self.vc.BACKENDS:
            self.assertIn(b, cases, f"backend {b} has no zero-shot test case")
        for b in self.vc.STAGE2_BACKENDS:
            self.assertIn(f"vc:{b}", cases)
            self.assertIn(f"tune:{b}", cases)


# ═════════════════════════════════════════════════════════════════════════════
def make_mixed(name: str = "mix") -> dict:
    """primary + 4 recordings (4 s) + 8 inflated (3 s): plosives/chatterbox x3, nasals/f5_tts x3, plosives/f5_tts x2."""
    make_char(name, refs=4, seconds=4.0)
    plan = [("plosives", "chatterbox")] * 3 + [("nasals", "f5_tts")] * 3 + [("plosives", "f5_tts")] * 2
    for i, (cat, backend) in enumerate(plan):
        clip = write_wav(SANDBOX / "_fixtures" / f"{name}_inf{i}.wav", speechish(3.0, seed=200 + i))
        C.add_ref_clip(name, clip, f"{name} inflated {i}.", source="inflated", category=cat, backend=backend, batch="20261101-1200")
    return C.get_character(name)


class TestRefsData(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.core import refs
        self.refs = refs

    def test_rows_have_defaults_and_provenance(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        self.assertEqual(len(rows), 13)
        self.assertTrue(rows[0]["primary"] and rows[0]["key"] == self.refs.PRIMARY)
        self.assertTrue(all(r["active"] and r["clone"] for r in rows))
        inf = [r for r in rows if r["origin"] == "inflated"]
        self.assertEqual(len(inf), 8)
        self.assertEqual({r["backend"] for r in inf}, {"chatterbox", "f5_tts"})
        self.assertEqual({r["batch"] for r in inf}, {"20261101-1200"})
        self.assertTrue(all(r["added"] for r in rows[1:]))                 # add_ref_clip stamps new clips
        self.assertAlmostEqual(rows[1]["seconds"], 4.0, delta=0.05)

    def test_set_active_and_primary_protection(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        inf_keys = [r["key"] for r in rows if r["origin"] == "inflated"]
        self.assertEqual(self.refs.set_active("mix", inf_keys + [self.refs.PRIMARY], False), 8)
        after = {r["key"]: r for r in self.refs.clip_rows("mix")}
        self.assertTrue(after[self.refs.PRIMARY]["active"], "the primary reference can never be switched off")
        self.assertFalse(any(after[k]["active"] for k in inf_keys))
        self.assertEqual(self.refs.set_active("mix", inf_keys, False), 0)      # already off: nothing changed
        self.refs.set_active("mix", inf_keys, True)
        cfg = C.get_character("mix")
        self.assertTrue(all("active" not in rc for rc in cfg["ref_clips"]), "switching back on should leave the config tidy")

    def test_cloning_flag_is_the_excluded_flag(self):
        make_mixed()
        keys = [r["key"] for r in self.refs.clip_rows("mix")][1:3]
        self.assertEqual(self.refs.set_cloning("mix", keys, False), 2)
        self.assertEqual(len(C.get_ref_chain("mix")), 11)                      # excluded clips leave the chain
        self.assertEqual(len(C.get_ref_chain("mix", include_excluded=True)), 13)
        self.assertEqual([r["clone"] for r in self.refs.clip_rows("mix")][1:4], [False, False, True])
        self.refs.set_cloning("mix", keys, True)
        self.assertEqual(len(C.get_ref_chain("mix")), 13)

    @regression("Clips switched off must never reach training, and switching one off must not remove it from cloning.",
                "Keep 'active' on get_ref_chain entries (core/characters.py) and training_clips() filtering on it (modules/piper.py).")
    def test_inactive_clips_never_reach_training(self):
        from faily.modules.piper import training_clips
        make_mixed()
        rows = self.refs.clip_rows("mix")
        off = [r["key"] for r in rows if r["origin"] == "inflated" and r["category"] == "nasals"]
        self.refs.set_active("mix", off, False)
        chain = C.get_ref_chain("mix")
        self.assertEqual(len(chain), 13)                                       # still available for cloning
        trained = training_clips(chain)
        self.assertEqual(len(trained), 10)
        self.assertFalse(any(e["category"] == "nasals" for e in trained))
        self.assertEqual(len(C.get_ref_chain("mix", live_only=True)), 5)

    @regression("Deleting references used to be permanent, so trying a different mix meant regenerating everything.",
                "Keep refs.delete_clips moving files to refs_trash/<id>/ with an index entry, and refs.restore_deleted undoing it.")
    def test_delete_is_recoverable(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        victims = [r for r in rows if r["category"] == "nasals"]
        keys = [r["key"] for r in victims]
        self.refs.set_active("mix", keys[:1], False)                            # one of them carries a flag
        tid = self.refs.delete_clips("mix", keys + [self.refs.PRIMARY])
        self.assertIsNotNone(tid)
        self.assertEqual(len(self.refs.clip_rows("mix")), 10)
        self.assertFalse(any((C.CHARACTERS_DIR / "mix" / k).exists() for k in keys))
        self.assertEqual(self.refs.last_deleted("mix")["id"], tid)
        self.assertEqual(self.refs.restore_deleted("mix", tid), 3)
        back = {r["key"]: r for r in self.refs.clip_rows("mix")}
        self.assertEqual(len(back), 13)
        self.assertFalse(back[keys[0]]["active"], "a restored clip keeps its flags")
        self.assertEqual(back[keys[1]]["category"], "nasals")
        self.assertIsNone(self.refs.last_deleted("mix"))

    @regression("Two deletions in the same millisecond shared a trash id, so one of them could no longer be restored.",
                "Keep the uniqueness loop on the trash id in refs.delete_clips.")
    def test_delete_edge_cases(self):
        make_mixed()
        self.assertIsNone(self.refs.delete_clips("mix", [self.refs.PRIMARY]))
        self.assertIsNone(self.refs.delete_clips("mix", ["refs/ghost.wav"]))
        self.assertEqual(self.refs.restore_deleted("mix", "nope"), 0)
        t1 = self.refs.delete_clips("mix", ["refs/ref_001.wav"])
        t2 = self.refs.delete_clips("mix", ["refs/ref_002.wav"])
        self.assertNotEqual(t1, t2)
        self.assertEqual(self.refs.last_deleted("mix")["id"], t2)
        self.assertEqual(self.refs.restore_deleted("mix", t1), 1)
        self.assertEqual(len(self.refs.clip_rows("mix")), 12)

    def test_summary_numbers(self):
        make_mixed()
        self.refs.set_active("mix", [r["key"] for r in self.refs.clip_rows("mix") if r["category"] == "nasals"], False)
        s = self.refs.summarize(self.refs.clip_rows("mix"))
        self.assertEqual((s["all"]["clips"], s["active"]["clips"]), (13, 10))
        self.assertAlmostEqual(s["all"]["seconds"], 5 * 4 + 8 * 3, delta=0.3)
        self.assertEqual((s["recordings"]["clips"], s["inflated"]["clips"]), (5, 8))
        self.assertEqual(s["by_category"]["plosives"]["clips"], 5)
        self.assertEqual(s["by_backend"]["f5_tts"]["clips"], 5)
        self.assertEqual(s["active_inflated"]["clips"], 5)
        self.assertAlmostEqual(s["transcript_share"], 1.0)

    def test_breakdown_dimensions_measures_and_stacking(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        for dim in self.refs.DIMENSIONS:
            for measure in self.refs.MEASURES:
                d = self.refs.breakdown(rows, dim, measure, "state" if dim != "state" else None)
                self.assertTrue(d["categories"] and d["series"], (dim, measure))
                self.assertTrue(all(len(s["data"]) == len(d["categories"]) for s in d["series"]))
        d = self.refs.breakdown(rows, "source", "clips")
        self.assertEqual(dict(zip(d["categories"], d["series"][0]["data"])), {"inflated": 8.0, "uploaded": 5.0})
        d = self.refs.breakdown(rows, "backend", "minutes")
        self.assertEqual(d["categories"], ["— (recordings)", "chatterbox", "f5_tts"])
        self.assertEqual(d["series"][0]["data"][1], round(9 / 60, 2))
        d = self.refs.breakdown(rows, "length", "clips")
        self.assertEqual(d["categories"], ["2–4 s", "4–6 s"])                  # buckets keep their natural order, empty ones are dropped
        with self.assertRaises(ValueError):
            self.refs.breakdown(rows, "nonsense")

    def test_group_tree_shape_and_totals(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        tree = self.refs.group_tree(rows)
        ids = [n["id"] for n in self.refs.walk(tree)]
        self.assertEqual(ids, ["", "recordings", "recordings/uploaded", "inflated", "inflated/chatterbox",
                               "inflated/chatterbox/plosives", "inflated/f5_tts", "inflated/f5_tts/nasals", "inflated/f5_tts/plosives"])
        by = {n["id"]: n for n in self.refs.walk(tree)}
        self.assertEqual((by["recordings"]["clips"], by["inflated"]["clips"], by["inflated/f5_tts"]["clips"]), (5, 8, 5))
        self.assertEqual(by["inflated/f5_tts/plosives"]["parent"], "inflated/f5_tts")
        self.assertEqual(by["inflated/f5_tts/plosives"]["filter"], {"origin": "inflated", "backend": "f5_tts", "category": "plosives"})
        # every clip is in exactly one leaf, and a parent holds exactly its children's clips
        leaf_keys = sorted(k for n in self.refs.leaves(tree) for k in n["keys"])
        self.assertEqual(leaf_keys, sorted(r["key"] for r in rows))
        for n in self.refs.walk(tree):
            if n["children"]:
                self.assertEqual(sorted(n["keys"]), sorted(k for c in n["children"] for k in c["keys"]))
        self.assertIs(self.refs.find_node(tree, "inflated/chatterbox"), by["inflated/chatterbox"])
        self.assertIsNone(self.refs.find_node(tree, "nope"))

    @regression("Recordings split by how they arrived (uploaded vs imported) and inflated clips by backend, so a second "
                "backend can be switched or mixed on its own.", "Keep group_tree filing by source_label and by backend before category (core/refs.py).")
    def test_tree_separates_sources_and_backends(self):
        make_mixed()
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "imp.wav", speechish(3.0)), "imported one.", source="import")
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "old.wav", speechish(3.0)), "old inflated.", source="inflated", category="neutral")
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "nocat.wav", speechish(3.0)), "no category.", source="inflated", backend="chatterbox")
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        ids = {n["id"] for n in self.refs.walk(tree)}
        self.assertTrue({"recordings/uploaded", "recordings/imported", "inflated/chatterbox", "inflated/f5_tts",
                         "inflated/unknown", "inflated/unknown/neutral", "inflated/chatterbox/uncategorised"} <= ids)
        node = self.refs.find_node(tree, "inflated/chatterbox/uncategorised")
        self.assertEqual(node["filter"]["category"], "")                       # the table filters blanks, not the word

    def test_mix_weights_follow_what_is_active(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        shares = self.refs.node_shares(tree, w)
        self.assertAlmostEqual(shares["recordings"], 20 / 44, places=2)          # 5 x 4 s vs 8 x 3 s
        self.assertAlmostEqual(shares["inflated"], 24 / 44, places=2)
        self.assertAlmostEqual(shares["inflated/f5_tts"] + shares["inflated/chatterbox"], shares["inflated"])
        self.assertAlmostEqual(sum(shares[n["id"]] for n in self.refs.leaves(tree)), 1.0)

    def test_switched_off_branch_gets_a_sensible_mix_when_edited(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        self.refs.set_active("mix", [r["key"] for r in rows if r["backend"] == "chatterbox"], False)
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        self.assertEqual(w["inflated/chatterbox"], 0.0)
        self.assertEqual(w["inflated/f5_tts"], 1.0)
        w2 = self.refs.set_share(tree, w, "inflated/chatterbox", 0.2)
        shares = self.refs.node_shares(tree, w2)
        self.assertAlmostEqual(shares["inflated/chatterbox"], 0.2, places=2)
        self.assertGreater(shares["inflated/chatterbox/plosives"], 0.0)          # its children were not stuck at zero

    @regression("Changing a parent's mix must scale its children with it and make the other groups take the rest, "
                "not leave the mixes inconsistent.", "Keep set_share working on sibling weights (core/refs.py): children keep their weights, siblings rescale.")
    def test_parent_mix_scales_children_and_siblings(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        before = self.refs.node_shares(tree, w)
        w2 = self.refs.set_share(tree, w, "inflated", 0.20)
        after = self.refs.node_shares(tree, w2)
        self.assertAlmostEqual(after["inflated"], 0.20, places=6)
        self.assertAlmostEqual(after["recordings"], 0.80, places=6)
        ratio = after["inflated"] / before["inflated"]
        for child in ("inflated/chatterbox", "inflated/f5_tts", "inflated/f5_tts/nasals", "inflated/chatterbox/plosives"):
            self.assertAlmostEqual(after[child], before[child] * ratio, places=6, msg=child)      # shrank in proportion
        self.assertAlmostEqual(sum(after[n["id"]] for n in self.refs.leaves(tree)), 1.0)

    def test_child_mix_moves_only_its_siblings(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        before = self.refs.node_shares(tree, w)
        w2 = self.refs.set_share(tree, w, "inflated/chatterbox", before["inflated/chatterbox"] / 2)
        after = self.refs.node_shares(tree, w2)
        self.assertAlmostEqual(after["inflated"], before["inflated"], places=6)          # the parent's share is untouched
        self.assertAlmostEqual(after["recordings"], before["recordings"], places=6)
        self.assertAlmostEqual(after["inflated/chatterbox"], before["inflated/chatterbox"] / 2, places=6)
        self.assertGreater(after["inflated/f5_tts"], before["inflated/f5_tts"])
        # a lone child can only follow its parent
        w3 = self.refs.set_share(tree, w, "recordings/uploaded", 0.1)
        self.assertAlmostEqual(self.refs.node_shares(tree, w3)["recordings/uploaded"], self.refs.node_shares(tree, w3)["recordings"])

    def test_set_share_edge_cases(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        self.assertEqual(self.refs.set_share(tree, w, "", 0.5), w)                         # the root has no siblings
        self.assertEqual(self.refs.set_share(tree, w, "ghost", 0.5), w)
        zero = self.refs.set_share(tree, w, "inflated", 0.0)
        self.assertEqual(self.refs.set_share(tree, zero, "inflated/f5_tts", 0.3), zero)  # parent at 0%: nothing to take from
        full = self.refs.set_share(tree, w, "inflated", 1.5)                               # clamped
        self.assertAlmostEqual(self.refs.node_shares(tree, full)["inflated"], 1.0)

    def test_mix_plan_uses_the_scarcest_group(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.set_share(tree, self.refs.mix_weights(tree), "inflated", 0.5)
        plan = self.refs.mix_plan(tree, w)
        rec = plan["targets"]["recordings/uploaded"]
        inf = sum(v for k, v in plan["targets"].items() if k.startswith("inflated"))
        self.assertAlmostEqual(rec, inf, delta=0.01)                                  # 50/50
        self.assertLessEqual(inf, 24.01)                                              # only 24 s of inflated exist
        capped = self.refs.mix_plan(tree, w, cap_seconds=10)
        self.assertAlmostEqual(capped["total"], 10.0)

    @regression("Each group has a mix; applying it must make the ACTIVE audio follow those shares while keeping the primary on.",
                "Check refs.apply_mix / mix_plan: per-leaf targets = share x total, clips on already are kept first.")
    def test_apply_mix_makes_the_active_audio_follow_it(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        w = self.refs.mix_weights(tree)
        w = self.refs.set_share(tree, w, "inflated", 0.40)
        w = self.refs.set_share(tree, w, "inflated/chatterbox", 0.10)                # 10% chatterbox, 30% f5
        res = self.refs.apply_mix("mix", w)
        rows = self.refs.clip_rows("mix")
        act = [r for r in rows if r["active"]]
        total = sum(r["seconds"] for r in act)
        share = lambda pred: sum(r["seconds"] for r in act if pred(r)) / total
        self.assertAlmostEqual(res["active_seconds"], total, places=3)
        self.assertAlmostEqual(share(lambda r: r["origin"] == "inflated"), 0.40, delta=0.12)
        self.assertAlmostEqual(share(lambda r: r["backend"] == "chatterbox"), 0.10, delta=0.10)
        self.assertTrue(next(r for r in rows if r["primary"])["active"])
        # a group at 0% is switched off entirely
        w0 = self.refs.set_share(self.refs.group_tree(rows), self.refs.mix_weights(self.refs.group_tree(rows)), "inflated", 0.0)
        self.refs.apply_mix("mix", w0)
        self.assertFalse(any(r["active"] for r in self.refs.clip_rows("mix") if r["origin"] == "inflated"))

    def test_apply_mix_respects_a_cap_and_leaves_files_alone(self):
        make_mixed()
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        res = self.refs.apply_mix("mix", self.refs.mix_weights(tree), cap_seconds=15)
        self.assertLess(res["active_seconds"], 15 + 6)                                   # near the cap: whole clips, and every group keeps one
        self.assertGreater(len({r["category"] for r in self.refs.clip_rows("mix") if r["active"] and r["origin"] == "inflated"}), 0)
        self.assertEqual(len(self.refs.clip_rows("mix")), 13)                            # nothing deleted

    def test_long_clips_are_flagged_relative_to_the_set(self):
        make_mixed()
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "huge.wav", speechish(90.0)), "a very long clip.")
        rows = self.refs.clip_rows("mix")
        self.assertGreaterEqual(self.refs.long_threshold(rows), self.refs.LONG_FLOOR_SECONDS)
        s = self.refs.summarize(rows)
        self.assertEqual(s["long"], 1)

    def test_duration_cache_notices_rewritten_audio(self):
        p = write_wav(SANDBOX / "d.wav", speechish(2.0))
        self.assertAlmostEqual(self.refs.clip_seconds(p), 2.0, delta=0.01)
        write_wav(p, speechish(5.0))
        os.utime(p, (time.time() + 5, time.time() + 5))
        self.assertAlmostEqual(self.refs.clip_seconds(p), 5.0, delta=0.01)
        self.assertEqual(self.refs.clip_seconds(SANDBOX / "missing.wav"), 0.0)

    def test_inherited_rows_are_the_parents(self):
        make_mixed("parent")
        make_char("kid", parent="parent")
        self.assertEqual(self.refs.clip_rows("kid"), [])
        self.assertEqual(len(self.refs.inherited_rows("kid")), 13)
        self.assertEqual(self.refs.inherited_rows("parent"), [])

    @regression("Inflated clips lost which engine and run produced them, so Chatterbox and F5 runs could not be compared.",
                "Carry backend/batch from generate_batch -> InflatedCandidate -> importer.stage_inflated -> commit_stage -> add_ref_clip.")
    def test_backend_and_batch_survive_staging_and_commit(self):
        from faily.modules import importer
        from faily.modules.inflation import InflatedCandidate
        make_char("alice")
        wav = write_wav(SANDBOX / "c.wav", speechish(2.0))
        stage = importer.stage_inflated([InflatedCandidate("neutral", "Hello there.", wav, backend="f5_tts", batch="B1")])
        importer.commit_stage(stage, "alice", is_new=False)
        row = self.refs.clip_rows("alice")[-1]
        self.assertEqual((row["origin"], row["category"], row["backend"], row["batch"]), ("inflated", "neutral", "f5_tts", "B1"))

    def test_overlong_clips_are_left_out_of_a_run_only(self):
        from faily.modules.piper import drop_overlong_clips
        make_mixed()
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "huge2.wav", speechish(120.0)), "far too long.")
        chain = C.get_ref_chain("mix")
        kept, dropped = drop_overlong_clips(chain)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(len(kept), len(chain) - 1)
        self.assertEqual(len(self.refs.clip_rows("mix")), 14)                   # nothing was removed or edited
        self.assertEqual(drop_overlong_clips([])[0], [])


class TestProfile(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.core import refs
        from faily.modules import profile
        self.refs, self.profile = refs, profile

    def recs(self, name):
        return [(r["level"], r["text"], r["action"]) for r in self.profile.character_profile(name)["recommendations"]]

    def texts(self, name):
        return " | ".join(t for _, t, _ in self.recs(name))

    def test_unknown_character(self):
        self.assertIsNone(self.profile.character_profile("ghost"))

    def test_no_audio_at_all(self):
        make_char("empty")
        cfg = C.get_character("empty"); cfg.pop("ref_audio"); C._cfg("empty").write_text(json.dumps(cfg))
        self.assertIn("No reference audio yet", self.texts("empty"))
        self.assertEqual(self.profile.character_profile("empty")["details"]["clips"], 0)

    def test_little_data_is_the_first_warning(self):
        make_char("small", refs=2, seconds=4.0)                                # 12 s
        recs = self.recs("small")
        self.assertEqual(recs[0][0], "warn")
        self.assertIn("Only 0.2 min", recs[0][1])
        self.assertEqual(recs[0][2], "references")
        self.assertIsNone(self.profile.character_profile("small")["model"])

    def test_mostly_generated_audio_is_called_out(self):
        make_char("gen", refs=2, seconds=2.0, inflated=0)
        for i in range(20):
            C.add_ref_clip("gen", write_wav(SANDBOX / "_fixtures" / f"g{i}.wav", speechish(5.0, seed=i)), f"line {i}.", source="inflated", category="neutral", backend="f5_tts")
        self.assertIn("is generated", self.texts("gen"))

    def test_missing_transcripts_long_and_inactive_clips(self):
        make_char("messy", refs=2, seconds=4.0)
        C.add_ref_clip("messy", write_wav(SANDBOX / "_fixtures" / "nt.wav", speechish(4.0)), "")
        C.add_ref_clip("messy", write_wav(SANDBOX / "_fixtures" / "lg.wav", speechish(200.0)), "long one.")
        self.refs.set_active("messy", ["refs/ref_001.wav"], False)
        text = self.texts("messy")
        self.assertIn("have no transcript", text)
        self.assertIn("are over", text)
        self.assertIn("switched off for training", text)
        self.assertEqual([r for r in self.recs("messy") if r[1].startswith("1 clip have")][0][2], "qualify")

    def test_recommendations_are_sorted_by_urgency(self):
        make_char("sorted", refs=1, seconds=3.0)
        levels = [lvl for lvl, _, _ in self.recs("sorted")]
        self.assertEqual(levels, sorted(levels, key=["warn", "todo", "info", "ok"].index))

    def _model(self, name, clips_n, accuracy=None):
        from faily.core import piper_models as PM
        from faily.modules import pronunciation
        d = SANDBOX / f"mdl_{name}"
        d.mkdir(exist_ok=True)
        (d / "m.onnx").write_text("x")
        if accuracy is not None:
            (d / "m.score.json").write_text(json.dumps({"accuracy": accuracy, "words_per_sec": 3.1, "sentences": pronunciation._sentences_hash()}))
        return PM.save_model(name, onnx=d / "m.onnx", ckpt=None, meta={
            "epoch": 500, "base_voice_label": "Amy", "clips": {"n": clips_n, "minutes": 12.0}})

    def test_trained_voice_summary(self):
        make_char("voiced", refs=3, seconds=4.0)
        self._model("voiced", clips_n=4, accuracy=0.96)
        p = self.profile.character_profile("voiced")
        self.assertEqual((p["model"]["epoch"], p["model"]["accuracy"]), (500, 0.96))
        self.assertEqual(p["model"]["base_voice"], "Amy")
        self.assertNotIn("Retrain", self.texts("voiced"))
        self.assertNotIn("Pronunciation is weak", self.texts("voiced"))

    def test_retrain_hint_when_the_active_set_moved(self):
        make_char("moved", refs=3, seconds=4.0)
        self._model("moved", clips_n=40)
        self.assertIn("Retrain", self.texts("moved"))
        self.assertEqual([r for r in self.recs("moved") if "Retrain" in r[1]][0][2], "training")

    def test_weak_pronunciation_is_flagged(self):
        make_char("mumbly", refs=3, seconds=4.0)
        self._model("mumbly", clips_n=4, accuracy=0.6)
        self.assertIn("Pronunciation is weak", self.texts("mumbly"))

    def test_variants_are_listed(self):
        make_char("base", refs=1)
        make_char("base-angry", parent="base")
        self.assertEqual(self.profile.character_profile("base")["variants"], ["base-angry"])
        self.assertFalse(self.profile.character_profile("base-angry")["is_base"])

    @regression("The ABOUT page was asked to drop the 'what it can do' capability cards in favour of plain information.",
                "Keep character_profile free of 'capabilities' and about_panel free of the WHAT IT CAN DO section; add facts to 'details' instead.")
    def test_profile_carries_details_not_capabilities(self):
        make_mixed("rich")
        p = self.profile.character_profile("rich")
        self.assertNotIn("capabilities", p)
        d = p["details"]
        self.assertEqual((d["clips"], d["active_clips"]), (13, 13))
        self.assertAlmostEqual(d["median_clip"], 3.0, delta=1.1)
        self.assertAlmostEqual(d["longest_clip"], 4.0, delta=0.1)
        self.assertEqual(d["inflated_by_backend"], {"chatterbox": 3, "f5_tts": 5})
        self.assertEqual(d["inflated_by_category"], {"nasals": 3, "plosives": 5})
        self.assertEqual(d["transcript_share"], 1.0)
        self.assertNotIn("capabilit", Path(ROOT / "faily/ui/tabs/about_panel.py").read_text().lower())

class TestHubHelpers(Sandboxed):
    def setUp(self):
        super().setUp()
        from faily.core import refs
        from faily.ui.tabs import refs_hub, training_data_panel
        self.refs, self.hub, self.panel = refs, refs_hub, training_data_panel

    def test_fmt_minutes(self):
        self.assertEqual(self.hub.fmt_minutes(45), "45 s")
        self.assertEqual(self.hub.fmt_minutes(150), "2.5 min")

    def test_grid_rows_flags_and_labels(self):
        make_mixed()
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "nt.wav", speechish(30.0)), "")
        rows = self.refs.clip_rows("mix")
        out = {r["key"]: r for r in self.hub.grid_rows(rows, long_over=20.0)}
        self.assertTrue(out[self.refs.PRIMARY]["name"].endswith("★"))
        self.assertEqual(out[self.refs.PRIMARY]["source"], "uploaded")
        self.assertEqual(out["refs/ref_013.wav"]["flags"], "LONG NO TEXT")
        inf = next(r for r in out.values() if r["origin"] == "inflated")
        self.assertEqual((inf["category"], inf["backend"], inf["train"], inf["clone"]), ("plosives", "chatterbox", True, True))
        self.assertTrue(inf["url"].startswith("/outputs/characters/mix/refs/"))
        C.add_ref_clip("mix", write_wav(SANDBOX / "_fixtures" / "old.wav", speechish(3.0)), "old.", source="inflated", category="neutral")
        old = self.hub.grid_rows(self.refs.clip_rows("mix"), 20.0)[-1]
        self.assertEqual(old["backend"], "unknown")                              # inflated before backends were recorded

    def test_chart_options(self):
        make_mixed()
        rows = self.refs.clip_rows("mix")
        data = self.refs.breakdown(rows, "source", "minutes", "state")
        v = self.hub.chart_options(data, horizontal=False, measure="minutes", stack="state")
        self.assertEqual(v["xAxis"]["type"], "category")
        self.assertTrue(v["legend"]["show"])
        self.assertTrue(all(s.get("stack") == "total" for s in v["series"]))
        self.assertEqual(v["series"][0]["itemStyle"]["color"], "#f59e0b")           # "active" is amber
        h = self.hub.chart_options(data, horizontal=True, measure="minutes", stack="state")
        self.assertEqual((h["yAxis"]["type"], h["xAxis"]["type"]), ("category", "value"))
        plain = self.hub.chart_options(self.refs.breakdown(rows, "source", "clips"), False, "clips", None)
        self.assertFalse(plain["legend"]["show"])
        self.assertNotIn("stack", plain["series"][0])

    def test_box_helpers_colour_and_fill(self):
        make_mixed()
        self.refs.set_active("mix", [r["key"] for r in self.refs.clip_rows("mix") if r["backend"] == "f5_tts" and r["category"] == "nasals"][:1], False)
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        by = {n["id"]: n for n in self.refs.walk(tree)}
        self.assertEqual(self.panel.node_hue(by["recordings"]), "#f59e0b")
        self.assertEqual(self.panel.node_hue(by["inflated/chatterbox/plosives"]), "#38bdf8")      # categories take their backend's colour
        self.assertEqual(self.panel.node_hue(by["inflated/f5_tts/nasals"]), "#a78bfa")
        self.assertEqual(self.panel.fill_fraction(by["recordings"]), 1.0)
        self.assertAlmostEqual(self.panel.fill_fraction(by["inflated/f5_tts/nasals"]), 2 / 3, places=2)
        bg = self.panel.tank_background(by["inflated/f5_tts/nasals"])
        self.assertIn("linear-gradient(to top", bg)
        self.assertIn("66.7%", bg)
        self.assertIn("rgba(167, 139, 250", bg)
        self.assertIn("100.0%", self.panel.tank_background(by["recordings"]))
        self.assertEqual(self.panel.rgba("#ffffff", 0.5), "rgba(255, 255, 255, 0.50)")
        self.assertIn("inflated › f5_tts › nasals", self.panel.box_tooltip(by["inflated/f5_tts/nasals"]))
        self.assertIn("click to switch", self.panel.box_tooltip(by["recordings"]))
        empty = self.refs.group_tree([])
        self.assertEqual(self.panel.fill_fraction(empty), 0.0)

    def test_toggle_icon_states(self):
        make_mixed()
        self.refs.set_active("mix", [r["key"] for r in self.refs.clip_rows("mix") if r["category"] == "nasals"], False)
        tree = self.refs.group_tree(self.refs.clip_rows("mix"))
        by = {n["id"]: self.panel.toggle_icon(n) for n in self.refs.walk(tree)}
        self.assertEqual(by["inflated/f5_tts/nasals"], "check_box_outline_blank")
        self.assertEqual(by["inflated/f5_tts"], "indeterminate_check_box")          # part of it is on
        self.assertEqual(by["recordings"], "check_box")

    def test_gauge_colour_follows_the_data_amount(self):
        low, mid, good = (self.panel.gauge_html(m) for m in (2, 8, 45))
        self.assertIn("#ef4444", low)
        self.assertIn("#f59e0b", mid)
        self.assertIn("#22c55e", good)
        self.assertIn("10m", good)
        self.assertIn("width:100.0%", self.panel.gauge_html(500))              # never overflows the track


_UI = {}


def _ui_client():
    """A TestClient over a tiny ASGI app serving the real characters tab at /p/<character>."""
    if "client" not in _UI:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from nicegui import ui
        from faily.ui.tabs.characters_tab import build_characters_tab
        app = FastAPI()
        _UI["clients"] = []

        @ui.page("/p/{name}")
        def page(name: str):
            _UI["clients"].append(ui.context.client)
            build_characters_tab(lambda n: None, lambda: None, initial=name)

        @ui.page("/wizard/{name}")
        def wizard(name: str, category: str = "", backend: str = "", resume: str = ""):
            from faily.modules.inflation import load_session, session_dir
            from faily.ui.tabs.inflation_dialog import open_inflation_dialog
            _UI["clients"].append(ui.context.client)
            choice = load_session(session_dir(name)) if resume == "load" else ("discard" if resume == "discard" else None)
            open_inflation_dialog(name, lambda: None, preset={"category": category or None, "backend": backend or None}, resume=choice)

        @ui.page("/training/{name}")
        def training(name: str):
            from faily.ui.tabs.piper_training_dialog import open_training_dialog
            _UI["clients"].append(ui.context.client)
            open_training_dialog(name, lambda: None)

        @ui.page("/clipeditor")
        def clipeditor():
            from faily.ui.tabs.qualify_sections import ClipEditor
            _UI["clients"].append(ui.context.client)
            clip, sug = _UI["editor_case"]
            _UI["editor"] = ClipEditor(clip, sug)

        @ui.page("/progress")
        def progress():
            from faily.ui.training_charts import history_chart
            _UI["clients"].append(ui.context.client)
            _UI["update_chart"] = history_chart(_UI.get("history") or {}, mark_epoch=2009)

        ui.run_with(app, storage_secret="faily-test")
        _UI["client"] = TestClient(app)
    return _UI["client"]


class TestQualifyEditorUi(Sandboxed):
    """The qualify screen's per-clip sections (ui/tabs/qualify_sections.py), rendered server-side."""

    def render(self, sug, *, source="", transcript="Hello there, how are you doing today?"):
        from faily.modules import qualify as K
        audio = write_wav(P.CHARACTERS_DIR / "alice" / "refs" / "c1.wav", speechish(4.0))
        _UI.setdefault("clients", [])
        _UI["editor_case"] = (K.Clip("refs/c1.wav", audio, transcript, source), sug)
        _ui_client()
        _UI["editor_case"] = (K.Clip("refs/c1.wav", audio, transcript, source), sug)
        self.assertEqual(_ui_client().get("/clipeditor").status_code, 200)
        return _UI["editor"], _UI["clients"][-1]

    def expansions(self, client):
        from nicegui import ui
        return [e for e in client.elements.values() if isinstance(e, ui.expansion)]

    def test_every_characteristic_is_there_and_collapsed_when_fine(self):
        from nicegui import ui
        ed, client = self.render({})                       # no checks ran at all
        self.assertEqual(set(ed.use), {"volume", "trim", "slices", "transcript"})
        self.assertTrue(all(not e.value for e in self.expansions(client)))      # nothing suggested: all collapsed
        self.assertTrue(all(not cb.value for cb in ed.use.values()))            # and nothing ticked
        texts = [e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str)]
        self.assertIn("not checked", texts)
        self.assertEqual(ed.ctl["text"].value, "Hello there, how are you doing today?")   # editable anyway
        self.assertEqual(ed.audio_args(), (0.0, 0.0, None, ()))
        self.assertIsNone(ed.transcript())

    def test_an_issue_opens_and_ticks_only_its_section(self):
        sug = {"volume": {"issues": ["6.0 dB too quiet"], "gain_db": 6.0, "level_db": -32, "target_db": -26, "peak": 0.2},
               "transcript": {"issues": [], "wer": 0.0, "suggested": "Hello there, how are you doing today?"}}
        ed, client = self.render(sug)
        opened = [e for e in self.expansions(client) if e.value]
        self.assertEqual(len(opened), 1)
        self.assertTrue(ed.use["volume"].value)
        self.assertFalse(ed.use["transcript"].value)
        self.assertEqual(ed.audio_args()[0], 6.0)

    @regression("An inflated clip whose words matched its script showed no text box, so its transcript couldn't be edited.",
                "Keep qualify_sections.ClipEditor giving every clip an editable TRANSCRIPT/SCRIPT section.")
    def test_a_matching_generated_clip_can_still_have_its_text_edited(self):
        audit = {"events": [], "mute": [], "issues": [], "snr_db": 30.0, "recommend_delete": False,
                 "words": {"kind": "ok", "heard": "Hello there, how are you doing today?"}}
        ed, client = self.render({"artifacts": audit}, source="inflated")
        self.assertFalse(ed.use["transcript"].value)
        ed.ctl["text"].value = "Hello there, how are you doing now?"
        self.assertTrue(ed.use["transcript"].value)                            # editing ticks it
        self.assertEqual(ed.transcript(), "Hello there, how are you doing now?")

    def test_new_slice_by_dragging_and_adjusting_its_edges(self):
        from nicegui import ui
        from nicegui.events import GenericEventArguments
        ed, client = self.render({})
        canvas = next(e for e in client.elements.values() if isinstance(e, ui.interactive_image))
        new_btn = next(e for e in client.elements.values() if isinstance(e, ui.button) and e.text == "NEW SLICE")
        new_btn._event_listeners and [l.handler(GenericEventArguments(sender=new_btn, client=client, args={}))
                                      for l in new_btn._event_listeners.values() if l.type == "click"]

        def mouse(kind, x):
            for l in canvas._event_listeners.values():
                if l.type == "mouse":
                    l.handler(GenericEventArguments(sender=canvas, client=client,
                                                    args={"mouse_event_type": kind, "image_x": x, "image_y": 30}))
        mouse("mousedown", 250)                                                  # 1/4 of the way in
        mouse("mouseup", 500)                                                    # to halfway: 1.0 - 2.0 s of 4 s
        self.assertTrue(ed.use["slices"].value)
        (a, b), = ed.ctl["slices"].ranges()
        self.assertAlmostEqual(a, 1.0, delta=0.02)
        self.assertAlmostEqual(b, 2.0, delta=0.02)
        self.assertEqual(ed.audio_args()[3], ((a, b),))
        rng = [e for e in client.elements.values() if isinstance(e, ui.range) and e.props.get("max") == 4.0][-1]
        rng.value = {"min": 1.2, "max": 1.6}                                     # drag its edges
        self.assertEqual(ed.ctl["slices"].ranges(), [(1.2, 1.6)])
        mouse("mousedown", 900); mouse("mouseup", 950)                           # not in NEW SLICE mode: ignored
        self.assertEqual(len(ed.ctl["slices"].ranges()), 1)

    def test_every_clip_gets_the_platter_score_rose(self):
        audit = {"events": [], "mute": [], "issues": [], "snr_db": 30.0, "recommend_delete": False,
                 "words": {"kind": "ok", "heard": "x"}}
        fit = {"clarity": 90.0, "match": 70.0, "melody": 40.0, "sibilance": 60.0, "pitch": 80.0, "pace": 50.0,
               "creak": 100.0, "accent": 30.0, "overall": 64.0}
        acc = {"flags": ["“ten / when” sound like “tin / win” — the pin–pen merger (Southern / Appalachian)"],
               "measured": 2, "score": 30.0, "ref_label": "Amy", "words": ["TEN", "IS"],
               "rows": {"pinpen": {"value": 10.0, "ref": 250.0, "flag": "x"}, "price": {"value": None, "ref": None, "flag": None}}}
        sc = {"fit": fit, "summary": {"cer": 4.0}, "issues": [], "inflated": True, "accent": acc, "target": {}}
        ed, client = self.render({"artifacts": audit, "scores": sc}, source="inflated")
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        for want in ("SCORES", "overall 64 · accent: 1 flagged", "CLARITY", "ACCENT", "PIN–PEN",
                     "Marker words in this line: ten, is"):
            self.assertIn(want, texts)
        self.assertNotIn("scores", ed.use)                                  # information only: nothing to apply
        rec = {**sc, "inflated": False, "accent": None, "fit": {**fit, "accent": None}}
        ed2, client2 = self.render({"scores": rec})                         # a recording: scores, no accent check
        t2 = " ".join(e.text for e in client2.elements.values() if isinstance(getattr(e, "text", None), str))
        self.assertIn("A recording: scored for information", t2)
        self.assertNotIn("Marker words in this line", t2)

    def test_found_noises_become_adjustable_slices(self):
        from faily.modules.inflation_audit import Event
        audit = {"events": [Event(1.0, 1.3, "breath", -20.0, "inside"), Event(2.5, 2.6, "click", -10.0, "inside")],
                 "mute": [(1.0, 1.3), (2.5, 2.6)], "issues": [], "snr_db": 30.0, "recommend_delete": False}
        ed, client = self.render({"artifacts": audit})                          # a recording: breaths start unticked
        self.assertTrue(ed.use["slices"].value)
        self.assertEqual(ed.ctl["slices"].ranges(), [(2.5, 2.6)])
        self.assertEqual(len(ed.ctl["slices"].slices), 2)


class TestAccent(unittest.TestCase):
    """modules/accent.py: vowel / r / s markers vs a General American reference."""

    def setUp(self):
        from faily.modules import accent as A
        self.A = A

    def test_the_marker_sentence_has_every_marker(self):
        words = set(self.A._words(self.A.MARKER_LINE))
        for k in self.A.MARKERS:
            self.assertTrue(any(self.A.is_marker(w, k) for w in words), k)
        self.assertTrue(words & self.A.MARKERS["pinpen"]["kit"])

    def test_lisp_marker_finds_s_words_and_a_th_like_s_is_flagged(self):
        """S -> TH LISP: the s's hiss centre (2-8 kHz) of a word starting with s. Synthetic hiss: an s sits near
        6.5 kHz, a th lower; sh / sure words aren't s words; a low centre flags against the reference."""
        import numpy as np
        A, sr = self.A, 24000
        for w in ("SAY", "SO", "SUNNY", "STREET", "SEVEN"):
            self.assertIsNotNone(A.match(w, "lisp"), w)
        for w in ("SHE", "SURE", "SCHOOL", "CAR"):
            self.assertIsNone(A.match(w, "lisp"), w)
        rng = np.random.default_rng(0)

        def clip(lo, hi):
            n = int(0.15 * sr)
            X = np.fft.rfft(rng.normal(size=n))
            f = np.fft.rfftfreq(n, 1 / sr)
            X[(f < lo) | (f > hi)] = 0
            vowel = 0.1 * np.sin(2 * np.pi * 150 * np.arange(6000) / sr)
            return np.concatenate([np.zeros(2400), 0.2 * np.fft.irfft(X, n), vowel, np.zeros(2400)])

        s_hz = A.sibilant_centroid(clip(5000, 10000), sr, 0.0, 0.4)
        th_hz = A.sibilant_centroid(clip(1500, 6000), sr, 0.0, 0.4)
        self.assertGreater(s_hz, 5500)
        self.assertLess(th_hz, 4600)
        self.assertIsNone(A.sibilant_centroid(np.zeros(sr), sr, 0.0, 0.4))           # no hiss -> not measured
        ref = {"lisp": {"value": 6300.0, "n": 3}}
        self.assertTrue(A.compare({"lisp": {"value": th_hz, "n": 3}}, ref)["flags"])
        self.assertFalse(A.compare({"lisp": {"value": s_hz, "n": 3}}, ref)["flags"])
        self.assertLess(A.score({"lisp": {"value": th_hz, "n": 3}}, ref)["markers"]["lisp"], 50)

    def test_r_dip_is_compared_on_the_same_words(self):
        """The r dip depends on the word (car ~500, here ~900 for one clean voice): a clip whose r words were
        car/far must not be flagged against a reference median dominated by `here`."""
        A = self.A
        base = A.summarize([{"r": [500.0, 900.0, 880.0], "rw": [["CAR", 500.0], ["HERE", 900.0], ["HERE", 880.0]]}])
        clip = A.summarize([{"r": [480.0, 500.0], "rw": [["CAR", 480.0], ["FAR", 500.0]]}])
        self.assertEqual(A.compare(clip, base)["flags"], [])                       # pooled medians: 490 / 880 = 0.56 would flag
        pooled = {"r": {"value": base["r"]["value"], "n": 3}}                      # a reference without per-word values
        self.assertTrue(A.compare(clip, pooled)["flags"])
        weak = A.summarize([{"r": [150.0, 200.0], "rw": [["CAR", 150.0], ["FAR", 200.0]]}])
        self.assertTrue(A.compare(weak, base)["flags"])                            # a really weak r still flags

    def ref(self, **over):
        base = {"price": 600.0, "face": 500.0, "r": 750.0, "pinpen": 250.0, "mouth": 1600.0}
        base.update(over)
        return {k: {"value": v, "n": 3} for k, v in base.items()}

    def test_distance_score_is_two_sided_and_punishes_takes_that_disagree(self):
        """ACCENT = per-clip distance from the target in ANY direction: three takes drifting different ways
        score lower than three takes all slightly off, even when their median sits on the target."""
        src = {k: dict(v, n=10, spread=0.0) for k, v in self.ref().items()}
        tgt = self.A.targets(src, None)
        self.assertTrue(all(t["from"] == "recordings" for t in tgt.values()))
        on = self.A.distance_score([{"face": 500.0}] * 3, tgt)
        self.assertEqual(on["score"], 100.0)
        above = self.A.distance_score([{"face": 500.0 + self.A.FLAG_AT["face"]}], tgt)["score"]
        below = self.A.distance_score([{"face": 500.0 - self.A.FLAG_AT["face"]}], tgt)["score"]
        self.assertEqual((above, below), (50.0, 50.0))                     # a flag-width either way
        steady = self.A.distance_score([{"face": 500.0 + 40}] * 3, tgt)["score"]
        mixed = self.A.distance_score([{"face": 500.0}, {"face": 500.0 + 150}, {"face": 500.0 - 150}], tgt)["score"]
        self.assertGreater(steady, mixed)                                  # mean of clips, not the median

    def test_target_uses_recordings_only_where_they_show_the_marker(self):
        src = {"price": {"value": 40.0, "n": 30, "spread": 10.0}, "pinpen": {"value": 120.0, "n": 1, "spread": None}}
        base = {"price": {"value": 600.0, "n": 4}, "pinpen": {"value": 250.0, "n": 2}}
        t = self.A.targets(src, base)
        self.assertEqual((t["price"]["from"], t["price"]["value"]), ("recordings", 40.0))   # flat glide is hers
        self.assertEqual((t["pinpen"]["from"], t["pinpen"]["value"]), ("base voice", 250.0))  # 1 word isn't enough
        self.assertNotIn("face", t)

    def test_flags_fire_only_past_their_thresholds(self):
        same = self.A.compare(self.ref(), self.ref(), "Amy")
        self.assertEqual((same["flags"], same["measured"]), ([], 5))
        cases = {"price": {"price": 100.0}, "face": {"face": 600.0}, "r": {"r": 200.0},
                 "pinpen": {"pinpen": 20.0}, "mouth": {"mouth": 1850.0}}
        for k, over in cases.items():
            got = self.A.compare(self.ref(**over), self.ref(), "Amy")
            self.assertEqual([m for m, r in got["rows"].items() if r["flag"]], [k], k)
            self.assertIn("Amy", got["flags"][0])
        mild = self.A.compare(self.ref(price=450.0, face=550.0, r=600.0, pinpen=150.0, mouth=1700.0), self.ref())
        self.assertEqual(mild["flags"], [])                                # inside the normal spread of two voices
        self.assertEqual(self.A.compare(None, self.ref())["measured"], 0)

    @regression("~13% of eg2's F5 clips were flagged from single-line noise (a -577 Hz 'glide'; the base voice's own "
                "'I' gliding only 52 Hz on that line).",
                "Keep accent.PLAUSIBLE (impossible values = not measured) and MIN_REF (skip a marker the reference doesn't show).")
    def test_tracking_slips_and_weak_references_are_not_flagged(self):
        slip = self.A.compare(self.ref(price=-577.0), self.ref(), "Amy")
        self.assertEqual(slip["flags"], [])
        self.assertIsNone(slip["rows"]["price"]["flag"])
        weak = self.A.compare(self.ref(price=10.0), self.ref(price=52.0), "Amy")      # the reference barely glides
        self.assertEqual(weak["flags"], [])
        self.assertEqual(weak["measured"], 4)

    def test_audit_skips_lines_without_markers_and_a_missing_base_voice(self):
        from faily.modules import piper
        with mock.patch.object(piper, "sample_ready", lambda k: False):
            got = self.A.audit_clips([("a", Path("x.wav"), "Why would I buy it today?")])
        self.assertIn("isn't downloaded", got["a"]["skipped"])
        with mock.patch.object(piper, "sample_ready", lambda k: True), \
                mock.patch.object(self.A, "check_clip", lambda *a, **k: None):
            got = self.A.audit_clips([("b", Path("x.wav"), "Nothing to see in this one.")])
        self.assertEqual(got["b"], {"skipped": "no marker words in this line"})

    def test_qualify_headline_and_attention_follow_the_scores(self):
        from faily.ui.tabs import qualify_dialog as QD
        from faily.modules import qualify as K
        clip = K.Clip("x", Path("x.wav"), "Why would I buy it?", "inflated")
        flagged = {"scores": {"inflated": True, "fit": {"overall": 80.0},
                              "accent": {"flags": ["the pin–pen merger"], "rows": {}, "measured": 3}}}
        self.assertIn("accent: 1 marker flagged", QD._headline(flagged, clip, False))
        self.assertTrue(QD._needs_attention(flagged))
        low = {"scores": {"inflated": True, "fit": {"overall": 31.0}, "accent": {"flags": []}}}
        self.assertIn("low fit (31)", QD._headline(low, clip, False))
        self.assertTrue(QD._needs_attention(low))
        self.assertFalse(QD._needs_attention({"scores": {"inflated": True, "fit": {"overall": 80.0}, "accent": {"flags": []}}}))
        recording = {"scores": {"inflated": False, "fit": {"overall": 20.0}, "accent": None}}
        self.assertFalse(QD._needs_attention(recording))                  # the yardstick itself: information only
        self.assertFalse(QD._needs_attention({"scores": {"skipped": "couldn't measure"}}))

    def test_the_qualify_rose_gives_every_score_an_equal_slice(self):
        import inspect
        from faily.ui import platter_palette as PP
        from faily.ui.tabs import qualify_dialog as QD, qualify_sections as QS
        self.assertIn("weights=PP.EQUAL_WEIGHTS", inspect.getsource(QD.open_qualify_dialog))
        self.assertIn("weights=PP.EQUAL_WEIGHTS", inspect.getsource(QS.ClipEditor._scores))
        svg = PP.rose_svg({k: 60.0 for k in PP.EQUAL_WEIGHTS}, 96, weights=PP.EQUAL_WEIGHTS)
        self.assertEqual(svg.count("<title>"), 8)                          # all eight, even if some have no lights

    def test_staged_clips_are_scored_against_the_character_they_join(self):
        import inspect
        from faily.ui.tabs import qualify_dialog as QD
        src = inspect.getsource(QD.open_qualify_dialog)
        self.assertIn('target_char = (staging or {}).get("target") or char_name', src)
        self.assertIn("SP.score_clips(target_char,", src)

    def test_score_clips_measures_like_a_platter_node(self):
        from faily.modules import sample_platter as SP
        meas = {"ltas": list(np.linspace(-1, 1, 64)), "dur": 2.0, "words": 5, "pitch": 250.0, "pitch_range": 5.0,
                "creak": 0.0, "cer": 4.0, "sib": -9.0, "clip_frac": 0.0}
        target = {"ltas": list(np.linspace(-1, 1, 64)), "pitch": 250.0, "pitch_range": 5.0, "wps": 2.5, "sib": -9.0,
                  "creak": 0.0, "cer": 30.0, "match_ceiling": 99.0}
        with mock.patch.object(SP, "measure_clip", lambda p, t, with_clarity=True: dict(meas)), \
                mock.patch.object(SP, "target_metrics", lambda c, use_cache=True: target), \
                mock.patch.object(self.A, "reference_voice", lambda: (Path("ref.onnx"), "Amy")), \
                mock.patch.object(self.A, "check_clip", lambda *a, **k: {"flags": [], "rows": {}, "measured": 4, "score": 40.0}):
            got = SP.score_clips("alice", [("a", Path("a.wav"), "Why would I buy it?", True),
                                           ("b", Path("b.wav"), "A real recording.", False)])
        self.assertEqual(got["a"]["fit"]["accent"], 40.0)                 # inflated: accent scored
        self.assertIsNone(got["b"]["accent"])                             # a recording: no accent
        self.assertIsNone(got["b"]["fit"]["accent"])
        self.assertGreater(got["b"]["fit"]["overall"], got["a"]["fit"]["overall"])   # the accent pulled a down
        self.assertIn("ltas", got["a"]["summary"])                         # kept, so a remembered score can be re-fitted
        refit = SP.refit_clip_score(dict(got["a"]), target, {**{k: 0.0 for k in SP.FIT_WEIGHTS}, "accent": 1.0})
        self.assertEqual(refit["fit"]["overall"], 40.0)                     # new weights, no re-measuring
        with mock.patch.object(SP, "measure_clip", mock.Mock(side_effect=RuntimeError("boom"))), \
                mock.patch.object(SP, "target_metrics", lambda c, use_cache=True: target), \
                mock.patch.object(self.A, "reference_voice", lambda: None):
            self.assertIn("boom", SP.score_clips("alice", [("c", Path("c.wav"), "x y z", True)])["c"]["skipped"])

    def test_accent_score_counts_only_drift_toward_an_accent(self):
        same = self.A.score(self.ref(), self.ref())
        self.assertEqual(same["score"], 100.0)
        more_american = self.A.score(self.ref(price=900.0, r=1000.0, pinpen=350.0, face=450.0, mouth=1500.0), self.ref())
        self.assertEqual(more_american["score"], 100.0)                  # moving away from an accent costs nothing
        at_flag = self.A.score(self.ref(pinpen=250.0 * self.A.FLAG_AT["pinpen"]), self.ref())   # exactly at the flag line
        self.assertAlmostEqual(at_flag["markers"]["pinpen"], 50.0, delta=0.5)
        merged = self.A.score(self.ref(pinpen=-20.0, price=60.0), self.ref())
        self.assertEqual((merged["markers"]["pinpen"], merged["markers"]["price"]), (0.0, 0.0))
        self.assertAlmostEqual(merged["score"], 60.0)                    # 3 clean markers of 5
        self.assertIsNone(self.A.score(None, self.ref())["score"])
        self.assertNotIn("price", self.A.score(self.ref(), self.ref(price=40.0))["markers"])   # weak reference: skipped

    def test_platter_fit_includes_accent_vs_the_base_voice(self):
        from faily.modules import sample_platter as SP
        st = SP.new_state("x", "quick", [SP._config("chatterbox", 0.3, 0.5)], [])
        c = st["configs"][0]
        c.update(status="done", clips=[{"line": 0, "path": "a.wav", "issues": []}], summary={"cer": 3.0},
                 accent=self.ref(pinpen=-20.0))
        st["base"] = {"accent": self.ref(), "label": "Amy"}
        SP.refit(st)
        self.assertEqual(c["fit"]["accent"], 80.0)                        # 4 clean markers, pin-pen merged
        st["base"] = None
        SP.refit(st)
        self.assertIsNone(c["fit"]["accent"])                             # no reference: left out, not zeroed

    def test_every_word_with_day_in_it_is_measured_on_its_day_part(self):
        for w in ("DAY", "TODAY", "YESTERDAY", "SUNDAY", "DAYS", "BIRTHDAY"):
            self.assertTrue(self.A.is_marker(w, "face"), w)
        self.assertFalse(self.A.is_marker("DAISY", "face"))
        self.assertTrue(self.A.has_markers("We met yesterday."))
        t = np.arange(30) * 0.01
        F = np.tile([300.0, 1800.0, 2700.0], (30, 1))
        F[20:, 0] = 800.0                                                  # only the last third ("…day") is open
        got = self.A.marker_values(t, F, [("YESTERDAY", 0.0, 0.29)])
        self.assertEqual(got["face"], [800.0])                             # measured on the "day", not "yester"
        whole = self.A.marker_values(t, F, [("DAY", 0.0, 0.29)])
        self.assertEqual(whole["face"], [300.0])                           # a plain "day" uses the whole word

    def test_word_rules_cover_everyday_sentences(self):
        m = self.A.match
        self.assertEqual(m("NEVER", "r"), (0.0, 1.0))                     # any word ending in r / re
        self.assertEqual(m("CARE", "r"), (0.0, 1.0))
        self.assertAlmostEqual(m("TONIGHT", "price")[0], 3 / 7)           # measured on the "igh"
        self.assertIsNotNone(m("AROUND", "mouth"))
        self.assertIsNotNone(m("WITHOUT", "mouth"))
        self.assertIsNone(m("SHOW", "mouth"))                              # "ow" isn't MOUTH (show, know)
        self.assertIsNotNone(m("WENT", "pinpen"))
        self.assertTrue(self.A.has_markers("I never said that."))

    def test_low_accent_scores_are_recommended_for_deletion(self):
        from faily.modules import sample_platter as SP
        inflated = lambda score: {"inflated": True, "accent": {"score": score, "flags": []}, "fit": {"overall": 80.0}}
        self.assertEqual(SP.accent_delete(inflated(70.0)), 70.0)
        self.assertIsNone(SP.accent_delete(inflated(90.0)))
        self.assertIsNone(SP.accent_delete(inflated(None)))
        self.assertIsNone(SP.accent_delete({**inflated(50.0), "inflated": False}))    # recordings: never
        from faily.ui.tabs import qualify_dialog as QD
        from faily.modules import qualify as K
        clip = K.Clip("x", Path("x.wav"), "Why?", "inflated")
        self.assertIn("accent drift (70/100) — delete?", QD._headline({"scores": inflated(70.0)}, clip, False))
        self.assertTrue(QD._needs_attention({"scores": inflated(70.0)}))

    def test_pin_pen_is_the_gap_between_the_two_vowel_groups(self):
        got = self.A.summarize([{"pinpen": [700.0, 720.0], "kit": [500.0], "price": [], "face": [], "r": [], "mouth": []}])
        self.assertEqual(got["pinpen"]["value"], 210.0)
        self.assertIsNone(self.A.summarize([{"pinpen": [700.0], "kit": []}])["pinpen"]["value"])

    def test_praat_recovers_the_formants_of_a_synthetic_vowel(self):
        from scipy.signal import lfilter
        sr, f0 = 22050, 220.0
        src = np.zeros(int(0.6 * sr)); src[:: int(sr / f0)] = 1.0
        x = src
        for fc, bw in ((700, 80), (1200, 90), (2600, 120), (3600, 150), (4500, 200)):   # an "ah"-ish vowel, F1-F5
            r = np.exp(-np.pi * bw / sr); th = 2 * np.pi * fc / sr
            x = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)
        t, F = self.A.formant_track(x / np.abs(x).max() * 0.5, sr)
        F = F[np.all(np.isfinite(F), axis=1)]
        self.assertGreater(len(F), 20)
        for got, want in zip(np.median(F, axis=0), (700, 1200, 2600)):
            self.assertLess(abs(got - want) / want, 0.15, (got, want))

    def test_every_new_platter_gets_the_accent_line_once(self):
        from faily.modules import sample_platter as SP
        st = SP.new_state("x", "quick", [], [{"category": "conversation", "text": "Hello there."}])
        self.assertEqual([l["text"] for l in st["lines"]][-1], self.A.MARKER_LINE)
        again = SP.new_state("x", "quick", [], st["lines"])
        self.assertEqual(sum(1 for l in again["lines"] if l.get("marker")), 1)


class TestQualifyVolume(unittest.TestCase):
    def test_loud_clips_are_turned_down_sooner_and_further(self):
        from faily.modules import qualify as K
        x = speechish(3.0, level=0.3)
        with tempfile.TemporaryDirectory() as d:
            path = write_wav(Path(d) / "c.wav", x)
            level = K.speech_rms_db(*K._read(path))
            got = K.analyze_volume(path, level - 4.5)                 # 4.5 dB too loud: flagged now (was 5 dB)
            self.assertTrue(got["issues"])
            self.assertAlmostEqual(got["gain_db"], -4.5 * K.REDUCE_FACTOR, delta=0.15)   # 25% further
            quiet = K.analyze_volume(path, level + 4.5)               # too quiet keeps its 5 dB threshold
            self.assertFalse(quiet["issues"])


class TestCutOffEndings(unittest.TestCase):
    """Generated clips whose last word is chopped (F5 sizes its output too short)."""

    @staticmethod
    def speech(sr=22050, decay=True):
        x = speechish(2.0, sr=sr, level=0.3, seed=4)
        if decay:                                       # a natural ending: fade to near silence, then a little room
            n = int(0.25 * sr)
            x[-n:] *= np.linspace(1, 0, n) ** 3
            x = np.concatenate([x, np.zeros(int(0.15 * sr), dtype=x.dtype)])
        return x

    def test_detects_a_clip_that_stops_mid_sound(self):
        from faily.modules import autoqualify as AQ
        self.assertIsNotNone(AQ.ends_cut_off(self.speech(decay=False), 22050))
        self.assertIsNone(AQ.ends_cut_off(self.speech(decay=True), 22050))
        self.assertIsNone(AQ.ends_cut_off(np.zeros(100, dtype=np.float32), 22050))   # too short to judge

    @regression("30 of 52 of eg2's F5 clips ended mid-word: F5 sizes its output from the reference's speaking rate, "
                "and our trimmed, chained references make it guess too short.",
                "Keep vc._f5_infer regenerating a take that autoqualify.ends_cut_off flags, with fix_duration stretched.")
    def test_f5_regenerates_a_take_that_ends_mid_word(self):
        from faily.modules import vc
        calls = []
        cut, whole = self.speech(decay=False), self.speech(decay=True)

        class FakeF5:
            def infer(self, **kw):
                calls.append(kw.get("fix_duration"))
                return (cut if len(calls) == 1 else whole), 22050, None
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(vc.manager, "load", lambda key, fn: FakeF5()), \
                mock.patch.object(vc, "_f5_ref_seconds", lambda p, t: 5.0):
            out = Path(d) / "o.wav"
            vc._f5_infer("Hello there.", Path("ref.wav"), out, 32, 1.0, "ref text")
            got, _ = sf.read(str(out))
        self.assertEqual(calls[0], None)                                    # first take: F5's own estimate
        self.assertAlmostEqual(calls[1], 5.0 + 2.0 * vc.F5_RETRY_STRETCH[0], places=3)   # then 25% more time
        self.assertEqual(len(calls), 2)                                     # stopped once it ended cleanly
        self.assertEqual(len(got), len(whole))

    def test_auto_qualify_rejects_cut_off_generated_clips(self):
        import inspect
        from faily.modules import autoqualify as AQ
        src = inspect.getsource(AQ.analyze_clip)
        self.assertIn("ends_cut_off(mono, sr)", src)
        self.assertIn("not recording", src)                                  # never for a person's recording
        self.assertIn('"cut off" in an.reasons[0]', inspect.getsource(AQ.refine_audits))


class TestQualifyCache(Sandboxed):
    """modules/qualify_cache.py: a second QUALIFY run only checks new or changed clips."""

    def test_remembered_until_the_clip_changes(self):
        from faily.modules import qualify as K, qualify_cache as QC
        from faily.modules.inflation_audit import Event
        make_char("alice")
        a = write_wav(P.CHARACTERS_DIR / "alice" / "refs" / "a.wav", speechish(2.0))
        b = write_wav(P.CHARACTERS_DIR / "alice" / "refs" / "b.wav", speechish(2.0, seed=2))
        clips = {"refs/a.wav": K.Clip("refs/a.wav", a, "Hello there.", "inflated"),
                 "refs/b.wav": K.Clip("refs/b.wav", b, "Fine thanks.", "inflated")}
        cache = QC.load("alice")
        have, todo = QC.split(cache, "artifacts", clips)
        self.assertEqual((have, todo), ({}, set(clips)))                     # first run: everything
        audit = {"events": [Event(0.5, 0.8, "breath", -20.0, "inside")], "mute": [(0.5, 0.8)], "words": None}
        QC.store(cache, "artifacts", clips, todo, {"refs/a.wav": audit})       # b: checked, nothing to report
        QC.save("alice", cache)
        have, todo = QC.split(QC.load("alice"), "artifacts", clips)
        self.assertEqual(todo, set())                                        # second run: nothing to check
        self.assertEqual(list(have), ["refs/a.wav"])
        self.assertIsInstance(have["refs/a.wav"]["events"][0], Event)        # events come back as Events
        self.assertEqual(have["refs/a.wav"]["events"][0].kind, "breath")
        time.sleep(0.01)
        write_wav(a, speechish(2.5))                                         # a was fixed (ACCEPT rewrote it)
        clips["refs/b.wav"] = K.Clip("refs/b.wav", b, "Fine, thank you.", "inflated")   # b re-transcribed
        clips["refs/c.wav"] = K.Clip("refs/c.wav", write_wav(P.CHARACTERS_DIR / "alice" / "refs" / "c.wav",
                                                             speechish(1.0)), "New one.", "inflated")
        have, todo = QC.split(QC.load("alice"), "artifacts", clips)
        self.assertEqual(todo, set(clips))                                   # changed, re-transcribed, new
        cache = QC.load("alice")
        QC.store(cache, "artifacts", {"refs/c.wav": clips["refs/c.wav"]}, {"refs/c.wav"}, {})
        self.assertEqual(list(cache["passes"]["artifacts"]), ["refs/c.wav"])  # entries for gone clips are dropped
        QC.forget("alice")
        self.assertEqual(QC.load("alice")["passes"], {})

    def test_qualify_reuses_remembered_results(self):
        import inspect
        from faily.ui.tabs import qualify_dialog as QD
        src = inspect.getsource(QD.open_qualify_dialog)
        for want in ('cached("transcript"', 'cached("artifacts"', 'cached("scores"', "SP.refit_clip_score",
                     "Check every clip again"):
            self.assertIn(want, src)


class TestHubUi(Sandboxed):
    """Renders the real tab server-side and presses its buttons (no browser: JS-only parts such as the
    table's selection toolbar are not exercised)."""

    def setUp(self):
        super().setUp()
        from faily.core import refs
        self.refs = refs

    def render(self, name):
        resp = _ui_client().get(f"/p/{name}")
        self.assertEqual(resp.status_code, 200)
        return resp.text, _UI["clients"][-1]

    def buttons(self, client):
        from nicegui import ui
        return [e for e in client.elements.values() if isinstance(e, ui.button)]

    def press(self, client, button):
        from nicegui import events
        for listener in list(button._event_listeners.values()):
            if listener.type == "click":
                events.handle_event(listener.handler, events.ClickEventArguments(sender=button, client=client))

    def active(self, name):
        return {r["key"]: r["active"] for r in self.refs.clip_rows(name)}

    @regression("The REFERENCES, ABOUT and TRAINING tabs must build for a base character and for a variant.",
                "Run the tab server-side and read the traceback in the 500 response; the failing element is in "
                "ui/tabs/refs_hub.py, about_panel.py, training_data_panel.py or characters_tab.py.")
    def test_detail_panels_render_for_base_and_variant(self):
        make_mixed("alice")
        make_char("alice-calm", parent="alice")
        html, _ = self.render("alice")
        for needle in ("WHERE IT NEEDS WORK", "BREAKDOWN", "GROUPS", "QUALIFY DATA", "INFLATE DATA",
                       "SELECT SHOWN", "TRAINING DATA", "MANAGE IN REFERENCES"):
            self.assertIn(needle, html, needle)
        html, _ = self.render("alice-calm")
        self.assertIn("come from alice", html)

    def test_training_tab_no_longer_has_the_old_controls(self):
        make_mixed("alice")
        html, _ = self.render("alice")
        for gone in ("TRAIN ON", "UNUSUALLY LONG REFERENCE CLIPS", "Optional — inflate the reference data", "Before training — check"):
            self.assertNotIn(gone, html, gone)

    # element lookup helpers ------------------------------------------------
    def labels(self, client, text, cls=None):
        from nicegui import ui
        return [e for e in client.elements.values()
                if isinstance(e, ui.label) and e.text == text and (cls is None or cls in " ".join(e._classes))]

    def card_of(self, client, text):
        """The hub's group card whose title is `text` (title label -> its row -> the card)."""
        lbl = next(l for l in self.labels(client, text, "truncate") if "w-32" not in " ".join(l._classes))
        return lbl.parent_slot.parent.parent_slot.parent

    def select(self, client, card):
        from nicegui import events
        for l in list(card._event_listeners.values()):
            if l.type == "click":
                events.handle_event(l.handler, events.GenericEventArguments(sender=card, client=client, args={}))

    def chart(self, client):
        from nicegui import ui
        return next(e for e in client.elements.values() if isinstance(e, ui.echart) and "xAxis" in e.options)

    def title(self, client):
        return next(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str) and e.text.startswith("BREAKDOWN"))

    def series_total(self, client):
        return sum(sum(s["data"]) for s in self.chart(client).options["series"])


    @regression("Clicking a group must pull up only that group's data in the breakdown chart, with a title saying what is shown.",
                "Check state['scope'] handling in refs_hub.render_chart / select_group (scoped rows come from the node's keys).")
    def test_selecting_a_group_scopes_the_chart_and_its_title(self):
        make_mixed("alice")
        _, client = self.render("alice")
        self.assertIn("all data · 13 clips", self.title(client))
        everything = self.series_total(client)
        self.select(client, self.card_of(client, "inflated"))
        self.assertIn("inflated · 8 clips", self.title(client))
        self.assertEqual(self.chart(client).options["xAxis"]["data"], ["inflated"])      # only that group's clips are charted
        self.assertLess(self.series_total(client), everything)
        self.select(client, self.card_of(client, "f5_tts"))                              # drill down: its children appeared
        self.assertIn("inflated › f5_tts · 5 clips", self.title(client))
        self.select(client, self.card_of(client, "f5_tts"))                              # click again: step back out one level
        self.assertIn("inflated · 8 clips", self.title(client))
        self.select(client, self.card_of(client, "inflated"))
        self.assertIn("all data", self.title(client))

    def test_chart_dimensions_apply_inside_a_group(self):
        from nicegui import ui
        make_mixed("alice")
        _, client = self.render("alice")
        self.select(client, self.card_of(client, "inflated"))
        by = next(e for e in client.elements.values() if isinstance(e, ui.toggle) and "backend" in e.options)
        by.value = "backend"
        self.assertEqual(self.chart(client).options["xAxis"]["data"], ["chatterbox", "f5_tts"])
        by.value = "category"
        self.assertEqual(self.chart(client).options["xAxis"]["data"], ["nasals", "plosives"])

    @regression("Switching groups on/off for training lives on the TRAINING tab; the REFERENCES group cards only offer "
                "show-in-filter, add-more and delete.", "Remove any toggle_on/toggle_off from refs_hub group cards.")
    def test_hub_cards_have_only_filter_add_and_delete(self):
        make_mixed("alice")
        _, client = self.render("alice")
        card = self.card_of(client, "inflated")
        from nicegui import ui
        icons = [e.props.get("icon") for e in card.descendants() if isinstance(e, ui.button)]
        self.assertEqual(icons, ["filter_alt", "add_circle", "delete_outline"])
        recordings = [e.props.get("icon") for e in self.card_of(client, "recordings").descendants() if isinstance(e, ui.button)]
        self.assertEqual(recordings, ["filter_alt", "add_circle", "delete_outline"])
        root_icons = [e.props.get("icon") for e in self.card_of(client, "all data").descendants() if isinstance(e, ui.button)]
        self.assertEqual(root_icons, [])

    def test_card_filter_and_delete_actions(self):
        from nicegui import ui
        make_mixed("alice")
        _, client = self.render("alice")
        self.select(client, self.card_of(client, "inflated"))                              # backend cards appear after drilling in
        card = self.card_of(client, "chatterbox")
        delete = next(e for e in card.descendants() if isinstance(e, ui.button) and e.props.get("icon") == "delete_outline")
        self.press(client, delete)                                                         # opens a confirmation, deletes nothing yet
        self.assertEqual(len(self.refs.clip_rows("alice")), 13)




    # the TRAINING tab's nested boxes -----------------------------------------
    def box(self, client, node_id):
        """The clickable element (a tile, or a parent box's header) for a group."""
        return next(e for e in client.elements.values() if e.props.get("data-node-toggle") == node_id)

    def ancestors(self, el):
        out = []
        while el is not None:
            out.append(el)
            el = el.parent_slot.parent if getattr(el, "parent_slot", None) else None
        return out

    def click_box(self, client, node_id):
        from nicegui import events
        el = self.box(client, node_id)
        for l in list(el._event_listeners.values()):
            if l.type.split(".")[0] == "click":                                            # "click.stop": the modifier is part of the type
                events.handle_event(l.handler, events.GenericEventArguments(sender=el, client=client, args={}))

    @regression("The activation graphic must show the nesting: bigger boxes with smaller boxes inside them.",
                "Check draw_group / draw_leaf in training_data_panel: a group's children are drawn inside its box body.")
    def test_training_graphic_is_really_nested(self):
        make_mixed("alice")
        _, client = self.render("alice")
        tile = self.box(client, "inflated/f5_tts/nasals")                                # a category tile ...
        chain = self.ancestors(tile)
        backend_box = next(a for a in chain if any(d.props.get("data-node-toggle") == "inflated/f5_tts" for d in a.descendants()))
        inflated_box = next(a for a in chain if any(d.props.get("data-node-toggle") == "inflated" for d in a.descendants()))
        self.assertIn(backend_box, self.ancestors(tile))                                  # ... inside the backend's box ...
        self.assertIn(inflated_box, self.ancestors(backend_box))                          # ... inside the inflated box
        self.assertIsNot(backend_box, inflated_box)
        # recordings and inflated are siblings at the top; nothing from one is inside the other
        rec_box = next(a for a in self.ancestors(self.box(client, "recordings/uploaded"))
                       if any(d.props.get("data-node-toggle") == "recordings" for d in a.descendants()))
        self.assertNotIn(rec_box, self.ancestors(tile))
        self.assertEqual(len(list(self.labels(client, "nasals"))), 1)                     # the tile (hub cards for categories appear only when drilled into)

    @regression("Boxes switch their whole group on/off, at every level of nesting.",
                "Check clickable()/flip() in training_data_panel and refs.set_active on node['keys'].")
    def test_clicking_boxes_switches_groups_at_every_level(self):
        make_mixed("alice")
        _, client = self.render("alice")
        self.click_box(client, "inflated")                                                # the big box: everything inside goes off
        rows = self.refs.clip_rows("alice")
        self.assertFalse(any(r["active"] for r in rows if r["origin"] == "inflated"))
        self.assertEqual(sum(r["active"] for r in rows), 5)
        self.click_box(client, "inflated")                                                # off -> back on
        self.assertTrue(all(self.active("alice").values()))
        self.click_box(client, "inflated/f5_tts")                                         # a middle box
        rows = self.refs.clip_rows("alice")
        self.assertFalse(any(r["active"] for r in rows if r["backend"] == "f5_tts"))
        self.assertTrue(all(r["active"] for r in rows if r["backend"] == "chatterbox"))
        self.click_box(client, "inflated/f5_tts/nasals")                                  # a small tile inside a switched-off box turns it on
        rows = self.refs.clip_rows("alice")
        self.assertTrue(all(r["active"] for r in rows if r["category"] == "nasals"))
        self.assertFalse(any(r["active"] for r in rows if r["backend"] == "f5_tts" and r["category"] == "plosives"))
        self.click_box(client, "recordings/uploaded")
        self.assertEqual(sum(1 for r in self.refs.clip_rows("alice") if r["origin"] == "recording" and r["active"]), 1)   # primary stays on

    def test_box_icons_show_partial_state(self):
        make_mixed("alice")
        self.refs.set_active("alice", [r["key"] for r in self.refs.clip_rows("alice") if r["backend"] == "f5_tts" and r["category"] == "nasals"], False)
        _, client = self.render("alice")
        from nicegui import ui
        icon_of = lambda nid: next(e for e in self.box(client, nid).descendants() if isinstance(e, ui.icon)).props["name"]
        self.assertEqual(icon_of("inflated/f5_tts/nasals"), "check_box_outline_blank")
        self.assertEqual(icon_of("inflated/f5_tts"), "indeterminate_check_box")
        self.assertEqual(icon_of("recordings"), "check_box")

    @regression("The mix sliders were taken off the TRAINING tab for now; only the boxes control activation.",
                "Remove sliders, APPLY MIX, RESET and max-minutes from training_data_panel (refs.apply_mix stays in core for later).")
    def test_training_tab_has_no_mix_controls(self):
        make_mixed("alice")
        html, client = self.render("alice")
        from nicegui import ui
        self.assertNotIn("APPLY MIX", html)
        self.assertNotIn("max minutes", html)
        self.assertEqual([e for e in client.elements.values() if isinstance(e, ui.slider)], [])

    @regression("The two-pane tabs were slightly too wide (a horizontal scrollbar on TRAINING) and the left pane too roomy; "
                "the divider moved left on every tab.", "Use components.SPLIT_COLUMNS for every two-pane grid and keep min-w-0 / overflow-x-hidden on the right pane.")
    def test_every_two_pane_tab_shares_the_split(self):
        from faily.ui import components
        self.assertTrue(components.SPLIT_COLUMNS.endswith("2fr"))
        for tab in ("characters", "speak", "tune", "edit", "foley"):
            src = (ROOT / f"faily/ui/tabs/{tab}_tab.py").read_text()
            self.assertIn("ui.grid(columns=SPLIT_COLUMNS)", src, tab)
            self.assertNotIn('columns="2fr 3fr"', src, tab)
        chars = (ROOT / "faily/ui/tabs/characters_tab.py").read_text()
        self.assertIn("overflow-x-hidden min-w-0", chars)

    def test_about_page_has_no_capability_cards(self):
        make_mixed("alice")
        html, _ = self.render("alice")
        self.assertNotIn("WHAT IT CAN DO", html)
        self.assertIn("WHERE IT NEEDS WORK", html)
        self.assertIn("DETAILS", html)

    def test_activation_presets(self):
        make_mixed("alice")
        _, client = self.render("alice")
        by_text = lambda t: next(b for b in self.buttons(client) if getattr(b, "text", "") == t)
        self.press(client, by_text("RECORDINGS ONLY"))
        rows = self.refs.clip_rows("alice")
        self.assertTrue(all(r["active"] == (r["origin"] == "recording") for r in rows))
        self.press(client, by_text("INFLATED ONLY"))
        rows = self.refs.clip_rows("alice")
        self.assertTrue(all(r["active"] for r in rows if r["origin"] == "inflated"))
        self.assertEqual(sum(1 for r in rows if r["origin"] == "recording" and r["active"]), 1)   # only the primary stays on
        self.press(client, by_text("EVERYTHING"))
        self.assertTrue(all(self.active("alice").values()))

    def test_wizard_offers_to_resume_a_saved_run(self):
        from faily.modules import inflation as inf
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        d = inf.session_dir("alice")
        cands = [inf.InflatedCandidate("nasals", f"Saved line number {i}.", write_wav(d / f"c{i}.wav", speechish(2.0, seed=i)),
                                       backend="f5_tts", batch="B1") for i in range(3)]
        inf.save_session(d, {"phase": "review", "backend": "f5_tts", "param1": 32, "param2": 1.0, "count": 40,
                             "weights": {"nasals": 1.0}, "lines": [{"category": "nasals", "text": "x"}] * 40}, cands)
        html, client = self.render_wizard("alice")
        self.assertIn("UNFINISHED INFLATION", html)
        self.assertIn("3 clips of 40", html)
        self.assertNotIn("alice", ID._SESSIONS)                                          # asked first; nothing was built
        self.assertTrue((d / inf.SESSION_FILE).exists())                                 # ...and nothing was deleted

    def test_resuming_restores_clips_settings_and_the_review_step(self):
        from nicegui import ui
        from faily.modules import inflation as inf
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        d = inf.session_dir("alice")
        cands = [inf.InflatedCandidate("nasals", f"Saved line number {i}.", write_wav(d / f"c{i}.wav", speechish(2.0, seed=i)),
                                       backend="f5_tts", batch="B1") for i in range(3)]
        cands[1].accepted = False
        inf.save_session(d, {"phase": "review", "backend": "f5_tts", "param1": 32, "param2": 1.0, "count": 40,
                             "weights": {"nasals": 1.0}, "lines": []}, cands)
        html, client = self.render_wizard("alice", resume="load")
        self.assertIn("alice", ID._SESSIONS)
        texts = {e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str)}
        self.assertTrue({"Saved line number 0.", "Saved line number 1.", "Saved line number 2."} <= texts)
        self.assertTrue(any(t.startswith("restored 3 clips") for t in texts))
        self.assertIn("2 / 3 selected", " ".join(texts))                                 # the untick was remembered
        from faily.modules.vc import BACKENDS
        backend_labels = {v["label"] for v in BACKENDS.values()}          # the sample platter's backend picks
        boxes = [e for e in client.elements.values() if isinstance(e, ui.checkbox) and e.text not in backend_labels]
        self.assertEqual(sorted(b.value for b in boxes), [False, True, True])
        # unticking a clip is saved (no event loop in this harness, so it is written straight away)
        next(b for b in boxes if b.value).value = False
        saved = inf.load_session(d)
        self.assertEqual(sum(c.accepted for c in saved["candidates"]), 1)
        ID._SESSIONS.pop("alice", None)

    def test_sample_platter_is_the_first_step_and_shows_the_strategy(self):
        from faily.modules import sample_platter as SP
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        lines = [{"category": "conversation", "text": "Never mind, I found it in my pocket."}]
        cfg = SP._config("chatterbox", 0.3, 0.5)
        clip = SP.platter_dir("alice") / "c" / "line1.wav"
        write_wav(clip, speechish(2.0))
        cfg.update(status="done", gen_seconds_per_clip=1.8,
                   clips=[{"line": 0, "path": clip.relative_to(P.CHARACTERS_DIR / "alice").as_posix(), "cer": 4.0, "issues": []}],
                   summary={"cer": 4.0, "pitch_range": 2.5, "wps": 3.8, "sib": -1.0, "creak": 25.0, "pitch": 240.0},
                   fit={"overall": 55.0, "clarity": 96.0, "match": 60.0, "melody": 20.0, "sibilance": 15.0, "pitch": 50.0,
                        "pace": 20.0, "creak": 5.0, "reliability": 100.0, "voice_match": 90.0})
        st = SP.new_state("alice", "quick", [cfg], lines)
        st["target"] = {"pitch": 272.0, "pitch_range": 5.4, "wps": 2.1, "sib": -8.6, "creak": 0.0, "cer": 31.0, "n_clips": 5}
        st["recordings"] = {"clear": False, "enough": False, "cer": 31.0, "minutes": 1.0}
        st["base"] = {"key": "amy", "label": "Amy", "status": "done", "clips": [], "summary": {},
                      "fit": {"clarity": 47.0, "melody": 99.0, "pace": 51.0, "creak": 100.0},
                      "accent": {k: {"value": v, "n": 3} for k, v in
                                 {"price": 600.0, "face": 500.0, "r": 750.0, "pinpen": 250.0, "mouth": 1600.0}.items()}}
        cfg["accent"] = {k: {"value": v, "n": 3} for k, v in
                         {"price": 610.0, "face": 520.0, "r": 700.0, "pinpen": 20.0, "mouth": 1650.0}.items()}
        st["configs"][0]["accent"] = cfg["accent"]
        SP.save_state("alice", st)
        html, client = self.render_wizard("alice")
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        for want in ("USE THESE SETTINGS", "REFINE AROUND IT", "BASE · Amy", "THE TARGET — the real recordings (5 clips · 1.0 min)",
                     "1 · WHAT TO SAMPLE", "2 · HOW THOROUGH", "QUICK", "BROAD", "How to read a node",
                     "A MODEL TRAINED MOSTLY ON THESE CLIPS WOULD…", "WHO SHOULD TEACH EACH PART OF THE MODEL",
                     "SUGGESTED TRAINING", "Stage 1 — fresh from Amy", "Stage 2 — blend in the recordings (timbre only)",
                     "lock to Amy", "Flatter melody", "SKIP — CHOOSE BY HAND",
                     "ACCENT", "1 of 5 markers flagged", "PIN–PEN", "Pick up an accent"):
            self.assertIn(want, texts)
        # the palette: one dab per setup + the base voice; clicking a dab shows it in the detail panel
        from nicegui import ui
        from nicegui.events import GenericEventArguments
        dabs = [e for e in client.elements.values() if isinstance(e, ui.column) and "cursor-pointer" in e.classes
                and "absolute" in e.classes]
        self.assertEqual(len(dabs), 3)                           # the setup, its backend's average bowl, the base voice
        self.assertIn("Chatterbox · average of 1", texts)
        self.assertIn("CONFIGURATIONS", texts)                     # the nested list on the left
        # unticking the setup in the list takes its bowl off the palette (the average bowl stays)
        boxes = [e for e in client.elements.values() if isinstance(e, ui.checkbox) and e.props.get("size") == "xs"]
        self.assertEqual(len(boxes), 2)                            # the backend + its one setup
        boxes[1].value = False
        dabs = [e for e in client.elements.values() if isinstance(e, ui.column) and "cursor-pointer" in e.classes
                and "absolute" in e.classes]
        self.assertEqual(len(dabs), 2)
        self.assertFalse(SP.is_visible(SP.load_state("alice"), cfg["id"]))   # remembered with the platter
        boxes = [e for e in client.elements.values() if isinstance(e, ui.checkbox) and e.props.get("size") == "xs"]
        boxes[1].value = True                                      # back on (the list was redrawn: fresh boxes)
        self.assertTrue(SP.is_visible(SP.load_state("alice"), cfg["id"]))
        # × on the node does the same as unticking it
        from nicegui.events import handle_event
        click = lambda el: [handle_event(l.handler, GenericEventArguments(sender=el, client=client, args={}))
                            for l in list(el._event_listeners.values()) if l.type == "click"]
        xbtn = next(e for e in client.elements.values() if isinstance(e, ui.button) and e.props.get("icon") == "close"
                    and "opacity-60" in e.classes)                 # the node's ×, not the wizard's close button
        click(xbtn)
        self.assertFalse(SP.is_visible(SP.load_state("alice"), cfg["id"]))
        # the weights as lights: turning lights off frees them; lighting another row uses only free ones
        from faily.core import settings as ST
        before = SP.load_state("alice")["configs"][0]["fit"]["overall"]
        L = SP.to_lights(SP.DEFAULT_WEIGHTS)
        all_lights = lambda: [e for e in client.elements.values() if "rounded-full" in e.classes
                              and e.style.get("width") == "11px"]
        lights = all_lights()
        self.assertEqual(len(lights), len(SP.FIT_WEIGHTS) * SP.LIGHTS)
        order = list(SP.FIT_WEIGHTS)
        def nth(cat, n):
            return lights[order.index(cat) * SP.LIGHTS + n]
        click(nth("clarity", 0))                                    # clarity off entirely: 4 lights free
        self.assertEqual(ST.get_platter_weights()["clarity"], 0)
        lights = all_lights()                                       # redrawn: fresh elements
        click(nth("melody", SP.LIGHTS - 1))                         # ask melody for all 20: gets its 3 + the 4 free
        saved = ST.get_platter_weights()
        self.assertEqual((saved["melody"], sum(saved.values())), ((L["melody"] + L["clarity"]) * SP.LIGHT, 100))
        self.assertNotEqual(SP.load_state("alice")["configs"][0]["fit"]["overall"], before)
        reset = next(e for e in client.elements.values() if isinstance(e, ui.button) and e.text == "RESET")
        click(reset)
        self.assertIsNone(ST.get_platter_weights())
        # drop a node on the BLEND bucket -> it's in the blend; the bucket opens the blend editor
        bucket = next(e for e in client.elements.values() if "rounded-full" in e.classes
                      and "dashed" in e.style.get("border", ""))
        for l in list(bucket._event_listeners.values()):
            if l.type == "drop":
                handle_event(l.handler, GenericEventArguments(sender=bucket, client=client, args=cfg["id"]))
        self.assertEqual(SP.blend(SP.load_state("alice")), {cfg["id"]: 100})
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        self.assertIn("Every script category is split across these", texts)
        self.assertIn("100%", texts)
        stepper = next(e for e in client.elements.values() if isinstance(e, ui.stepper))
        go = next(e for e in client.elements.values() if isinstance(e, ui.button)
                  and e.text == "CONTINUE WITH THE BLEND (1 configuration)")
        with mock.patch.object(stepper, "next") as nxt:                     # stepper.next() runs in the browser
            click(go)                                                        # the big "go" at the top of the platter
        nxt.assert_called_once()
        stepper.set_value("Zero-Shot Backend")                               # the wizard's backend step shows the blend
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        self.assertIn("GENERATE FROM THE BLEND", texts)
        stepper.set_value("Sample Platter")
        # the + bubble opens NEW CONFIGURATION; SAMPLE IT adds a custom configuration (queued, since a run is "going")
        from faily.ui.tabs import sample_platter_panel as PANEL
        bubble = next(e for e in client.elements.values()
                      if any(getattr(c, "text", "") == "+" for c in e.default_slot.children) and "border-dashed" in e.classes)
        click(bubble)
        nums = [e for e in client.elements.values() if isinstance(e, ui.number) and e.props.get("max") == 1.0]
        nums[0].value = 0.05                                        # exaggeration, typed
        PANEL._RUNS["alice"] = {"cancel": [False], "listeners": set(), "state": {}}
        try:
            click(next(e for e in client.elements.values() if isinstance(e, ui.button) and e.text == "SAMPLE IT"))
        finally:
            PANEL._RUNS.pop("alice", None)
        st = SP.load_state("alice")
        new = next(c for c in st["configs"] if c["id"] == "chatterbox~0.05~0.5")
        self.assertEqual(new["status"], "pending")
        self.assertTrue(SP.is_custom(new))
        dabs = [e for e in client.elements.values() if isinstance(e, ui.column) and "cursor-pointer" in e.classes
                and "absolute" in e.classes]                       # fresh: the graph has been redrawn since
        base_dab = next(d for d in dabs if any(getattr(c, "text", "") == "BASE · Amy" for c in d.descendants()))
        from nicegui.events import handle_event
        for l in list(base_dab._event_listeners.values()):       # the click redraws the palette
            if l.type == "click":                                # dispatched the way NiceGUI does it
                handle_event(l.handler, GenericEventArguments(sender=base_dab, client=client, args={}))
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        self.assertIn("BASE VOICE — Amy", texts)
        ID._SESSIONS.pop("alice", None)

    @regression("Reloading the page during the review of freshly generated clips lost the way back to them: the wizard "
                "closes (deleting its session) when it hands the clips to the review, and nothing pointed at the stage.",
                "Keep stage_inflated(target=) recording the character, unfinished_reviews() finding it, and the wizard "
                "offering RESUME REVIEW.")
    def test_unfinished_review_of_generated_clips_is_offered_again(self):
        from faily.modules import inflation as inf, importer as IM
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        d = SANDBOX / "_fixtures" / "gen"
        cands = [inf.InflatedCandidate("nasals", f"Generated line {i}.", write_wav(d / f"g{i}.wav", speechish(2.0, seed=i)),
                                       backend="chatterbox", batch="B1") for i in range(3)]
        stage = IM.stage_inflated(cands, "", "alice")
        self.assertEqual([r["stage"] for r in IM.unfinished_reviews("alice")], [stage])
        self.assertEqual(IM.unfinished_reviews("alice")[0]["clips"], 3)
        self.assertEqual(IM.unfinished_reviews("bob"), [])
        other = IM.stage_inflated(cands[:1])                                   # no target recorded: not offered
        self.assertNotIn(other, [r["stage"] for r in IM.unfinished_reviews("alice")])
        html, client = self.render_wizard("alice")
        texts = " ".join(e.text for e in client.elements.values() if isinstance(getattr(e, "text", None), str))
        self.assertIn("UNFINISHED REVIEW", texts)
        self.assertIn("RESUME REVIEW", texts)
        self.assertIn("3 generated clips for alice", texts)
        IM.discard_stage(stage); IM.discard_stage(other)
        ID._SESSIONS.pop("alice", None)

    def test_a_review_remembers_decisions_and_can_add_only_reviewed_clips(self):
        from faily.modules import inflation as inf, importer as IM
        make_mixed("alice")
        before = len([c for c in C.get_ref_chain("alice") if c.get("source") == "inflated"])
        d = SANDBOX / "_fixtures" / "rev"
        cands = [inf.InflatedCandidate("nasals", f"Reviewed line {i}.", write_wav(d / f"r{i}.wav", speechish(2.0, seed=i)),
                                       backend="f5_tts", batch="B2") for i in range(4)]
        stage = IM.stage_inflated(cands, "", "alice")
        keys = [c["file"] for c in json.loads((P.CHARACTERS_DIR / stage / "config.json").read_text())["ref_clips"]]
        IM.record_review(stage, keys[0], "accepted")
        IM.record_review(stage, keys[1], "kept")
        self.assertEqual(IM.review_decisions(stage), {keys[0]: "accepted", keys[1]: "kept"})   # survives a reload
        IM.record_review(stage, keys[1], None)
        IM.record_review(stage, keys[1], "kept")
        result = IM.commit_stage(stage, "alice", False, keys={keys[0], keys[1]})             # ADD ONLY THE 2 I REVIEWED
        self.assertEqual(result["added"], 2)
        after = [c for c in C.get_ref_chain("alice") if c.get("source") == "inflated"]
        self.assertEqual(len(after), before + 2)
        self.assertFalse((P.CHARACTERS_DIR / stage).exists())                                 # the rest went with the stage

    @regression("Reviewing a generated batch BY HAND only showed the flagged clips; the rest (~25 of a 107-clip batch) "
                "were added at the end without being shown.",
                "Keep stage_inflated(review_all=True) from QUALIFY BY HAND and the review's show_all queue.")
    def test_review_by_hand_shows_every_clip(self):
        import inspect
        from faily.modules import inflation as inf, importer as IM
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        d = SANDBOX / "_fixtures" / "all"
        cands = [inf.InflatedCandidate("nasals", f"Every line {i}.", write_wav(d / f"e{i}.wav", speechish(2.0, seed=i)),
                                       backend="f5_tts", batch="B3") for i in range(2)]
        by_hand = IM.stage_inflated(cands, "", "alice", True)
        flagged_only = IM.stage_inflated(cands, "", "alice")
        self.assertTrue(IM.review_all(by_hand))
        self.assertFalse(IM.review_all(flagged_only))
        self.assertIn('stage_inflated, picked, "", char_name, True', inspect.getsource(ID.open_inflation_dialog))
        IM.discard_stage(by_hand); IM.discard_stage(flagged_only)

    def test_qualify_review_wiring(self):
        import inspect
        from faily.ui.tabs import qualify_dialog as QD
        src = inspect.getsource(QD.open_qualify_dialog)
        for want in ('"IGNORE"', "k not in decided", "ADD ONLY THE", "IM.record_review(char_name, key", "show_all or"):
            self.assertIn(want, src)

    def test_discarding_starts_clean(self):
        from faily.modules import inflation as inf
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        d = inf.session_dir("alice")
        inf.save_session(d, {"phase": "review"}, [inf.InflatedCandidate("nasals", "Old line here.", write_wav(d / "c.wav", speechish(1.0)))])
        self.render_wizard("alice", resume="discard")
        self.assertFalse((d / "c.wav").exists())
        self.assertIsNone(inf.load_session(d))
        self.assertIn("alice", ID._SESSIONS)
        ID._SESSIONS.pop("alice", None)

    def render_wizard(self, name, **params):
        from urllib.parse import urlencode
        resp = _ui_client().get(f"/wizard/{name}" + (f"?{urlencode(params)}" if params else ""))
        self.assertEqual(resp.status_code, 200)
        return resp.text, _UI["clients"][-1]

    def test_inflation_wizard_builds_and_applies_the_preset(self):
        from nicegui import ui
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        resp = _ui_client().get("/wizard/alice?category=nasals&backend=f5_tts")
        self.assertEqual(resp.status_code, 200)
        client = _UI["clients"][-1]
        self.assertIn("alice", ID._SESSIONS)
        self.assertTrue(ID._session_alive(ID._SESSIONS["alice"]))
        weights = {}
        for el in client.elements.values():
            if isinstance(el, ui.slider) and el.props.get("max") == 2.0:
                weights[el.value] = weights.get(el.value, 0) + 1
        self.assertEqual(weights[0.0], len(ID.CATEGORIES) - 1)               # every category but the chosen one is weighted 0
        self.assertGreaterEqual(weights[1.0], 1)                            # the chosen one stays at 1.0 (F5's speed slider also reads 1.0)
        ID._SESSIONS.pop("alice", None)

    def test_inflation_wizard_leaves_emotion_categories_off_by_default(self):
        from nicegui import ui
        from faily.ui.tabs import inflation_dialog as ID
        make_mixed("alice")
        ID._SESSIONS.pop("alice", None)
        self.assertEqual(_ui_client().get("/wizard/alice").status_code, 200)
        client = _UI["clients"][-1]
        zero = sum(1 for el in client.elements.values()
                   if isinstance(el, ui.slider) and el.props.get("max") == 2.0 and el.value == 0.0)
        off = {k for k, info in ID.CATEGORIES.items() if info.get("default_weight", 1.0) == 0.0}
        self.assertEqual(off, {"angry", "sad", "joyful", "fearful", "surprised", "tender"})
        self.assertEqual(zero, len(off))
        ID._SESSIONS.pop("alice", None)

    def test_inflation_wizard_accepts_a_preset(self):
        import inspect
        from faily.ui.tabs.inflation_dialog import open_inflation_dialog
        self.assertIn("preset", inspect.signature(open_inflation_dialog).parameters)


class TestCandidateExporter(Sandboxed):
    """piper._CandidateExporter turns checkpoints into audition candidates while training runs."""

    def test_exports_settled_checkpoints_live_and_the_rest_at_the_end(self):
        import asyncio
        from faily.modules import piper as P
        fake = SANDBOX / "fakepkg" / "piper_train"
        fake.mkdir(parents=True)
        (fake / "__init__.py").write_text("")
        (fake / "export_onnx.py").write_text(
            "import os, sys\nopen(sys.argv[2], 'w').write('onnx ' + os.environ.get('CUDA_VISIBLE_DEVICES', 'gpu'))\n")
        ckdir = SANDBOX / "piper_train" / "lightning_logs" / "version_0" / "checkpoints"
        ckdir.mkdir(parents=True)
        out = SANDBOX / "piper_candidates"
        out.mkdir()
        cfg = SANDBOX / "base.onnx.json"
        cfg.write_text("{}")
        first = ckdir / "epoch=2004-step=10.ckpt"
        first.write_text("ckpt")
        os.utime(first, (time.time() - 60, time.time() - 60))
        statuses, logs = [], []
        old_pp = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(SANDBOX / "fakepkg")
        try:
            async def run():
                ex = P._CandidateExporter(sys.executable, SANDBOX / "piper_train", out, cfg, logs.append,
                                          lambda **kw: statuses.append(kw))
                ex.POLL = 0.05
                task = asyncio.create_task(ex.watch())
                for _ in range(200):
                    if first in ex.done:
                        break
                    await asyncio.sleep(0.05)
                second = ckdir / "epoch=2009-step=20.ckpt"      # just written: not settled yet
                second.write_text("ckpt")
                await asyncio.sleep(0.3)
                self.assertNotIn(second, ex.done)
                await ex.stop(task)
                await ex.export(second, [None], live=False)     # what train() does after the run
                return ex
            ex = asyncio.run(run())
        finally:
            if old_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pp
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["epoch_02004.onnx", "epoch_02004.onnx.json", "epoch_02009.onnx", "epoch_02009.onnx.json"])
        self.assertEqual((out / "epoch_02004.onnx").read_text(), "onnx ")        # live export: CUDA hidden
        self.assertEqual((out / "epoch_02009.onnx").read_text(), "onnx gpu")     # final export: untouched env
        self.assertEqual(statuses, [{"candidates": 1}])
        self.assertTrue(any(l.startswith("Preparing checkpoint (epoch 2004)") for l in logs))
        self.assertFalse(any(l.startswith("Exporting checkpoint (epoch 2004)") for l in logs))   # would flip status
        self.assertTrue(any("epoch 2004" in l and "scor" in l for l in logs))     # pronunciation tried live (fake onnx fails)
        self.assertFalse(any("epoch 2009" in l and "scor" in l for l in logs))    # after the run: _measure_and_score's job
        self.assertEqual(P.list_candidates(SANDBOX), [(2004, out / "epoch_02004.onnx"), (2009, out / "epoch_02009.onnx")])


class TestTrainingProgress(Sandboxed):
    """The progress graphs: voice_metrics, piper.training_history and ui/training_charts."""

    def test_measure_audio_on_a_known_signal(self):
        import numpy as np
        from faily.modules import voice_metrics as VM
        sr = 22050
        t = np.arange(int(sr * 2.0)) / sr
        voice = sum(0.3 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 6))       # 220 Hz "vowel"
        rng = np.random.default_rng(0)
        x = np.concatenate([np.zeros(sr // 2), voice, np.zeros(sr // 2)]).astype(np.float32)
        x += (rng.standard_normal(len(x)) * 10 ** (-60 / 20)).astype(np.float32)     # quiet hiss
        m = VM.measure_audio(x, sr, "one two three four")
        self.assertAlmostEqual(m["pitch"], 220, delta=6)
        self.assertLess(m["pitch_range"], 1.0)                           # a steady tone barely moves
        self.assertAlmostEqual(m["dur"], 2.0, delta=0.15)                # edge silence not counted
        self.assertLess(m["noise"], -30)
        self.assertTrue(400 < m["centroid"] < 2000)
        s = VM.summarize([m, m])
        self.assertAlmostEqual(s["wps"], 2.0, delta=0.2)
        self.assertEqual(VM.voice_match(s["ltas"], s["ltas"]), 100.0)
        self.assertIsNone(VM.voice_match(None, s["ltas"]))
        self.assertIsNone(VM.measure_audio(np.zeros(100, dtype=np.float32), sr))

    def test_training_history_and_every_chart(self):
        from faily.modules import piper as P
        from faily.modules import voice_metrics as VM
        from faily.ui import training_charts as TC
        cdir = C.CHARACTERS_DIR / "alice"
        cand = cdir / "piper_candidates"
        cand.mkdir(parents=True)
        ltas = [float(i % 7) for i in range(64)]
        for ep, pitch in ((2004, 210.0), (2009, 230.0)):
            (cand / f"epoch_{ep:05d}.onnx").write_text("x")
            (cand / f"epoch_{ep:05d}.metrics.json").write_text(json.dumps(
                {"pitch": pitch, "wps": 3.0, "pitch_range": 4.0, "centroid": 1500.0, "loudness": -16.0,
                 "noise": -50.0, "ltas": ltas, "sentences": VM._sentences_hash()}))
        base_onnx = SANDBOX / "amy.onnx"
        base_onnx.write_text("x")
        from faily.modules import pronunciation as PR
        base_onnx.with_suffix(".score.json").write_text(json.dumps(
            {"accuracy": 0.987, "words_per_sec": 3.0, "worst": [], "sentences": PR._sentences_hash()}))
        (cand / P.REFERENCE_METRICS).write_text(json.dumps({
            "base": {"pitch": 197.0, "label": "Amy", "ltas": [0.0] * 32 + [1.0] * 32, "onnx": str(base_onnx)},
            "target": {"pitch": 250.0, "ltas": ltas, "match_ceiling": 99.5}}))
        P._write_status(cdir, state="ready", run={"frozen": "dp,enc_p", "max_epochs": 10})
        h = P.training_history(cdir)
        self.assertEqual(h["reference"]["base"]["pronunciation"], 98.7)    # scored at the start of the run
        self.assertEqual(h["run"]["frozen"], "dp,enc_p")
        self.assertIn("frozen", TC.describe(h, "loss_dur"))              # explains the flat duration loss
        self.assertNotIn("frozen", TC.describe({}, "loss_dur"))
        self.assertEqual([r["epoch"] for r in h["checkpoints"]], [2004, 2009])
        self.assertEqual(h["checkpoints"][1]["pitch"], 230.0)
        self.assertEqual(h["checkpoints"][0]["match"], 100.0)          # same spectrum as the target
        self.assertIsNone(h["checkpoints"][0]["pronunciation"])         # not scored yet
        self.assertEqual(h["reference"]["target"]["match"], 99.5)
        self.assertEqual(h["reference"]["base"]["label"], "Amy")
        self.assertNotIn("ltas", json.dumps(h))                         # small enough to keep with a model
        for key in TC.CHARTS:
            opts = TC.chart_options(h, key, mark_epoch=2009)
            json.dumps(opts)
            self.assertTrue(opts["series"], key)
        pitch = TC.chart_options(h, "pitch", mark_epoch=2009)
        lines = pitch["series"][0]["markLine"]["data"]
        self.assertIn({"xAxis": 2009}, [{"xAxis": l["xAxis"]} for l in lines if "xAxis" in l])
        self.assertEqual(sorted(l["yAxis"] for l in lines if "yAxis" in l), [197.0, 250.0])
        self.assertLessEqual(pitch["yAxis"]["min"], 197.0)               # reference lines stay on screen
        self.assertGreaterEqual(pitch["yAxis"]["max"], 250.0)
        self.assertTrue(TC.chart_options({}, "loss_mel")["title"]["text"])  # an empty graph says why

    def test_progress_chart_renders_and_switches(self):
        from nicegui import ui
        _UI["history"] = {
            "loss": {"epochs": [2000, 2001], "gen": [50.0, 49.0], "val": [60.0, 59.0],
                     "parts": {"loss_mel": [30.0, 29.0], "loss_kl": [2.0, 1.9]}, "trend": ""},
            "checkpoints": [{"epoch": 2004, "pitch": 230.0}, {"epoch": 2009, "pitch": 240.0}],
            "reference": {"base": {"pitch": 197.0, "label": "Amy"}, "target": {"pitch": 250.0}}}
        self.assertEqual(_ui_client().get("/progress").status_code, 200)
        client = _UI["clients"][-1]

        def charts():
            return [el for el in client.elements.values() if isinstance(el, ui.echart)]
        from faily.ui import training_charts as TC
        self.assertEqual(sorted(k for _, ks in TC.GROUPS for k in ks), sorted(TC.CHARTS))   # every graph is listed once
        labels = [el.text for el in client.elements.values() if isinstance(el, ui.label)]
        self.assertIn("Pitch", labels)
        self.assertIn("240 Hz", labels)                                    # latest value beside its name
        self.assertIn("→ 250", labels)                                     # and the target
        self.assertEqual(len(charts()), 1)
        self.assertEqual(len(charts()[0].options["series"]), 4)          # loss: raw + smoothed x 2
        _UI["update_chart"].select("pitch")
        self.assertEqual(len(charts()), 1)                                 # rebuilt, not stacked
        self.assertEqual(charts()[0].options["series"][0]["data"], [[2004, 230.0], [2009, 240.0]])
        _UI["update_chart"]({**_UI["history"], "checkpoints": _UI["history"]["checkpoints"] + [{"epoch": 2014, "pitch": 245.0}]})
        self.assertEqual(charts()[0].options["series"][0]["data"][-1], [2014, 245.0])
        self.assertIn("Mel", labels)                                       # each loss part is its own graph
        self.assertIn("30", labels)                                        # with its latest (averaged) value: 29.5
        _UI["update_chart"].select("loss_kl")
        self.assertEqual(len(charts()), 1)
        kl = charts()[0].options
        self.assertEqual(kl["yAxis"]["type"], "value")                     # own linear scale, not a shared log axis
        self.assertEqual([s["data"] for s in kl["series"]], [[[2000, 2.0], [2001, 1.9]], [[2000, 2.0], [2001, 1.95]]])

    def test_loss_parts_patch_is_installed_by_setup(self):
        self.assertIn("patch_piper_train_loss_parts.py", (ROOT / "scripts/setup_linux.sh").read_text())


class TestTrainingRunRecord(Sandboxed):
    """What a Piper run leaves behind: the log file (piper.start_log/append_log), the report
    written when it stops (modules/training_report.py), and the dialog's tabs + log view."""

    def _run_on_disk(self, cdir):
        from faily.modules import piper as P
        from faily.modules import voice_metrics as VM
        cand = cdir / "piper_candidates"
        cand.mkdir(parents=True)
        for ep, pitch in ((2004, 210.0), (2009, 230.0)):
            (cand / f"epoch_{ep:05d}.onnx").write_text("x")
            (cand / f"epoch_{ep:05d}.metrics.json").write_text(json.dumps(
                {"pitch": pitch, "wps": 3.0, "ltas": [1.0] * 64, "sentences": VM._sentences_hash()}))
        P._write_status(cdir, state="ready", epoch=2009, candidates=2,
                        run={"base_voice_label": "Amy", "frozen": "dp,enc_p", "max_epochs": 10})
        P.start_log(cdir)
        P.append_log(cdir, "epoch 2004 done  [gen 40.0]")
        P.append_log(cdir, "epoch 2005 done  [gen 39.0]\n")

    def test_log_file_is_restarted_per_run(self):
        from faily.modules import piper as P
        cdir = C.CHARACTERS_DIR / "alice"
        self._run_on_disk(cdir)
        self.assertEqual(P.training_log_path(cdir).read_text().splitlines(),
                         ["epoch 2004 done  [gen 40.0]", "epoch 2005 done  [gen 39.0]"])
        P.start_log(cdir)
        self.assertEqual(P.training_log_path(cdir).read_text(), "")

    def test_report_has_every_graph_and_the_history(self):
        from faily.modules import training_report as R
        cdir = C.CHARACTERS_DIR / "alice"
        self._run_on_disk(cdir)
        stale = R.report_dir(cdir) / "old.png"
        stale.parent.mkdir(parents=True)
        stale.write_text("x")
        out = R.write_report(cdir)
        names = {p.name for p in out.iterdir()}
        self.assertNotIn("old.png", names)                                 # the previous run's report is replaced
        for key, _, _ in R._graphs():
            self.assertIn(f"{key}.png", names)
        for f in ("overview.png", "history.json", "status.json", "log.txt", "summary.txt", "epochs.csv"):
            self.assertIn(f, names)
        self.assertEqual((out / "loss.png").read_bytes()[:4], b"\x89PNG")
        self.assertIn("epoch 2005 done", (out / "log.txt").read_text())
        summary = (out / "summary.txt").read_text()
        self.assertIn("frozen: dp,enc_p", summary)
        self.assertIn("2009", summary)
        rows = (out / "epochs.csv").read_text().splitlines()
        self.assertTrue(rows[0].startswith("epoch,total_gen,total_val"))
        self.assertEqual(len(set(rows[0].split(","))), len(rows[0].split(",")))   # no duplicate columns
        self.assertEqual([r.split(",")[0] for r in rows[1:]], ["2004", "2009"])
        self.assertEqual(json.loads((out / "history.json").read_text())["checkpoints"][1]["pitch"], 230.0)

    def test_dialog_has_tabs_and_shows_the_saved_log(self):
        from nicegui import ui
        cdir = C.CHARACTERS_DIR / "alice"
        self._run_on_disk(cdir)
        self.assertEqual(_ui_client().get("/training/alice").status_code, 200)
        client = _UI["clients"][-1]
        tabs = [el for el in client.elements.values() if isinstance(el, ui.tab)]
        self.assertEqual([el.props.get("name") for el in tabs], ["PROGRESS", "CHECKPOINTS", "LOG"])
        panels = next(el for el in client.elements.values() if isinstance(el, ui.tab_panels))
        self.assertEqual(panels.value, "CHECKPOINTS")                       # a finished run opens on the pick
        log = next(el for el in client.elements.values() if isinstance(el, ui.log))
        lines = [c.text for c in log.default_slot.children]               # read at open; a timer tails it after
        self.assertEqual(lines, ["epoch 2004 done  [gen 40.0]", "epoch 2005 done  [gen 39.0]"])

    def test_whisper_length_warning_is_filtered(self):
        import logging
        import faily.modules.asr  # noqa: F401  (installs the filter)
        log = logging.getLogger("transformers.generation.utils")
        rec = lambda msg: logging.LogRecord(log.name, logging.WARNING, __file__, 1, msg, None, None)
        self.assertFalse(log.filter(rec("Both `max_new_tokens` (=220) and `max_length`(=448) seem to have been set.")))
        self.assertTrue(log.filter(rec("some other warning")))                # only that one is dropped

    @regression(
        "Scoring a checkpoint row crashed the background preview task: `label.tooltip()` creates an "
        "element, and a background task has no slot (\"The current slot cannot be determined\").",
        "Create each row's tooltip with the row (`score_lbl.tip`) and only `tip.set_text()` it later.",
    )
    def test_score_rows_do_not_create_elements_later(self):
        import inspect
        from faily.ui.tabs import piper_training_dialog as D
        src = inspect.getsource(D.open_training_dialog)
        self.assertNotIn("lbl.tooltip(", src)
        self.assertIn("score_lbl.tip = ui.tooltip(", src)

    @regression(
        "The CHECKPOINTS list had no height limit: ~20 checkpoints stretched the dialog and pushed "
        "STOP EARLY / CLOSE off screen.",
        "Keep candidates_col capped (max-height) with overflow-y-auto in open_training_dialog.",
    )
    def test_checkpoint_list_scrolls(self):
        import inspect
        import re
        from faily.ui.tabs import piper_training_dialog as D
        src = inspect.getsource(D.open_training_dialog)
        m = re.search(r"candidates_col = ui\.column\(\)[^\n]*\n[^\n]*", src)
        self.assertTrue(m, "candidates_col not found")
        self.assertIn("overflow-y-auto", m.group(0))
        self.assertIn("max-height", m.group(0))

    def test_train_writes_the_report_when_it_stops(self):
        import inspect
        from faily.modules import piper as P
        src = inspect.getsource(P.train)
        self.assertEqual(src.count("await _write_report("), 2)            # finished/stopped, and failed


class TestCheckpointInterval(unittest.TestCase):
    """How often a Piper run saves an audition checkpoint (piper.checkpoint_interval)."""

    def test_every_five_epochs_capped_at_about_twenty(self):
        from faily.modules.piper import checkpoint_interval
        self.assertEqual(checkpoint_interval(3), 3)            # shorter than 5: once, at the end
        self.assertEqual(checkpoint_interval(10), 5)
        self.assertEqual(checkpoint_interval(50), 5)
        self.assertEqual(checkpoint_interval(100), 5)
        self.assertEqual(checkpoint_interval(200), 10)         # 20 checkpoints, not 40
        for n in (1, 7, 50, 333, 5000):
            self.assertLessEqual(-(-n // checkpoint_interval(n)), 21, n)

    def test_keep_checkpoints_patch_is_installed_by_setup(self):
        self.assertIn("patch_piper_train_keep_checkpoints.py", (ROOT / "scripts/setup_linux.sh").read_text())


class TestScriptTools(unittest.TestCase):
    """scripts/check_script_lines.py (vets new bank lines) and scripts/build_script_bank_file.py."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("csl", ROOT / "scripts" / "check_script_lines.py")
        self.csl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.csl)

    def test_checker_flags_each_kind_of_problem(self):
        from faily.modules.inflation import load_script_bank
        old_line = load_script_bank()["plosives"][0]
        fresh = "Purple bicycles lean against the old brick wall."
        lines = [old_line, fresh, fresh, "Hi", "She ran 5km today around the park.", "A snowman \u2603 stood in the yard.",
                 "There is no ending punctuation here", "The meeting is on 12/05/2024 at noon.", "Boarding starts at gate B14 in ten minutes."]
        problems, stats = self.csl.check("plosives", lines)
        reason = {text: why.split(":")[0].split(" (")[0] for text, why in problems}
        self.assertEqual(reason[old_line], "duplicate")
        self.assertEqual(reason["Hi"], "length")
        self.assertEqual(reason["She ran 5km today around the park."], "digits the aligner can't read")
        self.assertEqual(reason["The meeting is on 12/05/2024 at noon."], "digits the aligner can't read")
        self.assertEqual(reason["A snowman \u2603 stood in the yard."], "characters")
        self.assertEqual(reason["There is no ending punctuation here"], "ending")
        self.assertEqual(stats["good"].count(fresh), 1)                              # the second copy is a batch duplicate
        self.assertIn("Boarding starts at gate B14 in ten minutes.", stats["good"])  # letter+digit labels are readable
        self.assertEqual(len(problems), 7)

    def test_checker_limits_repeated_openings_and_category_lengths(self):
        lines = [f"Pack the crate number {i} before sunrise." for i in range(12)]
        _, stats = self.csl.check("plosives", lines)
        self.assertEqual([o for o, _ in stats["repeated_openings"]], ["pack the crate"])
        problems, _ = self.csl.check("pacing", ["Zebra crossing.", "Quiet, quiet, quiet, please."])
        self.assertEqual(problems, [])                                               # pacing accepts one-word-ish lines
        self.assertTrue(self.csl.check("plosives", ["Zebra crossing."])[0])          # other categories need 4+ words

    @regression("The new script lines (about 300 per category) must stay duplicate-free, readable by the aligner, and spread "
                "across all categories so one category can be inflated without repeating lines.",
                "Run scripts/check_script_lines.py on the offending batch; rebuild faily/data/inflation_scripts_more.txt with "
                "scripts/build_script_bank_file.py after fixing the per-category files.")
    def test_bank_has_the_extra_lines_in_every_category(self):
        from faily.modules.inflation import CATEGORIES
        text = (ROOT / "faily/data/inflation_scripts_more.txt").read_text(encoding="utf-8")
        counts = collections.Counter()
        cur = None
        for line in text.splitlines():
            if line.startswith("## "):
                cur = line[3:].strip()
            elif line.strip() and not line.startswith("#"):
                counts[cur] += 1
        self.assertTrue(set(counts) <= set(CATEGORIES), set(counts) - set(CATEGORIES))
        self.assertTrue(all(n >= 300 for n in counts.values()), dict(counts))
        # every category (incl. those added in their own file, e.g. inflation_scripts_emotions.txt) has plenty
        from faily.modules.inflation import load_script_bank
        bank = load_script_bank()
        self.assertEqual(set(bank), set(CATEGORIES))
        self.assertTrue(all(len(bank[k]) >= 500 for k in CATEGORIES), {k: len(v) for k, v in bank.items()})


class TestInflationSession(Sandboxed):
    """The wizard saves itself as it goes so a reload / crash / restart loses nothing."""

    def setUp(self):
        super().setUp()
        from faily.modules import inflation
        self.inf = inflation

    def cands(self, d, n=3, **kw):
        return [self.inf.InflatedCandidate("nasals", f"Saved line number {i}.", write_wav(d / f"c{i}.wav", speechish(2.0, seed=i)),
                                           backend="f5_tts", batch="B1", **kw) for i in range(n)]

    def test_session_lives_in_the_character_folder_not_scratch(self):
        make_char("alice")
        d = self.inf.session_dir("alice")
        self.assertEqual(d, P.CHARACTERS_DIR / "alice" / "inflation_session")
        self.assertNotIn("_tmp", d.parts)

    def test_roundtrip_keeps_clips_ticks_verdicts_and_settings(self):
        make_char("alice")
        d = self.inf.session_dir("alice")
        c = self.cands(d)
        c[1].accepted = False
        c[2].verdict, c[2].note, c[2].issues = "review", "a breath between words", ["noisy"]
        self.inf.save_session(d, {"phase": "review", "backend": "f5_tts", "param1": 32, "param2": 1.0, "count": 50,
                                  "weights": {"nasals": 1.0}, "lines": [{"category": "nasals", "text": "More to do."}]}, c)
        got = self.inf.load_session(d)
        self.assertEqual([(x.text, x.accepted, x.verdict, x.backend, x.batch) for x in got["candidates"]],
                         [("Saved line number 0.", True, "", "f5_tts", "B1"), ("Saved line number 1.", False, "", "f5_tts", "B1"),
                          ("Saved line number 2.", True, "review", "f5_tts", "B1")])
        self.assertEqual(got["candidates"][2].note, "a breath between words")
        self.assertEqual(got["candidates"][2].issues, ["noisy"])
        self.assertEqual((got["backend"], got["count"], got["phase"], got["weights"]), ("f5_tts", 50, "review", {"nasals": 1.0}))
        self.assertEqual(got["lines"], [{"category": "nasals", "text": "More to do."}])
        self.assertEqual(got["candidates"][0].path, d / "c0.wav")

    @regression("A restored wizard must not offer clips that are gone or already in the pool (that would add duplicates).",
                "Keep load_session dropping candidates with missing audio or committed=True.")
    def test_load_skips_missing_audio_and_already_added_clips(self):
        make_char("alice")
        d = self.inf.session_dir("alice")
        c = self.cands(d, 4)
        c[0].committed = True
        self.inf.save_session(d, {"phase": "review"}, c)
        (d / "c1.wav").unlink()
        got = self.inf.load_session(d)
        self.assertEqual([x.text for x in got["candidates"]], ["Saved line number 2.", "Saved line number 3."])

    def test_nothing_to_resume_when_empty_missing_or_corrupt(self):
        make_char("alice")
        d = self.inf.session_dir("alice")
        self.assertIsNone(self.inf.load_session(d))
        self.inf.save_session(d, {"phase": "generating"}, [])
        self.assertIsNone(self.inf.load_session(d))                                   # settings only: no clips to resume
        (d / self.inf.SESSION_FILE).write_text("{ not json")
        self.assertIsNone(self.inf.load_session(d))

    def test_save_is_atomic_and_clear_and_discard(self):
        make_char("alice")
        d = self.inf.session_dir("alice")
        c = self.cands(d)
        self.inf.save_session(d, {"phase": "review"}, c)
        self.assertFalse((d / (self.inf.SESSION_FILE + ".tmp")).exists())
        before = (d / self.inf.SESSION_FILE).read_text()
        with mock.patch.object(Path, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.inf.save_session(d, {"phase": "review", "count": 999}, c)
        self.assertEqual((d / self.inf.SESSION_FILE).read_text(), before)             # the previous save is intact
        self.inf.clear_session(d)
        self.assertFalse((d / self.inf.SESSION_FILE).exists())
        self.assertTrue((d / "c0.wav").exists())                                       # clear forgets the state, keeps the audio
        self.inf.discard_session(d)
        self.assertFalse(d.exists())

    @regression("Clips only reached the wizard when generation finished, so a crash lost everything generated so far.",
                "Keep generate_batch calling on_clip as each clip lands, and the wizard saving from it.")
    def test_generate_batch_reports_each_clip_as_it_lands(self):
        make_char("alice", refs=1)
        seen = []

        def fake_generate(text, ref, progress, out_dir, backend, p1, p2, ref_text, char_name):
            if text == "boom":
                raise RuntimeError("synthetic failure")
            return write_wav(Path(out_dir) / f"{len(seen)}_{abs(hash(text)) % 1000}.wav", speechish(1.5))

        lines = [self.inf.ScriptLine("neutral", t) for t in ("one", "boom", "three")]
        with mock.patch.object(self.inf, "generate", fake_generate):
            result = asyncio.run(self.inf.generate_batch(
                "alice", lines, "xtts_v2", 1, 1, SANDBOX / "stg", [False], lambda *a: None, lambda *a: None,
                lambda cand: seen.append(cand.text)))
        self.assertEqual(seen, ["one", "three"])                                       # in order, failures skipped
        self.assertEqual([c.text for c in result], ["one", "three"])
        self.assertTrue(all(c.backend == "xtts_v2" and c.batch for c in result))

    def test_commit_marks_clips_so_a_restore_skips_them(self):
        from faily.ui.tabs.inflation_dialog import commit_candidates
        make_char("alice")
        d = self.inf.session_dir("alice")
        c = self.cands(d)
        self.assertEqual(commit_candidates("alice", c), (3, 0))
        self.assertTrue(all(x.committed for x in c))
        self.assertEqual(commit_candidates("alice", c), (0, 0))                        # a second commit adds nothing
        self.inf.save_session(d, {"phase": "review"}, c)
        self.assertIsNone(self.inf.load_session(d))

    @regression("Unfinished wizard runs must survive 'Clean up -> Scratch files'; they have their own opt-in category.",
                "Keep inflation_session out of the 'tmp' finder and in cleanup.CATEGORIES (default off).")
    def test_cleanup_treats_a_saved_run_separately_from_scratch(self):
        from faily.core import cleanup as CL
        make_char("alice")
        d = self.inf.session_dir("alice")
        self.inf.save_session(d, {"phase": "review"}, self.cands(d))
        write_wav(P.TMP_DIR / "x.wav", speechish(0.5))
        by = {c["key"]: c for c in CL.scan(OUT)}
        self.assertEqual(by["inflation_session"]["items"], 1)
        self.assertFalse(by["inflation_session"]["default"])
        CL.clean(OUT, ["tmp"])
        self.assertTrue((d / self.inf.SESSION_FILE).exists())
        CL.clean(OUT, ["inflation_session"])
        self.assertFalse(d.exists())


class TestInflationWizardRobustness(Sandboxed):
    @regression("Committing inflated clips from the wizard dropped which engine and run made them (they showed as 'unknown').",
                "Pass backend=c.backend, batch=c.batch in inflation_dialog.commit_candidates.")
    def test_commit_keeps_backend_and_batch_and_skips_unticked(self):
        from faily.modules.inflation import InflatedCandidate
        from faily.ui.tabs.inflation_dialog import commit_candidates
        make_char("alice")
        mk = lambda i, **kw: InflatedCandidate("plosives", f"Line number {i}.", write_wav(SANDBOX / f"w{i}.wav", speechish(2.0, seed=i)),
                                               backend="chatterbox", batch="20261108-1200", **kw)
        cands = [mk(1), mk(2, accepted=False), mk(3)]
        bad = InflatedCandidate("plosives", "Missing file.", SANDBOX / "nope.wav", backend="f5_tts", batch="B")
        self.assertEqual(commit_candidates("alice", cands + [bad]), (2, 1))
        rows = [r for r in __import__("faily.core.refs", fromlist=["x"]).clip_rows("alice") if r["origin"] == "inflated"]
        self.assertEqual({(r["backend"], r["batch"], r["category"]) for r in rows}, {("chatterbox", "20261108-1200", "plosives")})
        self.assertEqual(sorted(r["transcript"] for r in rows), ["Line number 1.", "Line number 3."])

    @regression("A wizard whose browser page was reloaded or dropped could not be reopened (the dialog's client is gone) and "
                "crashed the auto-qualify step with 'The client this element belongs to has been deleted'.",
                "Keep _session_alive() and the _ui_safe() guards around every screen update that follows a long await in "
                "inflation_dialog (_auto_qualify), and store results on the candidates before touching the screen.")
    def test_lost_page_is_detected_and_screen_updates_are_guarded(self):
        from types import SimpleNamespace
        from faily.ui.tabs import inflation_dialog as ID

        class Gone:
            @property
            def client(self):
                raise RuntimeError("The client this element belongs to has been deleted.")

        self.assertFalse(ID._session_alive({"dlg": Gone()}))
        self.assertTrue(ID._session_alive({"dlg": SimpleNamespace(client=object())}))
        src = (ROOT / "faily/ui/tabs/inflation_dialog.py").read_text()
        body = src[src.index("results = await ni_run.io_bound(_run)"):src.index("async def _qualify():")]
        shown = body.index("def _show():")                                   # _show runs only through _ui_safe(_show)
        unguarded = body[:shown] + body[body.index("_ui_safe(_show)"):]
        for call in ("_render_review()", "auto_bar.set_visibility", "auto_status.set_text", "show_error(", "timer.cancel"):
            for line in (l for l in unguarded.splitlines() if call in l):
                self.assertIn("_ui_safe", line, f"unguarded after the long await: {line.strip()}")
        verdicts = body.index("c.verdict, c.note = r.status, r.summary()")
        self.assertLess(verdicts, body.index("_ui_safe(_show)"), "results must be stored before the screen is touched")

    @regression("A brief stall while a heavy job runs dropped the browser page (and its open wizard) after NiceGUI's 3 s default.",
                "Keep a generous reconnect_timeout in the ui.run(...) call in ui/app.py.")
    def test_server_waits_longer_for_a_dropped_browser(self):
        m = re.search(r"reconnect_timeout\s*=\s*([0-9.]+)", (ROOT / "faily/ui/app.py").read_text())
        self.assertIsNotNone(m)
        self.assertGreaterEqual(float(m.group(1)), 30.0)


class TestRepoHygiene(unittest.TestCase):
    def test_all_python_compiles(self):
        import py_compile
        bad = []
        for f in list((ROOT / "faily").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT / "main.py"]:
            try:
                py_compile.compile(str(f), doraise=True, cfile=str(SANDBOX / "x.pyc"))
            except py_compile.PyCompileError as exc:
                bad.append(str(exc))
        self.assertEqual(bad, [])

    @regression(
        'SpeechT5/speechbrain and the old per-feature output folders were removed on purpose.',
        'Delete the reference named in the failure (or, if it is intentional again, remove it from banned in this test).')
    def test_no_stale_references(self):
        """Things removed from the project must not linger in code, config or docs."""
        banned = ["speecht5", "SpeechT5", "speechbrain", "outputs/vc", "outputs/tts", "outputs/sfx", "VC_OUTPUT_DIR",
                  "TRAIN_DATA_CHOICES", "piper_train_data", "filter_training_clips", "_review_long_clips"]
        skip = {"test_functions.py"}
        hits = []
        for f in list((ROOT / "faily").rglob("*.py")) + list((ROOT / "scripts").glob("*")) + [ROOT / "pyproject.toml", ROOT / "README.md"]:
            if f.suffix not in (".py", ".sh", ".toml", ".md") or f.name in skip or not f.is_file():
                continue
            text = f.read_text(errors="ignore")
            # speechbrain is back on purpose, for the accent classifier only (modules/accent_id.py)
            hits += [f"{f.relative_to(ROOT)}: {b}" for b in banned if b in text and not (b == "speechbrain" and f.name == "accent_id.py")]
        self.assertEqual(hits, [])

    def test_script_bank_has_no_duplicate_lines(self):
        seen, dups = {}, []
        for f in sorted((ROOT / "faily" / "data").glob("inflation_scripts*.txt")):
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    key = " ".join(line.split()).casefold()
                    if key in seen:
                        dups.append(f"{f.name}: {line!r} (also in {seen[key]})")
                    seen[key] = f.name
        self.assertEqual(dups, [])


class TestAccentSpace(unittest.TestCase):
    """modules/accent_space.py: the whole-vowel-space accent profile (pure parts; the audio measuring is
    checked by scripts/accent_validation.py on Piper voices of known accents)."""

    def setUp(self):
        from faily.modules import accent_space as AS
        self.AS = AS

    def test_classes_come_from_stressed_vowels_in_context(self):
        vs = self.AS._vowel_info(self.AS.pron("water"))
        self.assertEqual([self.AS.class_of(v) for v in vs], ["THOUGHT", None])     # unstressed ER: not scored
        self.assertEqual([self.AS.class_of(v) for v in self.AS._vowel_info(self.AS.pron("pen"))], ["DRESS+n"])
        self.assertEqual([self.AS.class_of(v) for v in self.AS._vowel_info(self.AS.pron("car"))], [None])   # before r
        self.assertEqual([self.AS.class_of(v) for v in self.AS._vowel_info(self.AS.pron("bird"))], ["NURSE"])

    def _clips(self, shift=0.0, n_clips=8):
        rng = np.random.default_rng(0)
        spec = {"KIT": (400, 2000, 2700), "TRAP": (750, 1700, 2600), "GOOSE": (350, 1100, 2500),
                "FLEECE": (300, 2300, 3000), "STRUT": (650, 1200, 2500), "LOT": (700, 1000, 2600)}
        clips = []
        for _ in range(n_clips):
            toks = []
            for c, (a, b, d) in spec.items():
                for _ in range(2):
                    f1, f2, f3 = a + rng.normal(0, 15), b + rng.normal(0, 40) + (shift if c == "TRAP" else 0), d
                    toks.append({"c": c, "f": [f1, f2, f3, f1, f2, f1, f2]})
            clips.append({"tokens": toks, "rhythm": 55.0, "reduction": 0.8, "flap": [], "contour": None})
        return clips

    def test_same_voice_scores_high_and_a_moved_class_scores_low(self):
        tgt = self.AS.targets(self._clips(), None)
        same = self.AS.score(self._clips(), tgt)
        self.assertGreater(same["score"], 85)
        moved = self.AS.score(self._clips(shift=450.0), tgt)           # TRAP's F2 a long way off, either direction
        # normalising each voice to its own vowel space spreads a little of the move onto the other classes
        self.assertLess(moved["classes"]["TRAP"], 45)
        self.assertEqual(min(moved["classes"], key=moved["classes"].get), "TRAP")
        back = self.AS.score(self._clips(shift=-450.0), tgt)
        self.assertEqual(min(back["classes"], key=back["classes"].get), "TRAP")

    def test_scaling_a_whole_voice_is_not_an_accent(self):
        small = self._clips()
        for c in small:
            for t in c["tokens"]:
                t["f"] = [v * 1.18 for v in t["f"]]                    # a shorter vocal tract
        sc = self.AS.score(small, self.AS.targets(self._clips(), None))
        self.assertGreater(sc["classes"]["TRAP"], 85)

    def test_rare_classes_fall_back_to_the_base_voice(self):
        rec = self._clips(n_clips=1)                                    # 2 tokens per class: below MIN_TARGET
        t = self.AS.targets(rec, self._clips())
        self.assertTrue(all(v[0] == "base voice" for v in t["classes"].values()))
        t2 = self.AS.targets(self._clips(), self._clips())
        self.assertTrue(all(v[0] == "recordings" for v in t2["classes"].values()))


class TestTrainingPath(unittest.TestCase):
    """modules/training_path.py: a training plan from QUALIFY's remembered clip scores."""

    def entry(self, overall, accent=95.0, issues=(), **parts):
        fit = {"overall": overall, "clarity": 80.0, "match": 80.0, "melody": 80.0, "pace": 80.0, "creak": 80.0,
               "sibilance": 80.0, "pitch": 80.0, "accent": accent}
        fit.update(parts)
        return {"fit": fit, "issues": list(issues), "accent": {"score": accent}}

    def plan(self, rows, scores, cer=31.0, minutes=10.0):
        from unittest import mock
        from faily.modules import training_path as TP
        rec = {"minutes": minutes, "cer": cer, "clear": cer <= 15, "enough": minutes >= 20}
        with mock.patch.object(TP.refs, "clip_rows", return_value=rows), \
             mock.patch.object(TP, "_scores", return_value=scores), \
             mock.patch.object(TP, "_cached_target", return_value={"cer": cer}), \
             mock.patch.object(TP.SP, "recordings_profile", return_value=rec), \
             mock.patch.object(TP.SP, "load_state", return_value=None):
            return TP.advise("x")

    def row(self, key, origin, backend="f5_tts", seconds=6.0):
        return {"key": key, "origin": origin, "backend": backend, "seconds": seconds, "active": True}

    def test_weak_inflated_clips_are_left_out_and_the_plan_follows_the_recordings(self):
        rows = [self.row(f"i{n}", "inflated") for n in range(40)] + [self.row("r1", "recording", "")]
        scores = {f"i{n}": self.entry(80.0) for n in range(36)}
        scores["i36"] = self.entry(80.0, accent=60.0)                    # accent drift
        scores["i37"] = self.entry(80.0, issues=["noise"])               # artifacts
        scores["i38"] = self.entry(30.0)                                 # low score
        plan = self.plan(rows, scores)
        self.assertEqual(plan["weak"], {"i36": "accent", "i37": "artifacts", "i38": "low score"})
        self.assertEqual(plan["scored"], 39)                             # i39 and r1 unscored
        self.assertTrue(plan["recordings"]["clear"] is False)
        self.assertEqual(len(plan["stages"]), 2)                         # mumbly recordings -> a blend stage
        self.assertEqual(plan["stages"][1]["match"]["pronunciation"], "base")
        self.assertTrue(any("mumbly" in n for n in plan["notes"]))

    def test_unscored_clips_make_the_advice_provisional(self):
        rows = [self.row(f"i{n}", "inflated") for n in range(10)]
        plan = self.plan(rows, {"i0": self.entry(80.0), "i1": self.entry(80.0)})
        self.assertTrue(plan["provisional"])
        self.assertTrue(any("no remembered score" in n for n in plan["notes"]))

    def test_no_active_clips_gives_no_plan(self):
        self.assertIsNone(self.plan([], {}))


class TestAccentId(unittest.TestCase):
    """modules/accent_id.py scoring (the classifier itself is not loaded)."""

    def test_clips_on_different_accents_score_below_clips_on_the_target_even_with_the_same_average(self):
        from faily.modules import accent_id as AI
        us = [1.0] + [0.0] * 15
        gb = [0.0, 1.0] + [0.0] * 14
        target = [us] * 10
        steady = AI.score([[0.5, 0.5] + [0.0] * 14] * 4, target)         # every take half-British
        mixed = AI.score([us, gb, us, gb], target)                        # same average, each take one accent
        self.assertEqual(AI.score([us] * 4, target)["score"], 100.0)
        self.assertLess(mixed["score"], 60)
        self.assertGreater(mixed["spread"], steady["spread"])
        self.assertEqual(AI.top(mixed["mean"], 2)[0][1], 0.5)


class TestSamplePlatter(Sandboxed):
    """modules/sample_platter.py: the inflation wizard's backend/settings comparison."""

    def setUp(self):
        super().setUp()
        from faily.modules import sample_platter as SP
        from faily.modules.vc import BACKENDS
        self.SP, self.B = SP, BACKENDS
        # never load the accent classifier / measure vowels in these tests (a 2.4 GB model)
        for name, ret in (("_id_classify", None), ("_id_baseline", None), ("_space_baseline", None)):
            p = mock.patch.object(SP, name, lambda *a, _r=ret, **k: _r)
            p.start()
            self.addCleanup(p.stop)

    def test_overall_is_a_rank_so_points_buy_proportional_influence(self):
        """overall is stretched across the platter: a part all configs score alike can't rank them, and
        a part with 3x the points moves the ordering 3x as much (absolute mean kept as overall_abs)."""
        def cfg(i, a, b, c):
            return {"id": i, "status": "done", "summary": {}, "clips": [], "fit": {"accent": a, "pace": b, "creak": c}}
        st = {"configs": [cfg("x", 90, 20, 100), cfg("y", 60, 80, 100)]}
        for k in self.SP.FIT_WEIGHTS:
            for c in st["configs"]:
                c["fit"].setdefault(k, None)
        self.SP._rank(st, {"accent": 0.5, "pace": 0.5, "creak": 0.0, **{k: 0.0 for k in self.SP.FIT_WEIGHTS}} | {"accent": 0.75, "pace": 0.25})
        x, y = (c["fit"] for c in st["configs"])
        self.assertEqual((x["overall"], y["overall"]), (75.0, 25.0))
        self.assertEqual(x["overall_abs"], None)
        self.SP._rank(st, {k: 0.0 for k in self.SP.FIT_WEIGHTS} | {"accent": 0.25, "pace": 0.75})
        self.assertGreater(y["overall"], x["overall"])

    def test_grids_stay_inside_each_backends_slider_ranges(self):
        for size, grid in self.SP.GRIDS.items():
            for backend, pts in grid.items():
                self.assertIn(backend, self.B, f"{size}: unknown backend {backend}")
                p1, p2 = self.B[backend]["param1"], self.B[backend]["param2"]
                for a, b in pts:
                    self.assertTrue(p1["min"] <= a <= p1["max"] and p2["min"] <= b <= p2["max"], (backend, a, b))
        quick = self.SP.grid_configs("quick", self.SP.available_backends(True))
        self.assertEqual(len({c["id"] for c in quick}), len(quick))
        self.assertLess(len(quick), len(self.SP.grid_configs("broad", self.SP.available_backends(True))))

    def test_f5_needs_transcripts(self):
        self.assertIn("f5_tts", self.SP.available_backends(True))
        self.assertNotIn("f5_tts", self.SP.available_backends(False))

    def test_refine_nudges_each_setting_within_range_and_skips_known_setups(self):
        cfg = self.SP._config("chatterbox", 0.9, 0.3)
        new = self.SP.refine_configs(cfg, {cfg["id"]})
        p1, p2 = self.B["chatterbox"]["param1"], self.B["chatterbox"]["param2"]
        self.assertTrue(new)
        for c in new:
            self.assertTrue(p1["min"] <= c["p1"] <= p1["max"] and p2["min"] <= c["p2"] <= p2["max"], c["id"])
            self.assertTrue((c["p1"] == 0.9) != (c["p2"] == 0.3), "exactly one setting moves")
            self.assertTrue(c["origin"].startswith("refine:"))
        self.assertNotIn(cfg["id"], {c["id"] for c in new})
        again = self.SP.refine_configs(cfg, {cfg["id"], *(c["id"] for c in new)})
        self.assertEqual(again, [])                                       # all already on the platter
        f5 = self.SP.refine_configs(self.SP._config("f5_tts", 32, 1.0), set())
        self.assertTrue(all(isinstance(c["p1"], int) for c in f5))        # whole-number steps stay ints

    def test_pick_lines_spans_categories_without_digits(self):
        bank = {"conversation": ["I really didn't think you would come back so soon tonight."],
                "intonation": ["Are you seriously going to wear that to the party tonight?", "Short one?"],
                "sibilance": ["She sells sea shells by the sea shore every single summer.", "Call 911 now please or else."],
                "everyday": ["I need to pick up milk and bread on the way home today."]}
        lines = self.SP.pick_lines(bank, 3, seed=0)
        self.assertEqual([l["category"] for l in lines], ["conversation", "intonation", "sibilance"])
        self.assertTrue(all(not re.search(r"\d", l["text"]) for l in lines))
        self.assertEqual(len(self.SP.pick_lines(bank, 5, seed=0)), 4)     # runs out gracefully

    def test_cer(self):
        self.assertEqual(self.SP.char_error_rate("ABC", "ABC"), 0.0)
        self.assertAlmostEqual(self.SP.char_error_rate("ABCD", "ABXD"), 0.25)
        self.assertEqual(self.SP.normalize_for_cer("Hi, it's 3 o'clock!"), "HI IT'S THREE O'CLOCK")

    @regression("F5 clips read as 18 semitones of pitch range: ~25% of voiced frames at ~94 Hz (creak or a "
                "pitch-tracker subharmonic) dominated the 10th percentile.",
                "Keep sample_platter.pitch_stats taking the range on frames near the median and reporting the rest as creak.")
    def test_pitch_range_ignores_creak_and_reports_it(self):
        rng = np.random.default_rng(0)
        voice = 235 * 2 ** (rng.uniform(-2, 2, 300) / 12)                   # +-2 semitones around 235 Hz
        st = self.SP.pitch_stats(np.concatenate([voice, np.full(100, 94.0)]))
        self.assertLess(st["pitch_range"], 4.5)
        self.assertAlmostEqual(st["creak"], 25.0, delta=1.0)
        self.assertEqual(self.SP.pitch_stats(np.array([200.0, 210.0]))["pitch_range"], None)

    def test_sibilance_reads_louder_s_sounds_closer_to_zero(self):
        sr, rng = 44100, np.random.default_rng(1)
        t = np.arange(int(0.3 * sr)) / sr
        vowel = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
        from scipy.signal import butter, sosfilt
        hiss = sosfilt(butter(6, [5000, 9000], "bandpass", fs=sr, output="sos"), rng.normal(0, 1, len(t)))
        hiss /= np.abs(hiss).max()
        quiet = np.concatenate([vowel, 0.03 * hiss] * 4)
        loud = np.concatenate([vowel, 0.3 * hiss] * 4)
        a, b = self.SP.sibilance(quiet, sr), self.SP.sibilance(loud, sr)
        self.assertIsNotNone(a)
        self.assertGreater(b, a + 10)
        self.assertIsNone(self.SP.sibilance(quiet, 16000))                  # no 4.5-10 kHz band at 16 kHz

    @regression("Platter reliability read 0-33% on clean clips: clip_quality_issues calls a tightly trimmed 2-3 s line "
                "'noisy' (its quietest 0.2 s is still speech) and a single full-scale sample 'clipping'.",
                "Keep sample_platter.clip_flags (not clip_quality_issues) deciding a platter clip's reliability.")
    def test_clip_flags_only_flag_real_defects(self):
        ok = {"dur": 2.4, "words": 7, "cer": 4.0, "clip_frac": 0.004}
        self.assertEqual(self.SP.clip_flags(ok), [])
        self.assertTrue(self.SP.clip_flags({**ok, "cer": 60.0}))
        self.assertTrue(self.SP.clip_flags({**ok, "dur": 0.2}))
        self.assertTrue(self.SP.clip_flags({**ok, "dur": 20.0}))          # 0.35 words/s: stalled
        self.assertTrue(self.SP.clip_flags({**ok, "clip_frac": 0.5}))

    def test_fit_is_100_when_the_clips_match_the_recordings(self):
        t = {"ltas": list(np.linspace(-1, 1, 64)), "match_ceiling": 99.0, "pitch": 250.0, "pitch_range": 5.0,
             "wps": 2.5, "sib": -8.0, "creak": 1.0, "cer": 30.0}
        same = {**t, "cer": 3.0}
        f = self.SP.fit(same, t, ok=3, total=3, accent={"score": 100.0})
        for k in self.SP.FIT_WEIGHTS:
            self.assertGreaterEqual(f[k], 99, k)
        self.assertGreaterEqual(f["overall"], 99)
        flat = self.SP.fit({**same, "pitch_range": 2.5, "sib": 0.0, "creak": 25.0}, t, ok=3, total=3)
        self.assertLess(flat["melody"], 50); self.assertLess(flat["sibilance"], 25); self.assertLess(flat["creak"], 5)
        self.assertLess(flat["overall"], f["overall"])
        self.assertEqual(f["usable"], 100.0)                              # reported, not weighted
        self.assertNotIn("reliability", self.SP.FIT_WEIGHTS)
        accented = self.SP.fit(same, t, ok=3, total=3, accent={"score": 40.0})
        self.assertAlmostEqual(f["overall"] - accented["overall"], 0.15 * 60, delta=0.2)   # accent pulls the overall down
        sparse = self.SP.fit({"cer": 3.0}, {}, ok=0, total=0)            # missing parts are left out, not zeroed
        self.assertEqual(sparse["overall"], 100.0)
        self.assertAlmostEqual(sum(self.SP.FIT_WEIGHTS.values()), 1.0)

    def _strategy_fixture(self, setup_parts, base_parts):
        cfg = {"fit": setup_parts}
        base = {"fit": base_parts, "label": "Amy"}
        return cfg, base

    def test_teachers_lock_rhythm_when_the_clips_are_flat_and_the_recordings_mumbly(self):
        """eg2 / F5: crisp but flat, creaky clips; mumbly 10-minute recordings."""
        cfg, base = self._strategy_fixture(
            {"clarity": 100, "melody": 20, "pace": 19, "creak": 8, "match": 65, "sibilance": 15, "pitch": 51},
            {"clarity": 47, "melody": 99, "pace": 51, "creak": 100})
        rec = {"clear": False, "enough": False, "cer": 31.0, "minutes": 10.4}
        t = self.SP.teachers(cfg, base, rec)
        self.assertEqual(t["pronunciation"]["best"], "setup")
        self.assertEqual(t["rhythm"]["best"], "base")
        self.assertEqual(t["timbre"]["best"], "setup")          # locking timbre to another person never helps
        self.assertTrue(t["timbre"]["weak"])
        steps = self.SP.recipe(cfg, base, rec, "Amy")
        self.assertEqual(steps[0]["match"], {"pronunciation": "reference", "rhythm": "base", "timbre": "reference"})
        self.assertEqual(len(steps), 2)                          # mumbly recordings -> the timbre-only blend
        self.assertEqual(steps[1]["match"], {"timbre": "reference", "rhythm": "base", "pronunciation": "base"})
        self.assertTrue(any("timbre" in w for w in steps[0].get("warnings", [])))

    def test_teachers_unlock_rhythm_when_the_clips_beat_the_base(self):
        cfg, base = self._strategy_fixture({"clarity": 90, "melody": 90, "pace": 85, "creak": 100, "match": 90},
                                           {"clarity": 60, "melody": 50, "pace": 40, "creak": 100})
        t = self.SP.teachers(cfg, base, {"clear": False, "enough": False})
        self.assertEqual(t["rhythm"]["best"], "setup")

    def test_clear_long_recordings_teach_directly_and_skip_the_blend(self):
        cfg, base = self._strategy_fixture({"clarity": 90, "melody": 40, "pace": 40, "match": 80}, {"clarity": 60, "melody": 90, "pace": 90})
        rec = {"clear": True, "enough": True, "cer": 8.0, "minutes": 45}
        t = self.SP.teachers(cfg, base, rec)
        self.assertEqual(t["rhythm"]["best"], "recordings")
        self.assertEqual(t["pronunciation"]["best"], "setup")    # the recordings never outrank crisp clips on clarity
        steps = self.SP.recipe(cfg, base, rec)
        self.assertEqual(len(steps), 1)
        self.assertIn("recordings", steps[0]["data"])

    def test_inherits_names_the_consequences_worst_first(self):
        t = {"pitch_range": 5.4, "wps": 2.1, "sib": -8.6, "creak": 0.0, "pitch": 272.0}
        s = {"cer": 2.0, "pitch_range": 2.5, "wps": 3.8, "sib": -1.0, "creak": 25.0, "pitch": 240.0}
        f = self.SP.fit({**s, "ltas": None}, t, 3, 3)
        out = self.SP.inherits(s, f, t)
        text = " ".join(x["text"] for x in out)
        for word in ("Flatter", "Faster", "louder", "Creak"):
            self.assertIn(word, text)
        self.assertNotIn("Consonants", text)                     # clear clips: no pronunciation warning
        self.assertEqual([x["score"] for x in out], sorted(x["score"] for x in out))
        self.assertEqual(self.SP.inherits(t, self.SP.fit({**t, "cer": 3.0}, t, 3, 3), t), [])

    def test_weights_are_twenty_lights_that_only_come_from_free_ones(self):
        L = self.SP.to_lights(self.SP.DEFAULT_WEIGHTS)
        self.assertEqual(sum(L.values()), self.SP.LIGHTS)
        self.assertEqual({k: v * self.SP.LIGHT for k, v in L.items()}, self.SP.to_points(self.SP.DEFAULT_WEIGHTS))
        same, capped = self.SP.set_level(L, "accent", L["accent"] + 2)           # all assigned: nothing to take
        self.assertTrue(capped)
        self.assertEqual(same, L)
        freed, _ = self.SP.set_level(L, "clarity", 1)                            # turn three off…
        more, capped = self.SP.set_level(freed, "accent", freed["accent"] + 5)   # …and only those three can go on
        self.assertTrue(capped)
        self.assertEqual(more["accent"], L["accent"] + 3)
        self.assertEqual(sum(more.values()), self.SP.LIGHTS)
        self.assertEqual({k: v for k, v in more.items() if k not in ("accent", "clarity")},
                         {k: v for k, v in L.items() if k not in ("accent", "clarity")})   # nobody else touched
        self.assertEqual(self.SP.to_lights({k: 0.0 for k in L}), {k: 0 for k in L})

    def test_weights_setting_drives_the_fit(self):
        from faily.core import settings as ST
        self.assertEqual(self.SP.current_weights(), self.SP.DEFAULT_WEIGHTS)
        ST.set_platter_weights({k: (100 if k == "accent" else 0) for k in self.SP.DEFAULT_WEIGHTS})
        try:
            w = self.SP.current_weights()
            self.assertEqual(w["accent"], 1.0)
            f = self.SP.fit({"cer": 3.0}, {}, 1, 1, accent={"score": 30.0})
            self.assertEqual(f["overall"], 30.0)                          # only accent counts now
            ST.set_platter_weights({k: 0 for k in self.SP.DEFAULT_WEIGHTS})
            self.assertEqual(sum(self.SP.current_weights().values()), 0)          # all lights off: no weights…
            self.assertIsNone(self.SP.fit({"cer": 3.0}, {}, 1, 1)["overall"])      # …so no overall, not the defaults
            ST.set_platter_weights({"clarity": 30, "accent": 10})                   # 8 of 20 lights: the rest stay free
            self.assertEqual(sum(self.SP.current_points().values()), 40)
            self.assertAlmostEqual(self.SP.current_weights()["clarity"], 0.75)
        finally:
            ST.set_platter_weights(None)
        self.assertEqual(self.SP.current_weights(), self.SP.DEFAULT_WEIGHTS)

    def _tree_state(self):
        st = self.SP.new_state("alice", "quick", self.SP.grid_configs("quick", ["chatterbox", "xtts_v2"]), [])
        a = st["configs"][0]
        kids = self.SP.refine_configs(a, {c["id"] for c in st["configs"]})
        st["configs"] += kids
        grandkids = self.SP.refine_configs(kids[0], {c["id"] for c in st["configs"]})
        st["configs"] += grandkids
        for i, c in enumerate(st["configs"]):
            c.update(status="done", fit={k: 50.0 + i for k in list(self.SP.FIT_WEIGHTS) + ["overall"]})
        return st, a, kids, grandkids

    def test_setups_form_a_tree_under_their_backend(self):
        st, a, kids, grandkids = self._tree_state()
        grid_ch = [c["id"] for c in self.SP.children_of(st, "chatterbox", None)]
        self.assertEqual(grid_ch, [c["id"] for c in self.SP.grid_configs("quick", ["chatterbox"])])
        self.assertEqual([c["id"] for c in self.SP.children_of(st, "chatterbox", a["id"])], [k["id"] for k in kids])
        self.assertEqual(self.SP.lineage(st, grandkids[0]["id"]), [a["id"], kids[0]["id"], grandkids[0]["id"]])
        self.assertEqual(self.SP.backends_in(st), ["chatterbox", "xtts_v2"])
        avg = self.SP.backend_average(st, "xtts_v2")
        xs = [c["fit"]["overall"] for c in st["configs"] if c["backend"] == "xtts_v2"]
        self.assertEqual(avg["n"], len(xs))
        self.assertAlmostEqual(avg["overall"], sum(xs) / len(xs), places=1)

    def test_cluster_centres_on_a_refined_setup_and_steps_out(self):
        st, a, kids, grandkids = self._tree_state()
        centre, shown = self.SP.cluster(st, "chatterbox")
        self.assertIsNone(centre)                                         # the backend average
        self.assertEqual(len(shown), len(self.SP.grid_configs("quick", ["chatterbox"])))
        self.SP.set_focus(st, "chatterbox", a["id"])                     # what REFINE does
        centre, shown = self.SP.cluster(st, "chatterbox")
        self.assertEqual(centre["id"], a["id"])
        self.assertEqual([c["id"] for c in shown], [k["id"] for k in kids])
        self.SP.set_visible(st, kids[1]["id"], False)                     # untick a child: it leaves the palette
        self.assertNotIn(kids[1]["id"], [c["id"] for c in self.SP.cluster(st, "chatterbox")[1]])
        self.SP.set_visible(st, grandkids[0]["id"], True)                 # tick one from a deeper level: the cluster moves there
        self.assertEqual(self.SP.focus_of(st, "chatterbox"), kids[0]["id"])
        self.SP.set_visible(st, kids[0]["id"], False)                     # untick the centre: step out a level
        self.assertEqual(self.SP.focus_of(st, "chatterbox"), a["id"])
        self.SP.set_visible(st, "xtts_v2", False)                         # a whole backend
        self.assertFalse(self.SP.is_visible(st, "xtts_v2"))
        self.SP.set_visible(st, st["configs"][3]["id"] if st["configs"][3]["backend"] == "xtts_v2" else
                            next(c["id"] for c in st["configs"] if c["backend"] == "xtts_v2"), True)
        self.assertTrue(self.SP.is_visible(st, "xtts_v2"))                # ticking one of its setups brings it back
        self.SP.set_focus(st, "chatterbox", "gone~1~1")                   # a stale focus falls back to the average
        self.assertIsNone(self.SP.cluster(st, "chatterbox")[0])

    def test_cluster_geometry(self):
        from faily.ui import platter_palette as PP
        for k in range(0, 5):
            centres, base = PP.cluster_layout(k)
            self.assertEqual(len(centres), k)
            for x, y in centres + [base]:
                self.assertTrue(0 < x < 100 and 0 < y < 100)
        two = PP.ring_around(50, 50, 2, 10)
        self.assertAlmostEqual(two[0][1], two[1][1])                      # two children sit side by side
        self.assertEqual(len(PP.ring_around(50, 50, 5, 10)), 5)

    def test_glyph_fill_is_stretched_for_contrast(self):
        from faily.ui import platter_palette as PP
        reach = lambda v: (PP.fill_radius(v, 20, 100) - 20) / 80
        self.assertEqual((reach(0), reach(100)), (0.0, 1.0))
        self.assertAlmostEqual(reach(50), 0.25)
        self.assertAlmostEqual(reach(90), 0.81)
        self.assertLess(reach(30), 0.1)                                   # weak scores sit near the middle
        self.assertGreater(reach(90) - reach(60), 0.3 * 1.4)             # gaps up high are wider than the scores' gap
        self.assertEqual(reach(150), 1.0)                                  # clamped

    @regression("With some categories at 0 lights, the rose dropped their slices, so it didn't match the SCORES bars "
                "(eight scores, only four slices).",
                "Keep platter_palette.slice_spans giving every category at least UNCOUNTED_SHARE of the ring (drawn dimmed).")
    def test_every_category_keeps_a_slice_even_with_no_lights(self):
        from faily.ui import platter_palette as PP
        w = {"clarity": 0.65, "match": 0.05, "sibilance": 0.05, "accent": 0.25}       # melody / pitch / pace / creak: 0
        spans = PP.slice_spans(w)
        self.assertEqual(set(spans), set(self.SP.FIT_WEIGHTS))
        self.assertAlmostEqual(sum(spans.values()), 360.0)
        for k in ("melody", "pitch", "pace", "creak"):
            self.assertAlmostEqual(spans[k], 360 * PP.UNCOUNTED_SHARE)
        self.assertAlmostEqual(spans["clarity"] / spans["accent"], 0.65 / 0.25)       # counted ones keep their ratio
        svg = PP.rose_svg({k: 50.0 for k in self.SP.FIT_WEIGHTS}, 96, weights=w)
        self.assertEqual(svg.count("<title>"), 8)
        self.assertIn("shown, not counted", svg)
        self.assertAlmostEqual(sum(PP.slice_spans(self.SP.DEFAULT_WEIGHTS).values()), 360.0)

    def test_graph_layout_separates_nodes_and_keeps_pinned_ones(self):
        import math
        from faily.ui import platter_palette as PP
        def nodes():
            out = [{"id": "c", "x": 50.0, "y": 50.0, "r": 60.0, "pinned": True}]
            out += [{"id": f"k{i}", "x": 50.0 + i * 0.5, "y": 50.0, "r": 45.0} for i in range(5)]   # all piled up
            return out
        a = nodes()
        PP.relax(a)
        self.assertEqual((a[0]["x"], a[0]["y"]), (50.0, 50.0))                       # pinned stays put
        px = [(n["x"] / 100 * PP.BOX_W, n["y"] / 100 * PP.BOX_H, n["r"]) for n in a]
        for i in range(len(px)):
            for j in range(i + 1, len(px)):
                d = math.hypot(px[i][0] - px[j][0], px[i][1] - px[j][1])
                self.assertGreater(d, (px[i][2] + px[j][2]) * 0.9, (a[i]["id"], a[j]["id"]))
            self.assertTrue(0 <= a[i]["x"] <= 100 and 0 <= a[i]["y"] <= 100)
        b = nodes()
        PP.relax(b)
        self.assertEqual([(n["x"], n["y"]) for n in a], [(n["x"], n["y"]) for n in b])   # deterministic
        svg = PP.edges_svg([((10, 10), (20, 20), "lit"), ((10, 10), (30, 30), "child"), ((10, 10), (40, 40), "base")])
        self.assertEqual(svg.count("<line"), 3)
        self.assertLess(svg.index('x2="30.00"'), svg.index('x2="20.00"'))           # the lit edge is drawn on top

    def test_custom_configurations_snap_hang_under_the_centre_and_never_duplicate(self):
        st, a, kids, grandkids = self._tree_state()
        c, made = self.SP.custom_config(st, "chatterbox", 0.07, 0.5, parent=a["id"])
        self.assertTrue(made)
        self.assertEqual((c["p1"], c["p2"], c["status"]), (0.05, 0.5, "pending"))      # snapped to the slider step
        self.assertEqual(self.SP.parent_id(c), a["id"])
        self.assertTrue(self.SP.is_custom(c))
        self.assertIn(c["id"], [x["id"] for x in self.SP.children_of(st, "chatterbox", a["id"])])
        again, made2 = self.SP.custom_config(st, "chatterbox", 0.05, 0.5)
        self.assertFalse(made2)
        self.assertIs(again, c)
        top, _ = self.SP.custom_config(st, "f5_tts", 33, 9)                              # clamped into range
        self.assertEqual((top["p1"], top["p2"]), (32, 2.0))
        self.assertIsNone(self.SP.parent_id(top))

    def test_blend_splits_lights_evenly_and_moves_only_free_ones(self):
        st = self.SP.new_state("x", "quick", self.SP.grid_configs("quick", ["chatterbox", "f5_tts"]), [])
        for c in st["configs"]:
            c["status"] = "done"
        a, b, c3 = (c["id"] for c in st["configs"][:3])
        self.assertTrue(self.SP.add_to_blend(st, a))
        self.assertTrue(self.SP.add_to_blend(st, b))
        self.assertEqual(self.SP.blend(st), {a: 50, b: 50})
        self.assertFalse(self.SP.add_to_blend(st, a))                       # already in
        self.assertFalse(self.SP.add_to_blend(st, "nope~1~1"))
        self.SP.add_to_blend(st, c3)
        self.assertEqual(sorted(self.SP.blend(st).values()), [30, 35, 35])
        self.assertTrue(self.SP.set_blend_level(st, a, 15))                 # nothing free: capped
        self.SP.set_blend_level(st, b, 1)                                    # frees lights…
        self.assertFalse(self.SP.set_blend_level(st, a, 13))                # …a takes them
        self.assertEqual(sum(self.SP.blend(st).values()), 100)
        self.SP.remove_from_blend(st, a)
        self.assertEqual(self.SP.blend(st), {b: 50, c3: 50})                # re-split evenly
        st["configs"][1]["status"] = "pending"                              # a member that isn't sampled drops out
        self.assertEqual(list(self.SP.blend(st)), [c3])
        shares = self.SP.blend_shares(st)
        self.assertEqual([round(sh, 2) for _, sh in shares], [1.0])

    def test_blend_lines_split_every_category(self):
        from faily.modules.inflation import ScriptLine
        lines = [ScriptLine(cat, f"{cat}{i}") for cat in ("conversation", "sibilance", "angry") for i in range(5)]
        a, b = self.SP.blend_lines(lines, [0.5, 0.5])
        self.assertEqual(len(a) + len(b), 15)
        for cat in ("conversation", "sibilance", "angry"):
            self.assertIn(sum(1 for l in a if l.category == cat), (2, 3))   # each member covers every category
        self.assertEqual(abs(len(a) - len(b)), 1)                            # spare lines rotate between members
        self.assertEqual({l.text for l in a} & {l.text for l in b}, set())
        three = self.SP.blend_lines(lines, [0.6, 0.2, 0.2])
        self.assertEqual([len(x) for x in three], [9, 3, 3])
        self.assertEqual(self.SP.blend_lines(lines, []), [])

    def test_state_roundtrip_and_ranking(self):
        make_char("alice", refs=1)
        cfgs = self.SP.grid_configs("quick", ["chatterbox"])
        st = self.SP.new_state("alice", "quick", cfgs, [{"category": "conversation", "text": "Hello there friend."}])
        cfgs[0].update(status="done", fit={"overall": 40}); cfgs[1].update(status="done", fit={"overall": 80})
        cfgs[2]["status"] = "running"
        self.SP.save_state("alice", st)
        got = self.SP.load_state("alice")
        self.assertEqual(got["configs"][2]["status"], "pending")            # interrupted -> runs again
        self.assertEqual([c["fit"].get("overall") for c in self.SP.ranked(got)], [80, 40, None])
        self.assertTrue(str(self.SP.platter_dir("alice")).endswith("alice/sample_platter"))
        self.SP.clear("alice")
        self.assertIsNone(self.SP.load_state("alice"))

    def test_estimate_prefers_measured_speed(self):
        cfgs = self.SP.grid_configs("quick", ["xtts_v2"])
        guess = self.SP.estimate_seconds(cfgs, 3)
        fast = self.SP.estimate_seconds(cfgs, 3, {"configs": [{"backend": "xtts_v2", "gen_seconds_per_clip": 1.0}]})
        self.assertLess(fast, guess)

    def _fake_run(self, cancel_after=None):
        import contextlib
        make_char("alice", refs=2)
        lines = [{"category": "conversation", "text": "One two three four five."},
                 {"category": "intonation", "text": "Is this the sixth line here?"}]
        st = self.SP.new_state("alice", "quick", [self.SP._config("chatterbox", 0.5, 0.5),
                                                  self.SP._config("xtts_v2", 0.75, 1.0)], lines)
        calls, cancel = [], [False]

        def fake_generate(text, ref, prog, out_dir, backend, p1, p2, ref_text, char):
            calls.append((backend, p1, p2, text))
            if cancel_after and len(calls) >= cancel_after:
                cancel[0] = True
            return write_wav(Path(out_dir) / f"gen{len(calls)}.wav", speechish(2.0, seed=len(calls)))

        @contextlib.contextmanager
        def fake_ref(*a, **k):
            yield Path("ref.wav"), "ref text"
        meas = lambda p, text, with_clarity=True: {"ltas": list(np.linspace(-1, 1, 64)), "dur": 2.0, "words": 5,
                                                   "pitch": 250.0, "pitch_range": 4.0, "creak": 0.0, "cer": 5.0, "sib": -9.0}
        with mock.patch.object(self.SP, "generate", fake_generate), mock.patch.object(self.SP, "build_ref_audio", fake_ref), \
                mock.patch.object(self.SP, "measure_clip", meas), \
                mock.patch.object(self.SP, "run_base", mock.AsyncMock(return_value=None)), \
                mock.patch.object(self.SP, "recordings_profile", lambda t, c=None: {"clear": False, "enough": False}), \
                mock.patch.object(self.SP, "target_metrics", lambda c: {"ltas": list(np.linspace(-1, 1, 64)), "pitch": 250.0,
                                                                        "pitch_range": 5.0, "wps": 2.5, "sib": -9.0, "creak": 0.0}):
            out = asyncio.run(self.SP.run("alice", st, cancel))
        return out, calls

    def test_run_scores_every_setup_on_the_same_lines(self):
        out, calls = self._fake_run()
        self.assertEqual(len(calls), 6)                                             # 2 lines + the accent line, x 2
        self.assertEqual({c[3] for c in calls[:3]}, {c[3] for c in calls[3:]})     # same lines for each setup
        from faily.modules.accent import MARKER_LINE
        self.assertIn(MARKER_LINE, {c[3] for c in calls})
        for c in out["configs"]:
            self.assertEqual(c["status"], "done")
            self.assertEqual([x["path"].rsplit("/", 1)[-1] for x in c["clips"]], ["line1.wav", "line2.wav", "line3.wav"])
            self.assertTrue((P.CHARACTERS_DIR / "alice" / c["clips"][0]["path"]).exists())
            self.assertIsNotNone(c["fit"]["overall"])
        self.assertEqual(self.SP.load_state("alice")["configs"][1]["status"], "done")

    def test_stopping_mid_setup_leaves_it_to_run_again(self):
        out, calls = self._fake_run(cancel_after=3)
        st = {c["backend"]: c["status"] for c in out["configs"]}
        self.assertEqual(st, {"chatterbox": "done", "xtts_v2": "pending"})
        self.assertEqual(next(c for c in out["configs"] if c["backend"] == "xtts_v2")["clips"], [])

    def test_wizard_offers_the_platter_and_applies_its_pick(self):
        import inspect
        from faily.ui.tabs import inflation_dialog as D
        src = inspect.getsource(D.open_inflation_dialog)
        self.assertIn("build_platter_panel(char_name, has_transcripts, _platter_use, _platter_continue)", src)
        self.assertLess(src.index('ui.step("Sample Platter")'), src.index('ui.step("Timbral Direction")'))   # first screen
        self.assertIn("_rebuild_params((p1, p2))", src)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--report" in argv:
        i = argv.index("--report")
        ReportingRunner.report_path = str(Path(os.environ.get("FAILY_TEST_CWD", ROOT)) / argv[i + 1]) \
            if not Path(argv[i + 1]).is_absolute() else argv[i + 1]
        del argv[i:i + 2]
    try:
        unittest.main(testRunner=ReportingRunner, verbosity=1, argv=[sys.argv[0]] + argv)
    finally:
        os.chdir(ROOT)
        shutil.rmtree(SANDBOX, ignore_errors=True)
