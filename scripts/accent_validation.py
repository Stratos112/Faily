# Checks the accent profile on Piper voices of KNOWN accents (3 US + 4 GB). usage: python scripts/accent_validation.py SCRATCHDIR
# SCRATCHDIR/gb/ needs en_GB-{alan-medium,alba-medium,jenny_dioco-medium,southern_english_female-low}.onnx from rhasspy/piper-voices.
import sys, random, json, itertools
from pathlib import Path
import numpy as np
from faily.modules import piper, accent_space as AS
from faily.modules.inflation import load_script_bank
S = Path(sys.argv[1]); out = S / "val"; out.mkdir(exist_ok=True)
bank = load_script_bank()
lines = []
for cat in ("conversation", "everyday", "intonation"):
    lines += bank.get(cat, [])[:80]
random.seed(1); lines = random.sample(lines, 48)
voices = {"lessac": piper.sample_onnx_path("lessac"), "amy": piper.sample_onnx_path("amy"), "hfc_f": piper.sample_onnx_path("hfc_female"),
          **{n: S / "gb" / f"en_GB-{n}.onnx" for n in ("alan-medium", "alba-medium", "jenny_dioco-medium", "southern_english_female-low")}}
raw = {}
for name, onnx in voices.items():
    cache = out / f"{name}.json"
    if cache.exists():
        raw[name] = json.loads(cache.read_text()); continue
    clips = []
    for i, text in enumerate(lines):
        wav = out / f"{name}_{i}.wav"
        if not wav.exists():
            piper.infer(text, onnx, wav)
        clips.append(AS.measure_clip(wav, text))
    raw[name] = clips; cache.write_text(json.dumps(clips))
    print(name, "tokens", sum(len(c["tokens"]) for c in clips), "scored", sum(1 for c in clips for t in c["tokens"] if t["f"]), flush=True)
names = list(voices)
print("rows = voice scored, cols = target")
print(" " * 28 + "".join(f"{n[:9]:>10}" for n in names))
for me in names:
    row = []
    for tg in names:
        if me == tg: row.append("   -"); continue
        # target = other voice's clips, fallback none; halves to avoid same-lines advantage
        sc = AS.score(raw[me], AS.targets(raw[tg], None))
        row.append(f"{sc['score']:.0f}" if sc else "n/a")
    print(f"{me:28}" + "".join(f"{r:>10}" for r in row))
sc = AS.score(raw["alan-medium"], AS.targets(raw["lessac"], None)); print(json.dumps(sc["groups"]), sc["timing"])
sc = AS.score(raw["amy"], AS.targets(raw["lessac"], None)); print(json.dumps(sc["groups"]), sc["timing"])
half=len(raw["lessac"])//2
for n in ("lessac","amy"):
    sc=AS.score(raw[n][half:], AS.targets(raw[n][:half], None)); print("self", n, sc["score"], sc["groups"])
us=[n for n in names[:3]]; gb=names[3:]
uu=[AS.score(raw[a],AS.targets(raw[b],None))["score"] for a in us for b in us if a!=b]
ug=[AS.score(raw[a],AS.targets(raw[b],None))["score"] for a in gb for b in us]
print("US-US mean", round(np.mean(uu),1), "GB-vs-US mean", round(np.mean(ug),1))
