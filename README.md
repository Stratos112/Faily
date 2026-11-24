# Faily

Local neural-net audio framework — TTS, voice cloning, and SFX. Built for sound design, game development, and digital media production.

---

## Tools

One pipeline: create a character, generate its voice, layer in sound, polish, and feed the result back in.

| Tab | What it does |
|---|---|
| **CHARACTERS** | Character library — ADD CHARACTER (upload recordings → split & qualify → try the voice zero-shot → save), browse/manage everyone you've built, train a character-specific Piper voice model |
| **SPEAK** | Generate lines — expression engine (style-driven delivery + voice conversion) or a trained Piper model, whichever the character has |
| **FOLEY** | Text-prompted sound effect generation |
| **EDIT** | Trim, pitch-shift, speed-adjust, denoise, and mix any generated clip |
| **DAW** | 3-track mixer to assemble clips from any tab into a final piece |

---

## Setup

Faily runs headless on a Linux machine with an NVIDIA GPU and is used from a browser. It is developed and run inside a shared VS Code dev container (one container for all projects in `~/projects`; Faily is just a folder in it, with the GPU passed through via `--gpus=all`). Any Debian/Ubuntu machine works the same way.

**Requirements**
- NVIDIA GPU, 8 GB+ VRAM (Blackwell / RTX 50xx supported: everything runs on CUDA 12.8 builds)
- ~40 GB of disk for the venvs plus downloaded models

**Install and run**
```bash
bash scripts/setup_linux.sh      # apt packages, uv, both venvs, data; rerunnable
python3 main.py                  # re-launches itself under .venv/bin/python
```
Open `http://localhost:7842` (the dev container forwards port 7842). Stop with Ctrl+C.

The script can also run single phases (`system`, `main`, `piper`, `app`, `data`); see its header. It ends with a summary of any backend that failed to install. Everything lives inside the project folder, so rebuilding the dev container loses nothing:

| Folder | Contents |
|---|---|
| `outputs/` | `characters/` (everything per character), `foley/`, `misc/` |
| `models/` | downloaded model weights (HuggingFace cache in `models/hf`, Coqui in `models/vc/coqui`, Seed-VC repo + weights) |
| `piper_checkpoints/` | Piper base voices for training |
| `config/` | settings + saved HF token |
| `.venv/`, `piper_venv/`, `.python/` | the two virtualenvs and the uv-managed Pythons they run on |

The `data` phase clones Seed-VC and downloads the Piper base checkpoint (~800 MB). Models download on first use.

**Tests**
```bash
bash scripts/test_faily.sh       # syntax/import checks + starts the server and probes it
```

**Environment variables**
- `HF_TOKEN`: HuggingFace token for gated models (Stable Audio Open). Alternatively, paste one into Settings (gear icon).
- `FAILY_CONFIG_DIR`: where settings and the saved token live (default `config/`)
- `HF_HOME`: HuggingFace cache location (default `models/hf`)
- `FAILY_PASSWORD` / `FAILY_USER`: turn on a browser login (HTTP Basic auth; user defaults to `faily`). Off when unset.
- `FAILY_VRAM_RESERVE_GB`: before loading a model, Faily unloads the least recently used ones until this much VRAM is free (default `6`). Lower it to keep more models warm; raise it if you run other GPU work alongside.

Set them in the shell before starting, for example `FAILY_PASSWORD=change-me python3 main.py`.

**Security:** By default Faily has no login. Anyone who can reach port 7842 can use it, including uploading files and running GPU jobs. That's fine on a trusted home network. Otherwise, set `FAILY_PASSWORD`. If the server is reachable from the internet, also put it behind a TLS reverse proxy (e.g. Caddy or nginx). Basic auth over plain HTTP sends the password in cleartext.

---

## TODO

- **Accent detection** — zero-shot clips pick up accents (eg2's Chatterbox clips: a Southern twang plus an Australian inflection; earlier British and Asian influences too). It matters for training: Piper is fed American (en-us espeak) phonemes, so an accented clip teaches the wrong sound for a phoneme. Whisper can't help (its language ID calls every English accent "en" and its language model smooths pronunciations away). Options, most targeted first:
  1. **Marker words + forced alignment + formants** — a lightweight version is BUILT (`faily/modules/accent.py`, in the sample platter; see CLAUDE.md). Extending it (more markers, auto-qualify flag, reference-clip drift) is still open. Give the sample platter a couple of marker sentences, locate each marker word with the wav2vec2 aligner auto-qualify already uses, and measure formants there (Praat via `parselmouth`, not installed yet): PRICE vowel glide in "I / my / ride" (Southern flattens it to "rahd"), FACE vowel onset in "day / late" (Australian "die" for "day"), the F3 dip of r in "car / far / here" (absent = non-rhotic: Australian/British), PEN-PIN merger (Southern), GOOSE fronting in "too / you", stressed-vowel lengthening (drawl). Baseline = the same marker words found in the character's own transcribed recordings, plus the base voice as General American; same voice throughout, so no cross-speaker normalisation. Reports read like "PRICE vowel glides 70% less than in her recordings (Southern marker)". ~1 s per setup. Only catches accents that have markers. Validate first on eg2's Chatterbox vs F5 clips against what was heard.
  2. **Phoneme recognizer** (candidate: `facebook/wav2vec2-lv-60-espeak-cv-ft`, untested here): transcribe the IPA actually spoken and compare with the expected en-us phonemes — general, no hand-made markers; risk: such models are trained to be accent-tolerant and may normalise a mild accent away.
  3. **Pretrained accent classifier** (US / England / Australia / India …): easiest to read, but "Southern US" is rarely its own class, and the common CommonAccent classifiers need a toolkit this project removed on purpose — find one that loads through transformers.
  Uses once it works: an ACCENT score in the sample platter (REFINE may find e.g. a Chatterbox CFG setting that keeps the scores but loses the accent), an auto-qualify flag/reject for drifting clips, and spotting reference clips that cause drift.
- **EQ** — a tone-shaping EQ for clips (edit tab and/or batch over training data), e.g. to pull a dark or boomy recording, or a harsh zero-shot batch, toward the target's spectrum before training.
- **De-ess compression** — a de-esser (sibilance-band compressor) for clips and as an optional batch step on inflated data. F5 clips put "s" sounds about as loud as the vowels (eg2's recordings: ~8.6 dB under), and Piper models trained on them inherit sharp, loud "s" sounds. Pairs with the sample platter's S-SOUNDS score.
- **Real speaker-similarity scoring for generated clips** — gate and rank generated/inflated clips by how close they sound to the real recordings (WavLM-SV or ECAPA embeddings against the centroid of the character's live clips, threshold calibrated on those clips). Use it to reject drifted clips and to pick the best of several takes. Deferred as too large for now; the old x-vector check was dropped because it scored every clip 0.93–0.97.
- **Expressive Piper output** — Piper has no style/emotion conditioning. Research a backend with native style conditioning (e.g. StyleTTS2) compatible with the torch 2.11+cu128/Blackwell stack, as an alternative to Piper for CHARACTER training.
- **New FOLEY backends** — before adding one, confirm it installs via `scripts/setup_linux.sh` on the cu128 stack and actually run a generation with it. Tango 2 and AudioGen were already tried and dropped for failing this.
- **Promote-to-ref-pool prominence** — saving a good generation back into a character's reference pool already works from any clip; surface it more (e.g. auto-suggest after favoriting).
- **RVC-trained-model voice conversion** — a lighter-weight trained-model path than a full Piper fine-tune; worth prioritizing if Piper's data requirements (30–200+ clips for good results) prove too heavy for most characters.
- **YouTube URL scraper** — paste a link in ADD CHARACTER, pull reference audio automatically instead of manual upload.

---

All Rights Reserved, Sky Vercauteren 2026
