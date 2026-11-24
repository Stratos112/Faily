import json
import os
import shutil
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent.parent
# Local config/secrets live in their own dir so Docker can volume-mount it —
# the project root itself is baked into the image and lost on rebuild.
CONFIG_DIR = Path(os.environ.get("FAILY_CONFIG_DIR") or _PROJECT_ROOT / "config")


def config_file(name: str) -> Path:
    """Path to a file in CONFIG_DIR, moving it over from the project root
    first if an older install left it there."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / name
    legacy = _PROJECT_ROOT / name
    if not path.exists() and legacy.exists():
        shutil.move(str(legacy), str(path))
    return path


_SETTINGS_FILE = config_file("faily_settings.json")
_DEFAULTS: dict = {
    "default_base_voice": "amy",
    # Piper fine-tune learning rate. The lessac base checkpoint is at ~1.5e-4
    # (2e-4 decayed over 2000+ epochs); this restarts lower for gentler,
    # smoother late-stage convergence.
    "piper_learning_rate": 5e-5,
    # How many MORE epochs a training run fine-tunes for (on top of the checkpoint's own).
    # Fine-tunes on ~2 h of clips converge in tens of epochs, not hundreds.
    "piper_epochs": 10,
    # Per aspect: "base" = keep the base voice's, "reference" = learn from the
    # clips. See modules/piper.MATCH_ASPECTS.
    "piper_match_timbre": "reference",
    "piper_match_rhythm": "base",
    "piper_match_pronunciation": "base",
    # Which clips zero-shot generation (SPEAK / TUNE) clones from: "all" = recordings plus
    # inflated clips (more stable), "live" = the real recordings only (more authentic).
    "zero_shot_reference": "all",
    # Sample platter: how many of 100 points each score category gets ({category: points}).
    # None = the defaults in modules/sample_platter.DEFAULT_WEIGHTS.
    "platter_weights": None,
}


def load_settings() -> dict:
    if _SETTINGS_FILE.exists():
        try:
            stored = json.loads(_SETTINGS_FILE.read_text())
            return {**_DEFAULTS, **stored}
        except Exception:
            pass
    return dict(_DEFAULTS)


def save_settings(data: dict) -> None:
    _SETTINGS_FILE.write_text(json.dumps(data, indent=2))


def get_default_base_voice() -> str:
    return load_settings()["default_base_voice"]


def set_default_base_voice(key: str) -> None:
    data = load_settings()
    data["default_base_voice"] = key
    save_settings(data)


def get_piper_learning_rate() -> float:
    return float(load_settings()["piper_learning_rate"])


def set_piper_learning_rate(lr: float) -> None:
    data = load_settings()
    data["piper_learning_rate"] = float(lr)
    save_settings(data)


def get_piper_epochs() -> int:
    return max(1, int(load_settings()["piper_epochs"]))


def set_piper_epochs(n: int) -> None:
    data = load_settings()
    data["piper_epochs"] = max(1, int(n))
    save_settings(data)


def get_zero_shot_reference() -> str:
    return "live" if load_settings().get("zero_shot_reference") == "live" else "all"


def set_zero_shot_reference(mode: str) -> None:
    data = load_settings()
    data["zero_shot_reference"] = "live" if mode == "live" else "all"
    save_settings(data)


def get_piper_match() -> dict:
    d = load_settings()
    return {a: d[f"piper_match_{a}"] for a in ("timbre", "rhythm", "pronunciation")}


def set_piper_match(aspect: str, choice: str) -> None:
    data = load_settings()
    data[f"piper_match_{aspect}"] = choice
    save_settings(data)




def get_platter_weights() -> dict | None:
    w = load_settings().get("platter_weights")
    return dict(w) if isinstance(w, dict) else None


def set_platter_weights(points: dict | None) -> None:
    data = load_settings()
    data["platter_weights"] = {k: int(v) for k, v in points.items()} if points else None
    save_settings(data)
