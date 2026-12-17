"""TRAINING tab: the recommended training path for the clips the character has now (modules/training_path.py)."""
from typing import Callable

from nicegui import run as ni_run
from nicegui import ui

from faily.core import refs
from faily.modules import training_path as TP

_DIM = "text-[#555] font-mono text-[10px] leading-snug"
_LBL = "text-[#555] font-mono text-[9px] tracking-widest"
_PARTS = {"clarity": "CLARITY", "match": "VOICE", "melody": "MELODY", "pace": "PACE", "creak": "SMOOTH",
          "sibilance": "SIBILANCE", "pitch": "PITCH", "accent": "ACCENT"}
_WHO = {"setup": "the kept inflated clips", "base": "the base voice (locked)", "recordings": "the recordings"}


def build_training_path(name: str, *, rebuild: Callable[[], None], on_change: Callable[[], None]) -> None:
    plan = TP.advise(name)
    if not plan:
        ui.label("No active clips to advise on yet.").classes(_DIM)
        return
    g = plan["groups"]
    with ui.column().classes("w-full gap-1"):
        ui.label(f"{plan['scored']} of {plan['clips']} active clips scored by QUALIFY"
                 + (" — provisional" if plan["provisional"] else "")).classes(
            ("text-amber-300" if plan["provisional"] else "text-[#888]") + " font-mono text-[10px]")
        if plan["scored"] < plan["clips"]:
            prog = ui.label("").classes(_DIM)

            async def score_rest(btn=None):
                prog.set_text("scoring… (about a second per clip)")
                state = [0]

                def on_prog(i, n, _stem=""):
                    state[0] = i
                cancel = [False]
                try:
                    n = await ni_run.io_bound(TP.score_missing, name, on_prog, cancel)
                except Exception as exc:                     # noqa: BLE001
                    prog.set_text(f"couldn't score: {exc}")
                    return
                ui.notify(f"scored {n} clips", type="positive")
                rebuild()

            ui.button("SCORE THE REST", icon="speed", on_click=score_rest).props("flat dense color=amber").classes(
                "font-mono text-[10px] self-start")

        # who teaches what
        if plan["teachers"]:
            ui.label("WHO SHOULD TEACH EACH PART").classes(_LBL + " mt-1")
            for aspect, t in plan["teachers"].items():
                with ui.row().classes("items-baseline gap-2 no-wrap"):
                    ui.label(aspect.upper()).classes("text-[#aaa] font-mono text-[10px] w-28 shrink-0")
                    ui.label(f"{_WHO[t['best']]}").classes(
                        ("text-amber-300" if t["weak"] else "text-[#cfe0cf]") + " font-mono text-[10px]")
                    ui.label(t["why"]).classes(_DIM)

        # the kept clips' part scores
        parts = g["inflated"].get("parts") or {}
        if any(v is not None for v in parts.values()):
            ui.label("INFLATED CLIPS (the ones that stay in) — AVERAGE SCORE PER PART").classes(_LBL + " mt-1")
            with ui.row().classes("gap-3 flex-wrap"):
                for k, lab in _PARTS.items():
                    v = parts.get(k)
                    ui.label(f"{lab} {'–' if v is None else f'{v:.0f}'}").classes(
                        ("text-amber-300" if v is not None and v < 60 else "text-[#aaa]") + " font-mono text-[10px]")
        if plan["backends"]:
            ui.label("BY BACKEND (kept clips)").classes(_LBL + " mt-1")
            for b, e in plan["backends"].items():
                ui.label(f"{b}: overall {e['overall']:.0f} · {e['kept']} kept"
                         + (f" · {e['weak']} to leave out" if e["weak"] else "")).classes(_DIM)

        # the staged path
        for i, st in enumerate(plan["stages"]):
            with ui.column().classes("w-full gap-0 mt-2 px-2 py-1 rounded bg-[#0d0d0d]"):
                ui.label(st["title"].upper()).classes("text-amber-400 font-mono text-[10px] tracking-widest")
                ui.label(f"learn from: {st['data']} · MATCH " + ", ".join(
                    f"{a} → {'clips' if v == 'reference' else 'base'}" for a, v in st["match"].items())
                    + f" · learning rate {st['lr']:g} × {st['epochs']} epochs").classes("text-[#ccc] font-mono text-[10px]")
                ui.label(st["why"]).classes(_DIM)
                for w in st.get("warnings", []):
                    ui.label("⚠ " + w).classes("text-amber-300 font-mono text-[10px] leading-snug")
                if i == 0:
                    def apply(_=None):
                        got = TP.apply_stage(plan, 0)
                        ui.notify("MATCH, learning rate and epochs set for stage 1", type="positive")
                        rebuild()
                    ui.button("APPLY STAGE 1 SETTINGS", icon="done", on_click=apply).props("flat dense color=amber").classes(
                        "font-mono text-[10px] self-start")

        for n in plan["notes"]:
            ui.label("• " + n).classes("text-[#bbb] font-mono text-[10px] leading-snug")
        if plan["weak"]:
            def drop(_=None):
                k = refs.set_active(name, list(plan["weak"]), False)
                ui.notify(f"switched off {k} clips", type="positive")
                on_change()
                rebuild()
            ui.button(f"SWITCH OFF THE {len(plan['weak'])} WEAK INFLATED CLIPS", icon="visibility_off", on_click=drop).props(
                "flat dense color=amber").classes("font-mono text-[10px] self-start")
        ui.label("Built from QUALIFY's scores of the active clips with the platter's rules (which source teaches each part, "
                 "staged plan from the eg2 experiments). Switched-off clips are kept, not deleted.").classes(_DIM)
