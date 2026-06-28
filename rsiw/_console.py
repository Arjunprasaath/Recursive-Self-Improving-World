"""Minimal pretty-print helpers for clear terminal output.  No extra deps."""

from __future__ import annotations

import sys

# ANSI color codes
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_CYAN   = "\033[36m"
_GREEN  = "\033[32m"
_YELLOW = "\033[33m"
_RED    = "\033[31m"
_BLUE   = "\033[34m"
_MAGENTA = "\033[35m"

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"{code}{text}{_RESET}" if _USE_COLOR else text


def banner(gen_num: int, total_gens: int, difficulty: int, max_difficulty: int, template: str) -> None:
    width = 60
    title = f"  RSIW  ▸  Generation {gen_num}/{total_gens}  ▸  Difficulty {difficulty}/{max_difficulty}  ▸  {template}  "
    pad = max(0, width - len(title))
    line = "═" * width
    print()
    print(_c(_BOLD + _CYAN, f"╔{line}╗"))
    print(_c(_BOLD + _CYAN, f"║{title}{' ' * pad}║"))
    print(_c(_BOLD + _CYAN, f"╚{line}╝"))


def phase(num: int, total: int, icon: str, label: str) -> None:
    tag = _c(_BOLD, f"[{num}/{total}]")
    print(f"\n{tag} {icon}  {_c(_BOLD, label)}")


def substep(msg: str, end: str = "\n") -> None:
    print(_c(_DIM, f"     {msg}"), end=end, flush=True)


def ok(msg: str) -> None:
    print(_c(_GREEN, f"     ✓  {msg}"))


def warn(msg: str) -> None:
    print(_c(_YELLOW, f"     ⚠  {msg}"), file=sys.stderr)


def error(msg: str) -> None:
    print(_c(_RED, f"     ✗  {msg}"), file=sys.stderr)


def metric_row(**kwargs: object) -> None:
    parts = [f"{k}={_c(_BOLD, str(v))}" for k, v in kwargs.items()]
    print("     " + "  |  ".join(parts))


def decision_box(action: str, reason: str, target_difficulty: int) -> None:
    ACTION_ICONS = {
        "promote_complexity": ("▲", _GREEN),
        "retry_reward_or_more_training": ("↺", _YELLOW),
        "rollback_or_simplify": ("▼", _RED),
        "repair_world": ("⚒", _MAGENTA),
    }
    icon, color = ACTION_ICONS.get(action, ("→", _CYAN))
    print()
    print(_c(_BOLD + color, f"  {'─'*56}"))
    print(_c(_BOLD + color, f"  {icon}  {action.upper().replace('_', ' ')}  →  difficulty {target_difficulty}"))
    print(_c(_DIM,           f"     Reason: {reason}"))
    print(_c(_BOLD + color, f"  {'─'*56}"))
