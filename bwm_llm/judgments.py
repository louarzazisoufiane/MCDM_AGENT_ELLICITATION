"""Parsing / validation of an agent's JSON answer + the record stored for each (agent, round, task)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class Judgment:
    best: str
    worst: str
    a_b: dict[str, int]
    a_w: dict[str, int]
    rationale: dict[str, str] = field(default_factory=dict)


@dataclass
class JudgmentRecord:
    agent_id: str
    group: str
    round: int
    task_id: str
    best: str
    worst: str
    a_b: dict[str, int]
    a_w: dict[str, int]
    weights: dict[str, float]
    xi: float
    consistency_ratio: float
    attempts: int
    accepted: bool            # xi <= threshold
    rationale: dict[str, str]


def _as_scale_int(value, where: str) -> int:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: '{value}' is not a number")
    if f != int(f) or not 1 <= int(f) <= 9:
        raise ValueError(f"{where}: {value} is not an integer between 1 and 9")
    return int(f)


def parse_judgment(text: str, codes: list[str]) -> Judgment:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("no JSON object found in the answer")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}")

    for key in ("best", "worst", "best_to_others", "others_to_worst"):
        if key not in data:
            raise ValueError(f"missing key '{key}'")
    best, worst = data["best"], data["worst"]
    if best not in codes or worst not in codes:
        raise ValueError(f"best/worst must be among {codes}")
    if best == worst:
        raise ValueError("best and worst must be different criteria")

    a_b = {c: _as_scale_int(data["best_to_others"].get(c), f"best_to_others[{c}]") for c in codes}
    a_w = {c: _as_scale_int(data["others_to_worst"].get(c), f"others_to_worst[{c}]") for c in codes}
    if a_b[best] != 1:
        raise ValueError("best_to_others of the best criterion must be 1")
    if a_w[worst] != 1:
        raise ValueError("others_to_worst of the worst criterion must be 1")
    if a_b[worst] != a_w[best]:
        raise ValueError("'best over worst' must be the same in both vectors "
                         f"(best_to_others[{worst}]={a_b[worst]} vs others_to_worst[{best}]={a_w[best]})")
    rationale = {k: str(v) for k, v in (data.get("rationale") or {}).items()}
    return Judgment(best, worst, a_b, a_w, rationale)
