"""Phase II of the paper: 12 agents x 3 independent rounds x 7 BWM tasks = 252 judgments."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

from .agents import AGENTS, AgentProfile, build_system_prompt, build_task_prompt
from .bwm import solve_bwm
from .hierarchy import Task
from .judgments import JudgmentRecord, parse_judgment
from .llm_client import LLMClient


@dataclass
class RunConfig:
    rounds: int = 3
    threshold: float = 0.10     # xi* acceptability threshold (Rezaei 2016)
    max_retries: int = 2        # re-ask the agent when answer is invalid or xi* > threshold
    workers: int = 2


def run_one(client: LLMClient, agent: AgentProfile, task: Task, rnd: int, cfg: RunConfig) -> JudgmentRecord:
    system = build_system_prompt(agent)
    messages = [{"role": "user", "content": build_task_prompt(task)}]
    last = None
    for attempt in range(cfg.max_retries + 1):
        text = client.complete(system, messages,
                               key=f"{agent.agent_id}|round{rnd}|{task.task_id}|attempt{attempt}",
                               meta={"codes": task.codes, "task_id": task.task_id, "agent": agent.agent_id})
        try:
            j = parse_judgment(text, task.codes)
            res = solve_bwm(task.codes, j.best, j.worst, j.a_b, j.a_w)
            last = (j, res, attempt)
            if res.xi <= cfg.threshold:
                break
            feedback = (f"Your judgments are too inconsistent (xi*={res.xi:.3f} > {cfg.threshold}). "
                        "Revise the comparison vectors so they are mutually coherent and answer again "
                        "with the same JSON schema only.")
        except ValueError as e:
            feedback = f"Your answer is invalid: {e}. Answer again with the same JSON schema only."
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": feedback}]
    if last is None:
        raise RuntimeError(f"{agent.agent_id}/r{rnd}/{task.task_id}: no valid answer after retries")
    j, res, attempt = last
    return JudgmentRecord(agent.agent_id, agent.group, rnd, task.task_id, j.best, j.worst, j.a_b, j.a_w,
                          res.weights, res.xi, res.consistency_ratio, attempt + 1,
                          res.xi <= cfg.threshold, j.rationale)


def run_panel(client: LLMClient, tasks: dict[str, Task], cfg: RunConfig,
              agents: tuple[AgentProfile, ...] = AGENTS) -> list[JudgmentRecord]:
    jobs = [(a, t, r) for r in range(1, cfg.rounds + 1) for a in agents for t in tasks.values()]
    records, failures = [], 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(run_one, client, a, t, r, cfg): (a.agent_id, t.task_id, r) for a, t, r in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                records.append(f.result())
            except Exception as e:
                failures += 1
                agent_id, task_id, rnd = futs[f]
                print(f"  [WARN] failed {agent_id}/r{rnd}/{task_id}: {e}", flush=True)
            if i % 21 == 0 or i == len(jobs):
                print(
                    f"  {i}/{len(jobs)} tasks completed "
                    f"({len(records)} successful, {failures} failed)",
                    flush=True,
                )
    records.sort(key=lambda r: (r.round, r.agent_id, r.task_id))
    return records


def save_records(records: list[JudgmentRecord], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
