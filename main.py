"""CLI entry point.

  python main.py --model deepseek-v4-pro   # DeepSeek-V4-Pro-0813
"""
import argparse
from pathlib import Path

from bwm_llm.analysis import PanelAnalysis
from bwm_llm.hierarchy import build_tasks
from bwm_llm.llm_client import CachedClient, DeepSeekClient
from bwm_llm.report import build_report
from bwm_llm.simulation import RunConfig, run_panel, save_records


def main():
    p = argparse.ArgumentParser(description="LLM multi-agent Best-Worst Method (paper reproduction)")
    p.add_argument("--model", default="deepseek-v4-pro", help="DeepSeek model ID (V4-Pro-0813)")
    p.add_argument("--temperature", type=float, default=0.7, help="negative value = do not send the parameter")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--workers", type=int, default=2, help="concurrent DeepSeek requests")
    p.add_argument("--request-timeout-ms", type=int, default=120_000,
                   help="timeout per DeepSeek API request in milliseconds")
    p.add_argument("--threshold", type=float, default=0.10)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--out", default="results")
    p.add_argument("--cache-dir", default=".llm_cache")
    a = p.parse_args()

    tasks = build_tasks()
    inner = DeepSeekClient(
        a.model,
        None if a.temperature < 0 else a.temperature,
        request_timeout_ms=a.request_timeout_ms,
    )
    ns = f"deepseek_{a.model}_t{a.temperature}"
    client = CachedClient(inner, a.cache_dir, ns)

    cfg = RunConfig(a.rounds, a.threshold, a.max_retries, a.workers)
    print(f"Running panel: 12 agents x {cfg.rounds} rounds x {len(tasks)} tasks (DeepSeek model={a.model})")
    records = run_panel(client, tasks, cfg)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_records(records, out / "raw_judgments.jsonl")
    res = build_report(PanelAnalysis(records, tasks), out, a.model)

    print(f"\nDone. Results in '{out}/' (see summary.md).")
    print(res["stab"][["code", "dimension", "final_weight", "cv_pct"]].sort_values("final_weight", ascending=False).to_string(index=False))
    print(res["glob"].head(5)[["rank", "code", "sub_criterion", "global_weight"]].to_string(index=False))
    print(f"Aggregated L1 xi* = {res['agg']['xi']:.3f}")


if __name__ == "__main__":
    main()
