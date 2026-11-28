"""Writes CSV tables, summary.md (paper-style tables) and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import PanelAnalysis
from .hierarchy import HIERARCHY, L1_TASK
from .sensitivity import run_sensitivity

COLORS = {"C1": "#f28e2b", "C2": "#59a14f", "C3": "#b07aa1", "C4": "#c0392b", "C5": "#4e9fa5", "C6": "#8c8c8c"}


def md_table(df: pd.DataFrame, floats: int = 4) -> str:
    fmt = lambda v: f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_report(pa: PanelAnalysis, out: Path, model: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cons = pa.consistency_summary()
    stab = pa.level1_stability()
    spear = pa.group_spearman()
    l1_tab, agg = pa.level1_bwm_table()
    glob = pa.global_ranking()
    W, local = pa.final_weights(L1_TASK), pa.local_weights()
    sens, sens_info = run_sensitivity(W, local)

    # local weights per dimension (appendix tables)
    local_rows = []
    for d in HIERARCHY:
        agg_d = pa.aggregated_bwm(d.code)
        for s in d.subcriteria:
            local_rows.append({"dimension": d.code, "code": s.code, "sub_criterion": s.name,
                               "local_weight": local[d.code][s.code], "xi_aggregated": agg_d["xi"]})
    local_df = pd.DataFrame(local_rows)

    for name, df in [("consistency", cons), ("level1_stability", stab), ("spearman", spear),
                     ("level1_bwm", l1_tab), ("global_ranking", glob), ("sensitivity", sens),
                     ("local_weights", local_df)]:
        df.to_csv(out / f"{name}.csv", index=False)

    _figures(out, stab, glob, sens, cons, pa)

    l1 = cons[cons.task == L1_TASK].iloc[0]
    l2 = cons[cons.task != L1_TASK]
    all_xi = [r.xi for r in pa.records]
    top3 = glob.head(3)
    text = f"""# LLM multi-agent BWM - results

Provider: DeepSeek API | model: `{model}` | records: {len(pa.records)} | rounds: {len(pa.rounds)}

## Headline numbers (compare with the paper's abstract)
- Top dimension: **{l1_tab.iloc[0].dimension}** (w = {l1_tab.iloc[0].final_weight:.3f}); 2nd: {l1_tab.iloc[1].dimension} (w = {l1_tab.iloc[1].final_weight:.3f})
- Top-3 global sub-criteria: {', '.join(f'{r.sub_criterion} (G={r.global_weight:.4f})' for r in top3.itertuples())}
- Aggregated Level-1 xi* = {agg['xi']:.3f}; individual xi*: mean L1 = {l1.mean_xi:.3f}, mean L2 = {l2.mean_xi.mean():.3f}, max = {max(all_xi):.3f}; {100*np.mean([r.accepted for r in pa.records]):.1f}% of judgments <= threshold
- Max inter-round CV = {stab.cv_pct.max():.2f}% ; min Spearman rho between groups = {spear.rho.min():.3f}
- Sensitivity: top-5 rank reversals under +-10% = {sens_info['top5_reversals_pm10']}, under +-20% = {sens_info['top5_reversals_pm20']}

## Table 3 - inter-round stability (Level 1)
{md_table(stab, 3)}

## Table 4 - Spearman between expert groups
{md_table(spear, 3)}

## Table 5 - aggregated Level 1 BWM (best = {agg['best']} by {agg['best_share']:.0%}, worst = {agg['worst']} by {agg['worst_share']:.0%}, xi* = {agg['xi']:.3f})
{md_table(l1_tab, 3)}

## Consistency by comparison task (Figure 5)
{md_table(cons, 3)}

## Table 7 - global ranking of the 30 sub-criteria
{md_table(glob, 4)}

## Table 8 - sensitivity (top-10)
{md_table(sens.drop(columns=['G_min', 'G_max']), 4)}
"""
    (out / "summary.md").write_text(text, encoding="utf-8")
    return {"agg": agg, "stab": stab, "spear": spear, "glob": glob, "sens_info": sens_info}


def _figures(out: Path, stab, glob, sens, cons, pa: PanelAnalysis) -> None:
    # Fig 6 - dimension weights
    s = stab.sort_values("final_weight")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(s.dimension, s.final_weight, color=[COLORS[c] for c in s.code])
    for y, v in enumerate(s.final_weight):
        ax.text(v + 0.003, y, f"{v:.3f}", va="center")
    for t in (0.13, 0.20):
        ax.axvline(t, ls="--", c="k", lw=0.8)
    ax.set_xlabel("Final weight"); ax.set_title("Level 1 dimension weights (tier boundaries 0.13 / 0.20)")
    fig.tight_layout(); fig.savefig(out / "fig_dimension_weights.png", dpi=200); plt.close(fig)

    # Fig 7 - top 15 global
    t = glob.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    dim_of = {s.code: d.code for d in HIERARCHY for s in d.subcriteria}
    ax.barh([f"{c} {n}" for c, n in zip(t.code, t.sub_criterion)], t.global_weight,
            color=[COLORS[dim_of[c]] for c in t.code])
    ax.set_xlabel("Global weight"); ax.set_title("Top 15 sub-criteria")
    fig.tight_layout(); fig.savefig(out / "fig_global_top15.png", dpi=200); plt.close(fig)

    # Fig 5 - xi* boxplots
    ids = list(pa.tasks)
    data = [[r.xi for r in pa._sel(t)] for t in ids]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot(data); ax.set_xticks(range(1, len(ids) + 1), ids); ax.axhline(0.10, c="r", ls="--", label="threshold 0.10")
    ax.set_ylabel("xi*"); ax.set_title("Individual agent consistency per task"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_xi_boxplots.png", dpi=200); plt.close(fig)

    # Fig 8 - tornado
    s = sens.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(s.code, s.G_max - s.G_min, left=s.G_min, color="#c0392b", alpha=0.6)
    ax.scatter(s.baseline_G, s.code, c="k", zorder=3, s=15)
    ax.set_xlabel("Global weight range under +-10% / +-20% perturbations"); ax.set_title("Sensitivity (top 10)")
    fig.tight_layout(); fig.savefig(out / "fig_sensitivity_tornado.png", dpi=200); plt.close(fig)
