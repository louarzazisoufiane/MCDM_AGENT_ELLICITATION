"""Phase III of the paper: geometric-mean aggregation (Eq. 5-6), consistency, CV (Eq. 8),
Spearman convergence (Eq. 9) and global weights (Eq. 7)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .bwm import solve_bwm
from .hierarchy import HIERARCHY, L1_TASK, Task
from .judgments import JudgmentRecord

EPS = 1e-12
DIM_TIERS = [(0.20, "Tier 1"), (0.13, "Tier 2"), (0.0, "Tier 3")]
GLOBAL_TIERS = [(0.055, "I"), (0.035, "II"), (0.025, "III"), (0.0, "IV")]


def gmean_norm(matrix) -> np.ndarray:
    """Geometric mean over rows (observations), re-normalised to sum to 1."""
    m = np.clip(np.asarray(matrix, float), EPS, None)
    g = np.exp(np.log(m).mean(axis=0))
    return g / g.sum()


def _tier(value: float, table) -> str:
    return next(label for thr, label in table if value >= thr)


class PanelAnalysis:
    def __init__(self, records: list[JudgmentRecord], tasks: dict[str, Task]):
        self.records, self.tasks = records, tasks
        self.rounds = sorted({r.round for r in records})
        self.groups = sorted({r.group for r in records})

    # -- helpers ------------------------------------------------------------------------------
    def _sel(self, task_id, rnd=None, group=None):
        return [r for r in self.records if r.task_id == task_id
                and (rnd is None or r.round == rnd) and (group is None or r.group == group)]

    def _stack(self, recs, codes):
        return np.array([[r.weights[c] for c in codes] for r in recs])

    # -- Eq. (5) and (6) ---------------------------------------------------------------------
    def round_weights(self, task_id) -> np.ndarray:
        codes = self.tasks[task_id].codes
        return np.array([gmean_norm(self._stack(self._sel(task_id, rnd=r), codes)) for r in self.rounds])

    def final_weights(self, task_id) -> dict[str, float]:
        w = gmean_norm(self.round_weights(task_id))
        return dict(zip(self.tasks[task_id].codes, w))

    # -- consistency -------------------------------------------------------------------------
    def consistency_summary(self) -> pd.DataFrame:
        rows = []
        for tid in self.tasks:
            xi = np.array([r.xi for r in self._sel(tid)])
            rows.append({"task": tid, "n": len(xi), "mean_xi": xi.mean(), "sd_xi": xi.std(ddof=1),
                         "max_xi": xi.max(), "pct_below_threshold": 100 * np.mean([r.accepted for r in self._sel(tid)])})
        return pd.DataFrame(rows)

    def aggregated_bwm(self, task_id) -> dict:
        """Consensus comparison vectors (majority best/worst, geometric mean of vectors) + xi*."""
        recs, codes = self._sel(task_id), self.tasks[task_id].codes
        best = Counter(r.best for r in recs).most_common(1)[0][0]
        worst = Counter(r.worst for r in recs).most_common(1)[0][0]
        agree = [r for r in recs if r.best == best and r.worst == worst] or recs
        def gm(attr, c):
            return int(np.clip(round(float(np.exp(np.mean([np.log(getattr(r, attr)[c]) for r in agree])))), 1, 9))
        a_b = {c: gm("a_b", c) for c in codes}; a_w = {c: gm("a_w", c) for c in codes}
        a_b[best] = 1; a_w[worst] = 1; a_b[worst] = a_w[best] = max(a_b[worst], a_w[best])
        res = solve_bwm(codes, best, worst, a_b, a_w)
        return {"best": best, "worst": worst, "best_share": sum(r.best == best for r in recs) / len(recs),
                "worst_share": sum(r.worst == worst for r in recs) / len(recs),
                "a_b": a_b, "a_w": a_w, "weights": res.weights, "xi": res.xi}

    # -- Table 3 : inter-round stability -------------------------------------------------------
    def level1_stability(self) -> pd.DataFrame:
        codes = self.tasks[L1_TASK].codes
        rw = self.round_weights(L1_TASK)
        final = self.final_weights(L1_TASK)
        names = {d.code: d.name for d in HIERARCHY}
        rows = []
        for j, c in enumerate(codes):
            mean, sd = rw[:, j].mean(), rw[:, j].std(ddof=1)
            cv = 100 * sd / mean
            row = {"code": c, "dimension": names[c]}
            row.update({f"round_{r}": rw[i, j] for i, r in enumerate(self.rounds)})
            row.update({"mean": mean, "sd": sd, "cv_pct": cv, "final_weight": final[c],
                        "stability": "High" if cv < 10 else "Moderate" if cv < 20 else "Sensitive",
                        "tier": _tier(final[c], DIM_TIERS)})
            rows.append(row)
        return pd.DataFrame(rows)

    # -- Table 4 : Spearman between expert groups -----------------------------------------------
    def group_spearman(self) -> pd.DataFrame:
        codes = self.tasks[L1_TASK].codes
        gw = {g: gmean_norm(self._stack(self._sel(L1_TASK, group=g), codes)) for g in self.groups}
        rows, n = [], len(codes)
        for i, g1 in enumerate(self.groups):
            for g2 in self.groups[i + 1:]:
                rho = float(spearmanr(gw[g1], gw[g2]).statistic)
                z = np.arctanh(min(abs(rho), 0.9999)) * np.sign(rho)
                se = 1 / np.sqrt(n - 3)
                lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
                rows.append({"groups": f"{g1} vs {g2}", "rho": rho, "ci95_low": lo, "ci95_high": hi,
                             "strong_consensus": rho > 0.90})
        return pd.DataFrame(rows)

    # -- Table 5 : aggregated Level 1 BWM ---------------------------------------------------------
    def level1_bwm_table(self) -> tuple[pd.DataFrame, dict]:
        agg = self.aggregated_bwm(L1_TASK)
        final = self.final_weights(L1_TASK)
        order = sorted(final, key=final.get, reverse=True)
        names = {d.code: d.name for d in HIERARCHY}
        rows = [{"code": c, "dimension": names[c], "best_to_others": agg["a_b"][c],
                 "others_to_worst": agg["a_w"][c], "final_weight": final[c],
                 "rank": order.index(c) + 1, "tier": _tier(final[c], DIM_TIERS)} for c in final]
        return pd.DataFrame(rows).sort_values("rank"), agg

    # -- Table 7 : global ranking (Eq. 7) ---------------------------------------------------------
    def local_weights(self) -> dict[str, dict[str, float]]:
        return {d.code: self.final_weights(d.code) for d in HIERARCHY}

    def global_ranking(self) -> pd.DataFrame:
        W, local = self.final_weights(L1_TASK), self.local_weights()
        rows = []
        for d in HIERARCHY:
            for s in d.subcriteria:
                rows.append({"code": s.code, "sub_criterion": s.name, "dimension": d.name,
                             "local_weight": local[d.code][s.code], "dim_weight": W[d.code],
                             "global_weight": W[d.code] * local[d.code][s.code]})
        df = pd.DataFrame(rows).sort_values("global_weight", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", df.index + 1)
        df["cumulative_pct"] = 100 * df["global_weight"].cumsum()
        df["tier"] = df["global_weight"].map(lambda v: _tier(v, GLOBAL_TIERS))
        return df
