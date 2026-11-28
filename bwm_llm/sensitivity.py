"""One-at-a-time (OAT) sensitivity analysis on Level 1 weights (paper section 3.6 / Table 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

DELTAS = (-0.20, -0.10, 0.10, 0.20)


def _global(W: dict[str, float], local: dict[str, dict[str, float]]) -> dict[str, float]:
    return {s: W[d] * w for d, sub in local.items() for s, w in sub.items()}


def _ranks(g: dict[str, float]) -> dict[str, int]:
    order = sorted(g, key=g.get, reverse=True)
    return {c: i + 1 for i, c in enumerate(order)}


def _stability(shift: int) -> str:
    return "Very High" if shift <= 1 else "High" if shift <= 2 else "Moderate" if shift <= 6 else "Low"


def run_sensitivity(W: dict[str, float], local: dict[str, dict[str, float]], top_k: int = 10):
    base_g = _global(W, local)
    base_r = _ranks(base_g)
    top = sorted(base_g, key=base_g.get, reverse=True)[:top_k]

    scen = []   # (dim, delta, ranks, global)
    for d in W:
        for delta in DELTAS:
            Wp = dict(W)
            Wp[d] = W[d] * (1 + delta)
            scale = (1 - Wp[d]) / sum(v for k, v in W.items() if k != d)
            for k in W:
                if k != d:
                    Wp[k] = W[k] * scale          # proportional rescaling keeps sum = 1
            g = _global(Wp, local)
            scen.append((d, delta, _ranks(g), g))

    rows = []
    for c in top:
        ranks = [(s[2][c], s) for s in scen]
        rmin, rmax = min(r for r, _ in ranks), max(r for r, _ in ranks)
        worst_r, worst_s = max(ranks, key=lambda t: abs(t[0] - base_r[c]))
        shift = max(abs(r - base_r[c]) for r, _ in ranks)
        gvals = [s[3][c] for _, s in ranks]
        rows.append({"base_rank": base_r[c], "code": c, "baseline_G": base_g[c],
                     "min_rank": rmin, "max_rank": rmax, "max_shift": shift,
                     "stability": _stability(shift),
                     "critical_perturbation": f"{worst_s[0]} weight {worst_s[1]:+.0%}",
                     "G_min": min(gvals), "G_max": max(gvals)})
    df = pd.DataFrame(rows)

    def reversals(rank_cut, mag):
        return sum(abs(s[2][c] - base_r[c]) >= 2 for c in top if base_r[c] <= rank_cut
                   for s in scen if abs(s[1]) == mag)

    info = {"top5_reversals_pm10": reversals(5, 0.10), "top5_reversals_pm20": reversals(5, 0.20),
            "n_scenarios": len(scen)}
    return df, info
