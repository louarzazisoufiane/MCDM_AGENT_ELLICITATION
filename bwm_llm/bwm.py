"""Best-Worst Method, linear model (Rezaei 2016), solved with scipy.optimize.linprog.

    min  xi
    s.t. |w_B - a_Bj * w_j| <= xi     for all j
         |w_j - a_jW * w_W| <= xi     for all j
         sum(w) = 1,  w >= 0
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

# Consistency Index table for a_BW = 1..9 (Rezaei 2016), used for the consistency ratio.
CONSISTENCY_INDEX = {1: 0.0, 2: 0.44, 3: 1.00, 4: 1.63, 5: 2.30, 6: 3.00, 7: 3.73, 8: 4.47, 9: 5.23}


@dataclass(frozen=True)
class BWMResult:
    codes: list[str]
    weights: dict[str, float]
    xi: float                 # optimal xi* (the paper's consistency indicator)
    consistency_ratio: float  # xi* / CI(a_BW), a normalised alternative


def solve_bwm(codes: list[str], best: str, worst: str,
              a_b: dict[str, float], a_w: dict[str, float]) -> BWMResult:
    n = len(codes)
    ib, iw = codes.index(best), codes.index(worst)
    ab = np.array([a_b[c] for c in codes], float)
    aw = np.array([a_w[c] for c in codes], float)

    # variables: x = [w_1..w_n, xi]
    A, rhs = [], []
    for j in range(n):
        row = np.zeros(n + 1)
        row[ib] += 1.0
        row[j] -= ab[j]
        for sign in (1.0, -1.0):          # |.| <= xi  ->  +(.) - xi <= 0  and  -(.) - xi <= 0
            r = sign * row
            r[-1] = -1.0
            A.append(r); rhs.append(0.0)
        row = np.zeros(n + 1)
        row[j] += 1.0
        row[iw] -= aw[j]
        for sign in (1.0, -1.0):
            r = sign * row
            r[-1] = -1.0
            A.append(r); rhs.append(0.0)

    c = np.zeros(n + 1); c[-1] = 1.0
    A_eq = np.zeros((1, n + 1)); A_eq[0, :n] = 1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(rhs), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (n + 1), method="highs")
    if not res.success:
        raise RuntimeError(f"BWM LP failed: {res.message}")

    w = res.x[:n]
    xi = float(res.x[-1])
    a_bw = int(round(ab[iw]))
    ci = CONSISTENCY_INDEX.get(a_bw, 5.23)
    cr = xi / ci if ci > 0 else 0.0
    return BWMResult(list(codes), {k: float(v) for k, v in zip(codes, w)}, xi, cr)
