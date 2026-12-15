#!/usr/bin/env python3
"""Recompute P5 — the tier-gradient of strategy value (Appendix B).

P5 predicts that a given escape strategy's survival value rises with AI tier
(strategy and capability are complements). We test it on the all-tiers strategy
conditions (`ALL_STRATEGY_*`), where the strategy is applied at every tier so a
per-tier value exists.

Method (seed-respecting ordered-trend):
  strategy value(tier, seed) = 100 * (survival(tier | ALL_STRATEGY_X, seed)
                                      - survival(tier | BASELINE, seed))   [pp]
  paired within run_idx. For each seed, OLS-fit those three values on tier rank
  {basic=1, advanced=2, frontier=3}; the per-seed slope is pp per tier rank. The
  reported slope is the mean over seeds; the p-value is a two-sided one-sample
  t-test of the per-seed slopes against zero (df = n_seeds - 1).

Token-core result (job 5646318): no strategy's value rises significantly with
tier; complement-seeking, the only route significant under subscription pricing
(+1.0 pp/rank, p=.019), is now directional only (+0.2 pp/rank, p=.56).

Usage:  python3 glimpse_abm/julia/scripts/compute_p5_tier_gradient.py [RESULT_DIR]
"""
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats as sps

REPO = Path(__file__).resolve().parents[2]
DEFAULT = (REPO / "julia" / "results" / "expanded56_tokencore_5646318")
RESULT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT

STRATEGIES = {
    "consensus": "ALL_STRATEGY_CONSENSUS",
    "comparative": "ALL_STRATEGY_COMPARATIVE",
    "complement": "ALL_STRATEGY_COMPLEMENT",
    "composite": "ALL_STRATEGY_COMPOSITE",
}
AI_TIERS = [("basic", 1), ("advanced", 2), ("premium", 3)]  # frontier == premium (internal key)


def ols_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def main():
    per_run = RESULT_DIR / "reviewer_suite_per_run.csv"
    surv = defaultdict(dict)  # surv[(cond, seed)][tier] = survival_rate
    with open(per_run) as f:
        for r in csv.DictReader(f):
            surv[(r["condition"], r["run_idx"])][r["tier"]] = float(r["survival_rate"])

    seeds = sorted({s for (c, s) in surv if c == "BASELINE"})
    print(f"Result dir : {RESULT_DIR.name}")
    print(f"Seeds paired: {len(seeds)}\n")
    print(f"{'strategy':12s} {'slope pp/rank':>13s} {'p':>7s} {'%seeds>0':>9s}   "
          f"per-tier value pp (basic/adv/frontier)")
    print("-" * 92)
    for name, cond in STRATEGIES.items():
        slopes, tv = [], {1: [], 2: [], 3: []}
        for s in seeds:
            if (cond, s) not in surv or ("BASELINE", s) not in surv:
                continue
            base, tr = surv[("BASELINE", s)], surv[(cond, s)]
            xs, ys = [], []
            for tier, rank in AI_TIERS:
                if tier in tr and tier in base:
                    v = 100 * (tr[tier] - base[tier])
                    xs.append(rank); ys.append(v); tv[rank].append(v)
            if len(xs) == 3:
                slopes.append(ols_slope(xs, ys))
        m = st.mean(slopes)
        t = m / (st.stdev(slopes) / math.sqrt(len(slopes)))
        p = float(2 * sps.t.sf(abs(t), df=len(slopes) - 1))
        frac = 100 * sum(1 for z in slopes if z > 0) / len(slopes)
        means = {r: st.mean(tv[r]) for r in (1, 2, 3)}
        print(f"{name:12s} {m:13.3f} {p:7.4f} {frac:8.0f}%   "
              f"{means[1]:+5.2f} / {means[2]:+5.2f} / {means[3]:+5.2f}")
    print("\nVerdict: P5 NOT supported under token-core — no strategy's value rises "
          "significantly with tier rank.")


if __name__ == "__main__":
    main()
