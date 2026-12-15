#!/usr/bin/env python3
"""Tier-vs-none ATE estimation for the Tier A outcome families (2026-07-07).

Reads the per-founder venture panel (+ optional per-innovation panel) written
by run_reviewer_robustness_suite.jl with VENTURE_PANEL=1 and estimates average
treatment effects of AI-tier assignment on survival, financial-performance,
and innovation-success outcomes.

Identification and estimand
---------------------------
In fixed_mixed conditions tiers are RANDOMLY ASSIGNED at initialization
(balanced, e.g. 250 per tier at N=1000) and locked for the run, so tier is
exogenous by construction and tier-vs-none mean differences identify a causal
effect of an individual founder's tier assignment.

SUTVA is violated BY DESIGN: founders interact through niche crowding,
competition, and the shared knowledge base. The estimand here is therefore the
INDIVIDUAL-ASSIGNMENT effect within the realized mixed-tier equilibrium —
"what changes for a founder holding tier t rather than none, given the ambient
tier mix" — NOT the general-equilibrium effect of moving the whole population
to tier t. Population-level counterfactuals are cross-CONDITION contrasts
(e.g. BASELINE vs the FREE/SHAM cells) and should be estimated at the run
level, not from within-run tier contrasts.

Estimators
----------
1. Run-paired difference in means (PRIMARY): for each run r and tier t,
   delta_{r,t} = mean_t(Y_r) - mean_none(Y_r); ATE_t = mean_r(delta);
   SE over runs (runs = seeds are the independent replicates). t-interval,
   df = R-1.
2. Agent-level OLS with run fixed effects and CR1 cluster-robust SEs
   (cluster = run). Same estimand; more efficient under balance.
3. Within-run label permutation (randomization inference): permutes tier
   labels among agents within each run, matching the actual assignment
   mechanism; two-sided p for the sharp null of no effect for any unit.

Outcomes marked "conditional" condition on a post-treatment quantity (e.g.
innovation_hit_rate conditions on attempting at least once; innovate_roic on
deploying R&D). Those contrasts are descriptive, not clean ATEs — the
unconditional count/level outcomes are the causal quantities.

Usage (from glimpse_abm/julia):
  python3 scripts/estimate_outcome_ates.py RUN_DIR [--condition BASELINE]
      [--n-perm 2000] [--outcomes a,b,c]
Writes RUN_DIR/ates_<condition>.csv and prints a summary table.
Requires fixed_mixed design metadata, either in the panel or in the run's
*_suite_effective_config.csv. Emergent adoption does not identify randomized
tier-assignment effects. Historical panels retain their original book-value
convention; the reader never retroactively changes their wealth outcomes.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as _st

    def _t_sf(x, df):
        return float(_st.t.sf(x, df))
except Exception:  # scipy optional: exact pure-Python regularized incomplete beta Student-t
    import math as _math

    def _betacf(a: float, b: float, x: float) -> float:
        max_iter = 200
        eps = 3.0e-12
        fpmin = 1.0e-30
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h = d
        for m in range(1, max_iter + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < eps:
                break
        return h

    def _betainc(a: float, b: float, x: float) -> float:
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        bt = _math.exp(
            _math.lgamma(a + b) - _math.lgamma(a) - _math.lgamma(b)
            + a * _math.log(x) + b * _math.log(1.0 - x)
        )
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * _betacf(a, b, x) / a
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

    def _t_sf(x, df):
        x = float(x)
        df = float(df)
        if not _math.isfinite(x):
            return 0.0 if x > 0 else 1.0
        if x < 0.0:
            return 1.0 - _t_sf(-x, df)
        if x == 0.0:
            return 0.5
        ib = _betainc(0.5 * df, 0.5, df / (df + x * x))
        return 0.5 * ib

TIERS = ["none", "basic", "advanced", "premium"]
TREATED = ["basic", "advanced", "premium"]
TLAB = {"none": "No AI", "basic": "Basic", "advanced": "Advanced", "premium": "Frontier"}

# outcome -> (source, conditional_flag, description)
OUTCOMES = {
    # survival family
    "survived": ("venture", False, "P(survive to end of run)"),
    "survival_rounds": ("venture", False, "rounds survived"),
    # financial-performance family
    "wealth_multiple": ("venture", False, "final cash / initial equity"),
    "net_worth_multiple": ("venture", False, "(cash + in-flight) / initial equity"),
    "net_worth": ("venture", False, "terminal cash + in-flight capital"),
    "value_capture_mean": ("venture", True, "mean realized/latent (needs >=1 matured bet)"),
    "mean_realized_multiple": ("venture", True, "mean realized multiple (needs >=1 matured bet)"),
    "max_realized_multiple": ("venture", False, "best realized multiple (0 if no bets)"),
    "any_hit_10x": ("venture", False, "P(at least one >=10x realization)"),
    "overall_roic": ("venture", True, "cumulative (returned-deployed)/deployed, all channels"),
    "invest_roic": ("venture", True, "cumulative invest-channel ROIC"),
    "n_investments": ("venture", False, "matured investment count"),
    # innovation-success family
    "innovation_count": ("venture", False, "innovation attempts"),
    "innovation_success_count": ("venture", False, "successful innovations"),
    "innovation_hit_rate": ("venture", True, "success share of attempts (needs >=1 attempt)"),
    "innovate_roic": ("venture", True, "cumulative R&D-channel ROIC (needs >=1 deploy)"),
    "mean_innovation_quality": ("venture", True, "mean quality of created innovations"),
    "mean_innovation_novelty": ("venture", True, "mean novelty of created innovations"),
    "new_combinations_created": ("venture", False, "new knowledge combinations"),
    "niches_discovered": ("venture", False, "niches discovered"),
}


def load_panel(run_dir: Path, condition: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(run_dir / "venture_panel" / f"{condition}_run*_venture.csv")))
    if not files:
        sys.exit(f"No venture panel files for condition={condition} under {run_dir}/venture_panel/")
    panels = []
    for file in files:
        panel = pd.read_csv(file)
        if "wealth_valuation" not in panel:
            panel["wealth_valuation"] = "historical_book_value"
        panels.append(panel)
    df = pd.concat(panels, ignore_index=True)
    designs = set()
    if "design" in df:
        if df.design.isna().any():
            raise ValueError("Missing design metadata in founder panel")
        designs.update(df.design.unique())
    for config_path in sorted(run_dir.glob("*_suite_effective_config.csv")):
        config = pd.read_csv(config_path)
        if not {"condition", "design"}.issubset(config):
            raise ValueError(f"Missing design metadata in {config_path}")
        selected = config.loc[config.condition == condition, "design"]
        if selected.isna().any():
            raise ValueError(f"Missing design metadata for {condition} in {config_path}")
        designs.update(selected.unique())
    if designs != {"fixed_mixed"}:
        raise ValueError(f"ATE estimation requires consistent fixed_mixed design metadata; got {designs}")
    valuations = set(df.wealth_valuation.dropna().unique())
    if df.wealth_valuation.isna().any() or len(valuations) != 1 or not valuations.issubset(
        {"historical_book_value", "zero_recovery_at_exit"}
    ):
        raise ValueError(f"Missing, mixed or unknown wealth valuation: {valuations}")
    df["survived"] = df["survived"].astype(float)
    df["any_hit_10x"] = (df["n_hit_10x"] > 0).astype(float)
    # Conditional outcome: mean_realized_multiple requires >= 1 matured investment.
    # Mask non-investors to NaN so descriptive conditional summaries never mix
    # zero-investment placeholders with realized multiples.
    if {"mean_realized_multiple", "n_investments"}.issubset(df.columns):
        df.loc[df["n_investments"].fillna(0) <= 0, "mean_realized_multiple"] = np.nan
    df = df[df.tier.isin(TIERS)].copy()
    df.attrs["design"] = "fixed_mixed"
    df.attrs["wealth_valuation"] = next(iter(valuations))
    return df


def paired_ate(df: pd.DataFrame, outcome: str):
    """Run-paired tier-minus-none differences; returns dict per treated tier."""
    cell = (
        df.groupby(["run_idx", "tier"], observed=True)[outcome]
        .apply(lambda s: s[np.isfinite(s)].mean())
        .unstack("tier")
    )
    out = {}
    for t in TREATED:
        if t not in cell.columns or "none" not in cell.columns:
            continue
        paired_runs = cell[[t, "none"]].dropna()
        r = len(paired_runs)
        if r == 0:
            continue
        delta = paired_runs[t] - paired_runs["none"]
        ate = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(r)) if r > 1 else np.nan
        if se == 0.0:
            tstat = 0.0 if ate == 0.0 else np.sign(ate) * np.inf
            p = 1.0 if ate == 0.0 else 0.0
        elif se and np.isfinite(se) and se > 0:
            tstat = ate / se
            p = 2 * _t_sf(abs(tstat), r - 1)
        else:
            tstat = np.nan
            p = np.nan
        out[t] = dict(ate=ate, se=se, t=tstat, p=p, n_runs=r,
                      mean_none=float(paired_runs["none"].mean()),
                      mean_treated=float(paired_runs[t].mean()))
    return out


def ols_fe_cluster(df: pd.DataFrame, outcome: str):
    """Agent-level OLS: y ~ tier dummies + run FE, CR1 SEs clustered by run."""
    d = df[np.isfinite(df[outcome])][["run_idx", "tier", outcome]].copy()
    if d.empty or d.tier.nunique() < 2:
        return {}
    runs = sorted(d.run_idx.unique())
    n = len(d)
    tier_dummies = np.column_stack([(d.tier == t).to_numpy(float) for t in TREATED])
    run_dummies = np.column_stack([(d.run_idx == r).to_numpy(float) for r in runs[1:]]) \
        if len(runs) > 1 else np.empty((n, 0))
    X = np.column_stack([np.ones(n), tier_dummies, run_dummies])
    y = d[outcome].to_numpy(float)
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.pinv(XtX)
    except np.linalg.LinAlgError:
        return {}
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # CR1 cluster-robust sandwich, cluster = run
    G, k = len(runs), X.shape[1]
    meat = np.zeros((k, k))
    gid = d.run_idx.to_numpy()
    for r in runs:
        m = gid == r
        Xg, eg = X[m], resid[m]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    if G > 1 and n > k:
        c = (G / (G - 1)) * ((n - 1) / (n - k))
    else:
        c = 1.0
    V = c * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    out = {}
    for i, t in enumerate(TREATED, start=1):
        b, s_ = float(beta[i]), float(se[i])
        if s_ == 0.0:
            tstat = 0.0 if b == 0.0 else float(np.sign(b) * np.inf)
            p = 1.0 if b == 0.0 else 0.0
        elif np.isfinite(s_) and s_ > 0.0:
            tstat = b / s_
            p = 2 * _t_sf(abs(tstat), max(G - 1, 1)) if np.isfinite(tstat) else np.nan
        else:
            tstat = np.nan
            p = np.nan
        out[t] = dict(ate=b, se=s_, t=tstat, p=p)
    return out


def permutation_pvals(df: pd.DataFrame, outcome: str, observed: dict,
                      n_perm: int, rng: np.random.Generator):
    """Within-run label permutation for the run-paired estimator."""
    d = df[["run_idx", "tier", outcome]].copy()
    d = d[np.isfinite(d[outcome])]
    if d.empty:
        return {}
    groups = {r: g for r, g in d.groupby("run_idx")}
    exceed = {t: 0 for t in observed}
    valid = 0
    for _ in range(n_perm):
        deltas = {t: [] for t in observed}
        ok = True
        for r, g in groups.items():
            labels = rng.permutation(g.tier.to_numpy())
            y = g[outcome].to_numpy(float)
            m_none = y[labels == "none"]
            if len(m_none) == 0:
                ok = False
                break
            base = m_none.mean()
            for t in observed:
                yt = y[labels == t]
                if len(yt):
                    deltas[t].append(yt.mean() - base)
        if not ok:
            continue
        valid += 1
        for t in observed:
            if deltas[t] and abs(np.mean(deltas[t])) >= abs(observed[t]["ate"]) - 1e-15:
                exceed[t] += 1
    return {t: (exceed[t] + 1) / (valid + 1) for t in observed} if valid else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--condition", default="BASELINE")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--outcomes", default=None,
                    help="comma-separated subset of outcomes (default: all)")
    ap.add_argument("--seed", type=int, default=20260707)
    args = ap.parse_args()

    df = load_panel(args.run_dir, args.condition)
    runs = sorted(df.run_idx.unique())
    print(f"condition={args.condition}  runs={len(runs)}  founders={len(df)}  "
          f"tiers={dict(df.tier.value_counts())}")
    print("Estimand: individual tier-assignment effect within the realized "
          "mixed-tier equilibrium (SUTVA violated by design; see docstring).\n")

    names = list(OUTCOMES) if args.outcomes is None else [s.strip() for s in args.outcomes.split(",")]
    rng = np.random.default_rng(args.seed)
    rows = []
    for oc in names:
        if oc not in df.columns:
            print(f"[skip] {oc}: column not in panel")
            continue
        src, conditional, desc = OUTCOMES.get(oc, ("venture", False, ""))
        paired = paired_ate(df, oc)
        if not paired:
            print(f"[skip] {oc}: no estimable tier cells")
            continue
        ols = ols_fe_cluster(df, oc)
        perm = permutation_pvals(df, oc, paired, args.n_perm, rng)
        for t in TREATED:
            if t not in paired:
                continue
            pr = paired[t]
            ols_t = ols.get(t, {})
            rows.append(dict(
                condition=args.condition, design=df.attrs["design"],
                wealth_valuation=("historical_book_value" if oc.startswith("historical_book_")
                                  else df.attrs["wealth_valuation"]),
                outcome=oc, conditional=conditional,
                tier=t, tier_label=TLAB[t],
                mean_none=pr["mean_none"], mean_treated=pr["mean_treated"],
                ate_paired=pr["ate"], se_paired=pr["se"],
                p_paired=pr["p"], ate_ols_fe=ols_t.get("ate", np.nan),
                se_ols_cr1=ols_t.get("se", np.nan), p_ols=ols_t.get("p", np.nan),
                p_perm=perm.get(t, np.nan), n_runs=pr["n_runs"],
                n_agents=int(np.isfinite(df[oc]).sum()), description=desc,
            ))

    res = pd.DataFrame(rows)
    out_path = args.run_dir / f"ates_{args.condition}.csv"
    res.to_csv(out_path, index=False)

    pd.set_option("display.width", 200)
    for oc in res.outcome.unique():
        sub = res[res.outcome == oc]
        tag = " [conditional — descriptive, not a clean ATE]" if sub.conditional.iloc[0] else ""
        print(f"--- {oc}{tag}  ({sub.description.iloc[0]}; none-mean={sub.mean_none.iloc[0]:.4g})")
        for _, r in sub.iterrows():
            print(f"    {r.tier_label:<9} ATE={r.ate_paired:>+10.4g}  se={r.se_paired:>8.3g}  "
                  f"p_paired={r.p_paired:>7.4f}  p_perm={r.p_perm:>7.4f}  "
                  f"ols={r.ate_ols_fe:>+10.4g} (se {r.se_ols_cr1:.3g})")
    print(f"\nWrote {out_path}")
    print("NOTE: p-values are per-contrast; family-wise adjustment (e.g. Holm "
          "within an outcome family) is an analysis-stage decision.")


if __name__ == "__main__":
    main()
