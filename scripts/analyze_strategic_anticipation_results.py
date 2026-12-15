#!/usr/bin/env python3
"""Fail-closed post-run validator and paired Student-t analyzer for the Round 3
Strategic-Anticipation production suite.

Depends only on Python stdlib + numpy + pandas (uses scipy.stats when available,
with an exact pure-Python regularized incomplete beta Student-t fallback so it
runs cleanly on minimal HPC Python installations).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as _scipy_stats
except Exception:
    _scipy_stats = None

TIERS = ["none", "basic", "advanced", "premium"]
REQUIRED_FILES = [
    "run_provenance.csv",
    "strategic_anticipation_manifest.csv",
    "strategic_anticipation_per_run.csv",
]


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
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_two_sided_p(t_abs: float, df: int) -> float:
    if _scipy_stats is not None:
        return float(2.0 * _scipy_stats.t.sf(t_abs, df=df))
    x = df / (df + t_abs * t_abs)
    return float(_betainc(0.5 * df, 0.5, x))


def _t_crit_975(df: int) -> float:
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(0.975, df=df))
    lo, hi = 1.5, 15.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_t(diff):
    arr = np.asarray(diff, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan, n
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    if se == 0.0:
        return m, m, m, (0.0 if m != 0.0 else 1.0), n
    tc = _t_crit_975(n - 1)
    p = _t_two_sided_p(abs(m / se), n - 1)
    return m, m - tc * se, m + tc * se, p, n


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and analyze Round 3 Strategic-Anticipation ARC results.")
    parser.add_argument("--run", required=True, help="Directory containing strategic_anticipation_per_run.csv")
    parser.add_argument("--out", required=True, help="Output directory for validation and summary tables")
    parser.add_argument("--expected-runs", type=int, default=50)
    parser.add_argument("--expected-conditions", type=int, default=33)
    parser.add_argument("--base-seed", type=int, default=20260425)
    args = parser.parse_args()

    run_dir = Path(args.run)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    checks = []
    def record(name: str, passed: bool, detail: str = ""):
        checks.append({"check": name, "status": "pass" if passed else "fail", "detail": detail})

    for fname in REQUIRED_FILES:
        record(f"file_{fname}", (run_dir / fname).exists(), str(run_dir / fname))

    if any(c["status"] == "fail" for c in checks):
        pd.DataFrame(checks).to_csv(out_dir / "strategic_anticipation_validation.csv", index=False)
        raise SystemExit("FATAL: missing required strategic anticipation output files.")

    manifest = pd.read_csv(run_dir / "strategic_anticipation_manifest.csv")
    df = pd.read_csv(run_dir / "strategic_anticipation_per_run.csv")

    manifest_conds = manifest["condition"].drop_duplicates().tolist()
    record(
        "manifest_condition_count",
        len(manifest) == args.expected_conditions and len(manifest_conds) == args.expected_conditions,
        f"observed={len(manifest)} unique={len(manifest_conds)} expected={args.expected_conditions}",
    )
    obs_conds = df["condition"].drop_duplicates().tolist()
    record(
        "per_run_condition_count",
        len(obs_conds) == args.expected_conditions and set(obs_conds) == set(manifest_conds),
        f"observed={len(obs_conds)} expected={args.expected_conditions} manifest_match={set(obs_conds) == set(manifest_conds)}",
    )
    expected_rows = args.expected_conditions * args.expected_runs * 4
    record(
        "per_run_row_count",
        len(df) == expected_rows,
        f"observed={len(df)} expected={expected_rows}",
    )
    dups = int(df.duplicated(subset=["condition", "seed", "tier"]).sum())
    record("no_duplicate_keys", dups == 0, f"duplicates={dups}")
    expected_seeds = set(range(args.base_seed + 1, args.base_seed + args.expected_runs + 1))
    seed_ok = all(
        set(df.loc[df["condition"] == c, "seed"].unique()) == expected_seeds
        for c in obs_conds
    )
    record("paired_seed_alignment", seed_ok, f"expected={args.base_seed+1}..{args.base_seed+args.expected_runs}")
    seed_num = pd.to_numeric(df["seed"], errors="coerce")
    run_idx_num = pd.to_numeric(df["run_idx"], errors="coerce")
    integral_ok = bool(
        np.isfinite(seed_num).all()
        and np.isfinite(run_idx_num).all()
        and (seed_num == np.floor(seed_num)).all()
        and (run_idx_num == np.floor(run_idx_num)).all()
    )
    bijection_ok = bool(
        integral_ok and (seed_num.astype(int) == (args.base_seed + run_idx_num.astype(int))).all()
    )
    record("seed_run_idx_bijection", bijection_ok, "integral seed/run_idx and seed == base_seed + run_idx for all rows")
    tier_set_ok = bool(
        set(df["tier"].astype(str).unique()) == set(TIERS)
        and (df.groupby(["condition", "seed"])["tier"].nunique() == len(TIERS)).all()
        and len(df.groupby(["condition", "seed"])) == args.expected_conditions * args.expected_runs
    )
    record("exact_condition_seed_tier_grid", tier_set_ok, f"exact {args.expected_conditions}x{args.expected_runs}x{len(TIERS)} grid")
    finite_ok = bool(
        np.isfinite(pd.to_numeric(df["surv"], errors="coerce")).all()
        and np.isfinite(pd.to_numeric(df["nw"], errors="coerce")).all()
        and np.isfinite(pd.to_numeric(df["val_cap"], errors="coerce")).all()
    )
    record("finite_primary_outcomes", finite_ok, "surv, nw, and val_cap finite on all rows")

    pd.DataFrame(checks).to_csv(out_dir / "strategic_anticipation_validation.csv", index=False)
    if any(c["status"] == "fail" for c in checks):
        raise SystemExit("FATAL: strategic anticipation validation checks failed.")

    summary_rows = []
    level_rows = []
    surv_gaps = {}
    nw_gaps = {}

    for c in obs_conds:
        sub = df[df["condition"] == c]
        base = str(sub["base"].iloc[0])
        fam = str(sub["family"].iloc[0])

        def piv(col: str, mult: float = 1.0):
            return sub.pivot(index="seed", columns="tier", values=col) * mult

        ps = piv("surv", 100.0)
        pnw = piv("nw", 1e-3)
        pro = piv("invest_roic")
        pre = piv("real_ret")
        pvc = piv("val_cap")
        psi = piv("top10_sight", 100.0)
        psm = piv("sat_mat")
        pcm = piv("cmult")
        ppr = piv("post_rival_ratio")
        pt5 = piv("top5_conc", 100.0)
        pin = piv("inn_suc")
        pnc = piv("new_cmb")
        pni = piv("niches")
        pfc = piv("fc_cor")
        pnh = piv("fc_nh")
        pfe = piv("fc_re")

        sg = ps["premium"] - ps["none"]
        nwg = pnw["premium"] - pnw["none"]
        surv_gaps[c] = sg
        nw_gaps[c] = nwg

        sm, slo, shi, sp, sn = paired_t(sg)
        pam, palo, pahi, pap, _ = paired_t(ps["premium"] - ps["advanced"])
        pbm, _, _, pbp, _ = paired_t(ps["premium"] - ps["basic"])
        anm, _, _, anp, _ = paired_t(ps["advanced"] - ps["none"])
        nwm, nwlo, nwhi, nwp, _ = paired_t(nwg)
        nwpa, _, _, nwpap, _ = paired_t(pnw["premium"] - pnw["advanced"])
        rom, rolo, rohi, rop, _ = paired_t(pro["premium"] - pro["none"])
        rem, _, _, rep, _ = paired_t(pre["premium"] - pre["none"])
        vcm, vclo, vchi, vcp, _ = paired_t(pvc["premium"] - pvc["none"])
        sim, _, _, _, _ = paired_t(psi["premium"] - psi["none"])
        satg, _, _, _, _ = paired_t(psm["premium"] - psm["none"])
        cmg, _, _, _, _ = paired_t(pcm["premium"] - pcm["none"])
        prg, _, _, _, _ = paired_t(ppr["premium"] - ppr["none"])
        t5g, _, _, _, _ = paired_t(pt5["premium"] - pt5["none"])
        ing, _, _, _, _ = paired_t(pin["premium"] - pin["none"])
        ncg, _, _, _, _ = paired_t(pnc["premium"] - pnc["none"])
        nig, _, _, _, _ = paired_t(pni["premium"] - pni["none"])

        summary_rows.append({
            "condition": c, "base": base, "family": fam, "n_seeds": sn,
            "pooled_surv": float(ps.values.mean()),
            "none_surv": float(ps["none"].mean()), "basic_surv": float(ps["basic"].mean()),
            "advanced_surv": float(ps["advanced"].mean()), "premium_surv": float(ps["premium"].mean()),
            "surv_pn": sm, "surv_pn_lo": slo, "surv_pn_hi": shi, "surv_pn_p": sp,
            "surv_pa": pam, "surv_pa_lo": palo, "surv_pa_hi": pahi, "surv_pa_p": pap,
            "surv_pb": pbm, "surv_pb_p": pbp, "surv_an": anm, "surv_an_p": anp,
            "nw_none": float(pnw["none"].mean()), "nw_adv": float(pnw["advanced"].mean()), "nw_prem": float(pnw["premium"].mean()),
            "nw_pn": nwm, "nw_pn_lo": nwlo, "nw_pn_hi": nwhi, "nw_pn_p": nwp, "nw_pa": nwpa, "nw_pa_p": nwpap,
            "roic_pn": rom, "roic_pn_lo": rolo, "roic_pn_hi": rohi, "roic_pn_p": rop,
            "real_pn": rem, "real_pn_p": rep,
            "vc_none": float(pvc["none"].mean()), "vc_prem": float(pvc["premium"].mean()),
            "vc_pn": vcm, "vc_pn_lo": vclo, "vc_pn_hi": vchi, "vc_pn_p": vcp,
            "sight_pn": sim, "sat_none": float(psm["none"].mean()), "sat_prem": float(psm["premium"].mean()), "sat_pn": satg,
            "cmult_pn": cmg, "post_riv_pn": prg, "top5c_pn": t5g,
            "inn_suc_pn": ing, "new_cmb_pn": ncg, "niches_pn": nig,
            "pivots": float(sub["pivots"].mean()),
            "fc_cor_prem": float(pfc["premium"].mean()), "fc_nh_prem": float(pnh["premium"].mean()), "fc_re_prem": float(pfe["premium"].mean()),
            "fc_cor_none": float(pfc["none"].mean()), "fc_nh_none": float(pnh["none"].mean()), "fc_re_none": float(pfe["none"].mean()),
        })

        for t in TIERS:
            st = sub[sub["tier"] == t]
            level_rows.append({
                "condition": c, "base": base, "family": fam, "tier": t,
                "surv_pct": float(st["surv"].mean() * 100.0),
                "nw_k": float(st["nw"].mean() / 1000.0),
                "invest_roic": float(st["invest_roic"].mean()),
                "real_ret": float(st["real_ret"].mean()),
                "lat_mean": float(st["lat_mean"].mean()),
                "val_cap": float(st["val_cap"].mean()),
                "top10_sight_pct": float(st["top10_sight"].mean() * 100.0),
                "sat_mat": float(st["sat_mat"].mean()),
                "cmult": float(st["cmult"].mean()),
                "post_rival_ratio": float(st["post_rival_ratio"].mean()),
                "top5_conc_pct": float(st["top5_conc"].mean() * 100.0),
                "inn_suc": float(st["inn_suc"].mean()),
                "new_cmb": float(st["new_cmb"].mean()),
                "niches": float(st["niches"].mean()),
                "fc_cor": float(st["fc_cor"].mean()),
                "fc_nh": float(st["fc_nh"].mean()),
                "fc_re": float(st["fc_re"].mean()),
            })

    for row in summary_rows:
        c = row["condition"]
        prefix = "REAL" if c.startswith("REAL_") else "BASE"
        base = row["base"]
        ref_c1 = f"{prefix}_{base}_C1"
        ref_dc = f"{prefix}_{base}_DCAW1"
        if ref_c1 in surv_gaps and c != ref_c1:
            dm, dlo, dhi, dp, _ = paired_t(surv_gaps[c] - surv_gaps[ref_c1])
            row["dsurv_vs_c1"] = dm
            row["dsurv_vs_c1_lo"] = dlo
            row["dsurv_vs_c1_hi"] = dhi
            row["dsurv_vs_c1_p"] = dp
        if ref_dc in surv_gaps and c != ref_dc:
            dm2, dlo2, dhi2, dp2, _ = paired_t(surv_gaps[c] - surv_gaps[ref_dc])
            row["dsurv_vs_dcaw1"] = dm2
            row["dsurv_vs_dcaw1_lo"] = dlo2
            row["dsurv_vs_dcaw1_hi"] = dhi2
            row["dsurv_vs_dcaw1_p"] = dp2

    pd.DataFrame(summary_rows).to_csv(out_dir / "strategic_anticipation_summary.csv", index=False)
    pd.DataFrame(level_rows).to_csv(out_dir / "strategic_anticipation_tier_levels.csv", index=False)
    print(f"Strategic anticipation validation & analysis complete -> {out_dir}")


if __name__ == "__main__":
    main()
