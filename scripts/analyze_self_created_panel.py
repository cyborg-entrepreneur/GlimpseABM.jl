#!/usr/bin/env python3
"""Self-created venture-panel aggregation for the July 2026 v5 canonical run.

Reuses the canonical sight definition used by build_manuscript_exhibits_v5.py:
top_cut = latent.quantile(0.90); sight = % of a tier's bets with latent >= top_cut.
The supplemental panel adds the self_created vs other-created split that the July
2026 venture ledger makes computable.

Run from .../glimpse_abm/julia:
  python3 scripts/analyze_self_created_panel.py [RUN_DIR]
Default RUN_DIR = results/reviewer_robustness_20260701_210049 (expanded, VENTURE_PANEL).
Reads BASELINE_run*_ledger.csv + BASELINE_run*_venture.csv from RUN_DIR/venture_panel/.
"""
import sys, glob
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "reviewer_robustness_20260701_210049"
PANEL = RUN / "venture_panel"
TIERS = ["none", "basic", "advanced", "premium"]
TLAB = {"none": "No AI", "basic": "Basic", "advanced": "Advanced", "premium": "Frontier"}

led_files = sorted(glob.glob(str(PANEL / "BASELINE_run*_ledger.csv")))
ven_files = sorted(glob.glob(str(PANEL / "BASELINE_run*_venture.csv")))
print(f"RUN={RUN.name}  ledger files={len(led_files)}  venture files={len(ven_files)}")

# ---- per-investment ledger ---------------------------------------------------
led = pd.concat([pd.read_csv(f) for f in led_files], ignore_index=True)
led = led[(led.latent > 0) & (led.realized >= 0)].copy()
top_cut = led.latent.quantile(0.90)                      # CANONICAL top-decile cut
led["is_top"] = (led.latent >= top_cut).astype(float)
led["tier"] = pd.Categorical(led.tier, TIERS, ordered=True)
g = led.groupby("tier", observed=True)

sight   = (g.is_top.mean() * 100).reindex(TIERS)         # % bets in the TRUE top decile
yield_  = g.realized.mean().reindex(TIERS)               # mean realized multiple
crowd   = g.crowding.mean().reindex(TIERS)
created = (g.is_created.mean() * 100).reindex(TIERS)     # % bets in ANYONE-created niches
self_sh = (g.self_created.mean() * 100).reindex(TIERS)   # % of ALL bets that are SELF-created
# of the created bets, what fraction did the founder create themselves vs enter another's:
self_of_created = (g.apply(lambda d: d.self_created.sum() / max(d.is_created.sum(), 1) * 100,
                           include_groups=False)).reindex(TIERS)
nbets   = g.size().reindex(TIERS)

print(f"\ntop_cut (90th pct latent, pooled BASELINE) = {top_cut:.3f}   N bets = {len(led):,}")
hdr = f"{'tier':<10}{'n_bets':>9}{'sight%':>8}{'yield':>8}{'crowd':>8}{'created%':>10}{'selfCreated%':>14}{'self|created%':>15}"
print("\n=== PER-TIER (BASELINE mixed-tier panel) ===")
print(hdr)
for t in TIERS:
    print(f"{TLAB[t]:<10}{int(nbets[t]):>9,}{sight[t]:>8.1f}{yield_[t]:>8.3f}{crowd[t]:>8.2f}"
          f"{created[t]:>10.1f}{self_sh[t]:>14.1f}{self_of_created[t]:>15.1f}")

# frontier-vs-noAI headline ratios
print(f"\nSIGHT ratio frontier/no-AI = {sight['premium']/sight['none']:.2f}x "
      f"({sight['premium']:.1f}% vs {sight['none']:.1f}%)")
print(f"YIELD frontier vs no-AI    = {yield_['premium']:.3f} vs {yield_['none']:.3f} "
      f"(flat = paradox)")

# ---- per-agent venture summary (created-niche share, hit counts) -------------
ven = pd.concat([pd.read_csv(f) for f in ven_files], ignore_index=True)
ven["tier"] = pd.Categorical(ven.tier, TIERS, ordered=True)
vg = ven.groupby("tier", observed=True)
print("\n=== PER-AGENT venture summary (means by tier) ===")
cols = [c for c in ["frac_created_niches", "n_investments", "n_hit_10x", "n_hit_50x",
                    "n_bet_latent_50x", "mean_latent", "mean_crowding", "wealth_multiple",
                    "value_capture_mean"] if c in ven.columns]
print(f"{'tier':<10}" + "".join(f"{c[:15]:>16}" for c in cols))
for t in TIERS:
    row = vg.get_group(t)[cols].mean()
    print(f"{TLAB[t]:<10}" + "".join(f"{row[c]:>16.3f}" for c in cols))

# distinct created niches per market — best-effort proxy (capacity tags a niche within a run)
if "capacity" in led.columns and "run_idx" in led.columns:
    cre = led[led.is_created == 1]
    dist = cre.groupby("tier", observed=True).apply(
        lambda d: d.groupby("run_idx").capacity.nunique().mean(), include_groups=False).reindex(TIERS)
    print("\n=== distinct created-niche capacities per run (proxy) ===")
    for t in TIERS:
        print(f"  {TLAB[t]:<10} {dist[t]:.1f}")
    print("  NOTE: proxy = distinct `capacity` values among created bets per run.")
