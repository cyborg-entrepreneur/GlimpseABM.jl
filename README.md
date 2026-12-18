# GlimpseABM.jl

Canonical Julia implementation of **GlimpseABM**, an agent-based model of AI-augmented entrepreneurial decision-making under Knightian uncertainty (*Into the Flux: AI Augmentation and the Paradox of Future Knowledge*, *Entrepreneurship Theory and Practice* Special Issue `ETP-2026-01-SI-0103`).

The model operationalizes the four dimensions of Knightian uncertainty from Townsend et al. (2025, *Academy of Management Review*):

1. **Actor ignorance** — information gaps about current states (first-order).
2. **Practical indeterminism** — unpredictable execution outcomes.
3. **Agentic novelty** — genuinely new possibilities created by entrepreneurial action.
4. **Competitive recursion** — strategic interdependence and crowding among actors.

AI is modeled as four capability/cost **tiers** (`none`, `basic`, `advanced`, and `premium` / `frontier_ai`). These represent abstract treatment conditions and adaptive adoption choices—not predictions about any specific system or a claim that the frontier tier is full AGI.

---

## Certified Round 3 Release & Archival Tags

This repository preserves the complete, unrewritten revision trail so editors and reviewers can audit every submission round directly:

| Git Tag | Revision Milestone | Scope & Provenance |
|---|---|---|
| `v1-published-results-2026-01-31` | **Round 1 Submission (Jan 2026)** | Exact January 2026 codebase archived verbatim without scrubbing from commit `6179270` (`git checkout v1-published-results-2026-01-31`). |
| `v2-r2-submitted-2026-07-23` | **Round 2 Submission (Jul 2026)** | Exact July 23, 2026 public package (`8215a12`, `flux_full_20260720_v1`); historical manifests archived in `manifests/r2_20260720_v1/`. |
| `v3-r3-certified-2026-12-13` *(certified tag `efd1042`; `main` adds docs & crossed Layer 4 archive with `src/` unchanged)* | **Round 3 Certified Release (Dec 2026)** | Canonical `src/` byte-identical to certified engine commit `82ac982` (`RUN_TAG = flux_r3_20261213_v2`, 9,750 unique paired markets / 9,750,000 founder histories across 6 core 50-seed suites—including the elevated 23-cell × 50-seed Strategic Diffusion, Adoption-Share & Endogenous Adoption suite—plus 200 follow-up crossed Layer 4 × `REAL_NF_C8FH` markets archived in `manifests/r3_20261213_v2/layer4_crossed_c8fh/`; 9,950 core suite-cell runs including 4×50 cross-suite anchor checks). Verified by 3,080 Julia + 16 Python tests, 5/5 blind cross-family Codex re-audit (`0 Blocking`; 20 raw → 19 unique initial blockers + 6 NF edge cases; 4 minor non-blocking `Should Fix` items documented in [`audit/README.md`](audit/README.md)), 88/88 live cross-architecture seed replay + 4/4 Core Suite #6 ARC anchor replays (`max |Δsurv| = 0.00e+00`, `max |ΔVC| = 1.11e-16`), and SHA-256 exhibit manifests (`manifests/r3_20261213_v2/`). |

---

## AI Assistance & Human Oversight Disclosure

Throughout this project's two-year evolution, the human authors conceived and directed every scientific element of the study—originating the theoretical framework, defining the Knightian uncertainty constructs and observable-only micro-primitives, anchoring exogenous parameters to empirical benchmarks, designing the experimental suites and counterfactual factorials, adjudicating every modeling decision and audit finding, and writing and interpreting the theoretical contributions. To translate those human-specified designs into a scalable computational codebase (evolving from early Python prototypes to the canonical Julia engine: 21,106 lines in `src/`, 10,147 lines in `test/`, and 16,426 lines of active public experiment and verification scripts on `GlimpseABM.jl`—47,679 total code lines, compared with 36,674 active and historical script lines and 67,924 total code lines in the full development repository, measured Dec 16, 2026 at canonical commit `82ac982`), the authors worked iteratively with AI coding tools that drafted the majority of the implementation code, Python-to-Julia refactoring, diagnostic probes, and test/exhibit scaffolding under continuous human architectural guidance and fail-closed executable verification.

In addition, before Round 3 production execution, we commissioned an independent cross-family AI code audit (OpenAI Codex CLI `gpt-6-astra`, operating in a read-only sandbox strictly blind to all simulation outputs and manuscript prose across five risk dimensions). Every raw audit prompt, initial report, intermediate re-audit, and final `0 Blocking` sign-off report—along with a chronological index and transparent accounting of 4 minor non-blocking `Should Fix` items—is archived verbatim in [`audit/`](audit/) (start with [`audit/README.md`](audit/README.md)).

---

## Requirements & Setup

- **Julia ≥ 1.11** (production ARC runs used **Julia 1.11.3**; local verification also passes bit-identically on **Julia 1.12.x**).
- **Python ≥ 3.10** with `numpy` and `pandas` (for the multi-process strategic-anticipation suite, third-order sweep, analysis builders, and verification tools).

From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

If using a different Julia minor version than `Manifest.toml`, resolve cleanly against `Project.toml`:

```bash
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

## Running the Test Suite (3,096 Checks)

```bash
# 3,080 Julia unit, behavioral, placebo, fairness, and strategic-symmetry checks
julia --project=. --threads=auto test/runtests.jl

# Python statistical, panel-semantics, and Holm-adjustment regression checks
python3 -m unittest discover -s test -p 'test_*.py'
```

## Reproducing Round 3 Experiments & Audits

See [REPRODUCING.md](REPRODUCING.md) for exact production launch settings (`RUN_TAG = flux_r3_20261213_v2`, `BASE_SEED = 20260425`, `N_AGENTS = 1000`, `N_ROUNDS = 60`, `N_RUNS = 50`), historical Round 1 / Round 2 checkout commands, and verification instructions.

Quick entry points:

```bash
# Main fixed-tier robustness & adoption suites (expanded / adoption presets)
SUITE_PRESET=expanded VENTURE_PANEL=1 julia --project=. --threads=auto scripts/run_reviewer_robustness_suite.jl
SUITE_PRESET=adoption VENTURE_PANEL=1 julia --project=. --threads=auto scripts/run_reviewer_robustness_suite.jl

# 33-cell capacity identification & 9-cell post-hoc strategic suites
julia --project=. --threads=auto scripts/run_capacity_identification_sweep.jl
julia --project=. --threads=auto scripts/run_posthoc_strategic_counterfactuals.jl

# 33-cell Round 3 strategic-anticipation factorial & 23-cell Core Suite #6 (50-seed GPS diffusion & adoption)
python3 scripts/run_strategic_anticipation_suite.py
python3 scripts/run_third_order_share_sweep.py

# Visible choice-set overlap vs. realized concentration diagnostic probe
julia --project=. scripts/probe_choice_set_overlap.jl
```

## Repository Layout

```text
src/                              # Canonical Julia ABM engine (byte-identical to commit 82ac982)
  GlimpseABM.jl                   # Module entry point and exports
  config.jl                       # Model configuration and empirical calibration
  models.jl                       # Core data structures and capacity-limited realized returns
  agents.jl                       # Agent resources, decisions, learning, outcomes
  information.jl                  # Independent/correlated AI & human information generation
  knowledge.jl                    # Knowledge signals, perception, and disconfirmation
  innovation.jl                   # Innovation, recombination, and endogenous niche creation
  market.jl                       # Market environment, opportunities, and crowding load (I/K)
  market_conditions.jl            # Typed market-condition schema
  uncertainty.jl                  # Four-dimensional Knightian uncertainty tracking
  strategy.jl                     # Audited tool-symmetry strategic-anticipation & routing rules
  open_action.jl                  # Mid-venture focal-I/K pivot & directed opportunity creation
  simulation.jl                   # Round orchestration (sequential SB & strict simultaneous NF)
  action_keys.jl, numpy_rng.jl, utils.jl, io.jl

scripts/                          # All 6 core 50-seed production suites, probes, replay & audit
test/                             # 3,080 Julia + 16 Python regression checks
arc/                              # Path-parameterized Slurm HPC launch contract
manifests/
  r3_20261213_v2/                 # Certified R3 manifests, SHA-256 digests, 88/88 replay, Core Suite #6, choice_set_probe_50seed/ & layer4_crossed_c8fh/
  r2_20260720_v1/                 # Preserved historical Round 2 (July 20, 2026) manifests
audit/
  README.md                       # Chronological index, sign-off table & 4 non-blocking Should Fix items
  COMMIT_HISTORY_NOTES.md         # Diff-verified explanatory notes for key historical commits (mirrors git notes)
  r3_codex_audit_20261213/        # Blind cross-family Codex initial audit prompts & raw reports
  r3_codex_reaudit_20261213/      # Post-remediation Codex re-audit prompts & 0-Blocking sign-offs
docs/
  README.md                       # Documentation index (model spec, lifecycle protocol & Round 2 archival notice)
  glimpse-model-v5.md             # Anonymized canonical 82ac982 mathematical & algorithmic model specification
  COMPUTATIONAL_LIFECYCLE_PROTOCOL.md # Sanitized Nine-Gate (Gates 0–8) computational research lifecycle protocol template
  supplementary_appendices.docx   # Historical Round 2 supplement (July 23, 2026; preserved for archival continuity)
AUDIT_CORRECTIONS.md              # Chronological log of Sept 2026 & Dec 2026 R3 audit remediations
REPRODUCING.md                    # Exact reproduction & cross-architecture verification guide
```

## Citation

If you use this software in academic research, please cite:

> Townsend, D. M., Hunt, R. A., Rady, J., Manocha, P., & Jin, J-H. (2025).
> Are the Futures Computable? Knightian Uncertainty & Artificial Intelligence.
> *The Academy of Management Review*, 50(2), 415–440.

## License

MIT — see [LICENSE](LICENSE).
