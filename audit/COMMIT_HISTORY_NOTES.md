# Historical Commit Explanatory Notes — `cyborg-entrepreneur/GlimpseABM.jl`

In accordance with strict audit hygiene, **zero historical commit messages or hashes were rewritten or force-pushed**.
Instead, this file—mirrored verbatim as native `git notes` (`refs/notes/commits`) and GitHub Commit Comments on each commit page—provides diff-verified, line-level explanations of what key historical commits actually changed, clarifying wording that could otherwise be misread out of context.

To view attached native git notes locally after fetching (`git fetch origin refs/notes/commits:refs/notes/commits`):

```bash
git log --show-notes
```

---

## `6f5f839` (`6f5f839fe810`) — Initial public release (2026-05-28)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact scope:** First standalone Julia-only public export from the development repository (`Glimpse_ABM`) containing 15 core `src/*.jl` files, 4 experiment/exhibit scripts, `Project.toml`/`Manifest.toml`, and the initial regression test suite.
- **Predecessor state:** Exported immediately after sunsetting the early Python prototype (`de3c709`) and completing the May 27 observable-only refactor (`5abb7ef`–`18784f0`), which removed legacy direct pro-AI tier bonuses so AI capability acted exclusively through observable information primitives.
- **Lineage:** For the exact untouched January 2026 Round 1 codebase (including early Python + Julia files), see archival tag `v1-published-results-2026-01-31` (`89a2298`).

---

## `c88c7f0` (`c88c7f0359a8`) — Sync engine, robustness suite, and tests to current canonical state (2026-06-22)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact scope:** Brought the public repository to June 22 canonical parity: heavy-tail niche-size opportunity model (`NICHE_SIZE_LOG_SIGMA = 1.5`), per-investment ledger telemetry, configurable derived-knowledge quality gate (`0.55`), and the all-tier AGI strategy ladder (`S1` consensus discounting, `S2` comparative-advantage/component routing, `S3` complement-seeking, and `S4` composite). All 1,525/1,525 tests passed.
- **Clarification on "scrubbed to neutral robustness language":** This referred solely to replacing manuscript-internal review labels (e.g., "Reviewer 1 critique", "Editor note") with mechanism-descriptive condition names for double-blind submission. No technical mechanism descriptions or bug histories were altered or concealed.

---

## `d16e171` (`d16e1710f878`) — Scrub review-process references and author identity for peer-review release (2026-07-23)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact diff verified:** 17 files changed, +48 / -51 lines; **0 logic lines modified**; all 1,525/1,525 tests unchanged.
- **Exact edits performed (strictly double-blind anonymization):**
  1. Removed `Author: David Townsend` from `src/GlimpseABM.jl` and set `Project.toml` authors to `["Anonymous (under peer review)"]`.
  2. Renamed `Reviewer*` test harness modules/fixtures to `Robustness*` and removed dated `(review decision #N)` / `(review finding)` parentheticals from inline comments.
- **Zero concealment of defects:** Every technical explanation of prior bugs remained verbatim in the codebase—including v2.3 silent-zero action-key mismatches (`test/test_action_keys.jl`), degenerate `LogNormal` innovativeness (`src/config.jl`), and unreachable lifecycle excision (`src/market.jl`, `src/models.jl`).

---

## `ef5d773` (`ef5d7738775a`) — Fix author initial in theory-citation docstring (Rady, R. -> Rady, J.) (2026-07-23)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact diff:** Single-character docstring correction in `src/GlimpseABM.jl:11` (`Rady, R.` -> `Rady, J.`).
- **Round 3 SHA-256 note:** In Round 3 (`efa08c2`, tag `v3-r3-certified-2026-12-13`), all 17 `src/*.jl` files were synced byte-for-byte identically from canonical ARC production commit `82ac982` so every `src/` SHA-256 hash matches the 50-seed ARC execution identically. Because preserving exact `82ac982` byte parity took precedence over post-freeze comment edits, `src/GlimpseABM.jl:11` retains `82ac982`'s verbatim docstring while `README.md` and `Project.toml` carry the corrected `Rady, J.` / `Judy Rady`.

---

## `709ed58` (`709ed589b112`) — Sync engine, suite, and tests to the July 20 production state (2026-07-23)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact scope:** Synced the public package to exact Round 2 July 20 ARC production parity (`flux_full_20260720_v1`), incorporating pure outstanding-capital crowding (`I/K`, `CROWDING_INDEX_BLEND = 0.0`), July 1 staleness-cull fix (`B1`), venture-panel causal telemetry, the 33-cell capacity-identification sweep (`scripts/run_capacity_identification_sweep.jl`), and the 9-cell post-hoc strategic counterfactual suite (`scripts/run_posthoc_strategic_counterfactuals.jl`). Full test suite: 1,728/1,728 passing.

---

## `8215a12` (`8215a1265694`) — Update supplementary appendices (2026-07-23, branch agent/update-supplementary-appendices, PR #1)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact diff verified:** 1 file changed (`docs/supplementary_appendices.docx`, binary update from 514,895 bytes to 521,049 bytes). **Zero simulation source files (`src/`), scripts, manifests, or tests were touched.**
- **Archival & PR disposition:** Tagged as `v2-r2-submitted-2026-07-23` to preserve the exact Round 2 submission state, and fast-forward merged cleanly into `main` prior to Round 3 (`efa08c2`) with zero history rewriting (resolving GitHub PR #1 as `MERGED`).

---

## `89a2298` (`89a2298c022c`) — Archive exact Round 1 (January 2026) codebase (tag v1-published-results-2026-01-31)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact scope:** Orphan archival branch (`archive/v1-published-results-2026-01-31`) and annotated tag (`v1-published-results-2026-01-31`) containing all 86 files (2.37 MB) copied 100% verbatim from private commit `6179270` (`git archive v1-published-results-2026-01-31`).
- **Intentionally unedited:** Preserved without scrubbing so editors can audit the exact January 2026 submission state—including early January 2026 AI-drafted working memos (`START_HERE.md`, `ICC_ANALYSIS_CORRECTED.md`, `STATISTICAL_IMPLEMENTATION_COMPLETE.md`, `RUN_LEVEL_ANALYSIS_IMPLEMENTATION.md`) and an earlier AMJ submission draft template (`MANUSCRIPT_STATISTICAL_LANGUAGE.md`).

---

## `efa08c2` (`efa08c21894d`) — Sync certified Round 3 canonical engine (tag v3-r3-certified-2026-12-13)

Explanatory Audit Note (added 2026-12-15; original commit untouched):

- **Exact scope:** Synced the complete certified Round 3 package onto `main` after fast-forward merging `v2-r2-submitted-2026-07-23` (`8215a12`):
  1. All 17 `src/*.jl` files are **100% byte-identical (SHA-256 verified)** to canonical ARC production commit `82ac982` (`RUN_TAG = flux_r3_20261213_v2`), incorporating all 8 September 2026 fixes, December Issues #1–#6 (`3e9d306`), the audited strategic-anticipation tool-symmetry layer (`7b42300`), and all 19 blind cross-family Codex audit blockers + 6 deeper NF simultaneous-isolation edge cases (`82ac982`).
  2. Verified 3,080/3,080 Julia tests + 16/16 Python unittest checks, 5/5 blind Codex re-audit (`0 Blocking`; 4 minor non-blocking `Should Fix` items documented in `audit/README.md`), and 88/88 cross-architecture live seed replay (`max |Δsurv| = 0.00e+00`).
  3. Preserved July R2 manifests untouched in `manifests/r2_20260720_v1/`, added certified R3 manifests + initial 17-cell 30-seed third-order diagnostic sweep in `manifests/r3_20261213_v2/`, and archived verbatim blind Codex prompts/reports in `audit/`.

---

## `efd1042` (`efd104224b34`) — Elevate Three-Level GPS & Adoption to 50-Seed Core Suite #6 (2026-12-16)

Explanatory Audit Note (added 2026-12-16; zero `src/` modifications):

- **Exact scope:** Elevated the Three-Level GPS Diffusion, Exogenous Frontier Adoption-Share, and Endogenous Strategic Adoption suite from the initial 17-cell 30-seed exploratory sweep to a full **23-cell × 50-seed** core manuscript suite (`N = 1,000`, `60` rounds, `BASE_SEED = 20260425`, `1,150` paired markets; `19` new unique conditions + `4` ARC anchor cells), bringing certified Round 3 production totals to **`9,750` unique paired markets (`9,750,000` founder histories; `9,950` total suite-cell runs)**.
- **Frozen engine guarantee:** All 17 `src/*.jl` files remained **100% byte-identical (SHA-256 verified)** to canonical engine commit `82ac982` (`src_dirty = false`).
- **Verification:** `4/4` Core Suite #6 ARC anchor replays verified (`max |Δsurv| = 0.00e+00`, `max |ΔVC| = 1.11e-16`), `250/250` production validation checks PASS, `93/93` source and `49/49` exhibit SHA-256 digests exact (adding Manuscript Figure 6 and Table 7), and `630/630` Word report data cells exact. Separately, live isolated 200-run re-execution of verbatim Round 1 tag `v1-published-results-2026-01-31` (`6179270`, matching `run_fixed_tier_analysis.jl`) confirmed direct Round 1 reproduction (`No AI 56.70% → Premium 35.30%`, `P−N = -21.40 pp`, `t = -6.11`, `p < 10⁻⁷` vs. Jan 31 reported `~60% → ~35%`, `-23.3 pp`).

---
