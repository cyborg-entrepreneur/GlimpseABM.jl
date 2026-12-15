# Blind Cross-Family Code Audit Dossier (Round 3 — December 13, 2026)

This directory archives the **verbatim, unedited** prompts and reports from our independent cross-family code audit conducted prior to the certified Round 3 production run (`RUN_TAG = flux_r3_20261213_v2`, canonical engine commit `82ac982`).

- **Auditor:** OpenAI Codex CLI `0.177.3` (`gpt-6-astra`, `reasoning_effort = xhigh`, `-s read-only`), run strictly blind to all simulation outputs (`results/`), generated exhibits (`manuscript/generated/`, `manuscript/figures/`), and manuscript `.docx` drafts.
- **Verbatim Authenticity Note:** All prompt and report files inside `r3_codex_audit_20261213/` and `r3_codex_reaudit_20261213/` are archived **unedited** exactly as emitted on December 13, 2026. As a result, clickable file links inside those raw transcripts reflect the author's local monorepo path (`/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/...`) and local audit-playbook path (`~/.codex/skills/...`); each referenced relative path (`src/...`, `scripts/...`, `test/...`) maps 1-to-1 to this repository.
- **Historical Commit Explanatory Notes:** See [`COMMIT_HISTORY_NOTES.md`](COMMIT_HISTORY_NOTES.md) (also attached verbatim to each commit via native `git notes` under `refs/notes/commits` and GitHub Commit Comments) for line-verified explanations of key historical commits (`6f5f839`, `c88c7f0`, `d16e171`, `ef5d773`, `709ed58`, `8215a12`, `89a2298`, `efa08c2`) with zero history rewriting.

---

## Chronological Reading Guide (Initial Audit → Intermediate Re-Audits → Final Sign-Off)

Because multiple re-audit passes were conducted on the same day—and intermediate passes that caught deeper simultaneous-isolation (`NF`) edge cases are preserved verbatim alongside the final sign-off—use the table below to follow the exact progression to **0 Blocking defects across all 5 dimensions**:

| # | Audit Dimension | Stage 1: Initial Audit (`f400849`) | Intermediate Re-Audit(s) *(Preserved Verbatim)* | Final Certified Sign-Off (`82ac982`) | Final Status |
|---|---|---|---|---|---|
| 1 | **Numerical, RNG & Determinism** | `r3_codex_audit_20261213/numerical-rng-and-determinism.md` (**0 Blocking**, 2 Should Fix) | — | Same (0 Blocking; Should Fix softmax shift & Dict sort addressed in `82ac982`) | **PASS (0 Blocking)** |
| 2 | **Dead Mechanisms & Ablations** | `r3_codex_audit_20261213/dead-mechanisms-and-ablations.md` (2 Blocking, 2 Should Fix) | — | `r3_codex_reaudit_20261213/dead-mechanisms-and-ablations.md` (flagged `SF-1` subnormal temperature boundary, **subsequently CLOSED** in `final_strategic-layer-symmetry.md:9`) | **PASS (0 Blocking)** |
| 3 | **Mechanism Fidelity** | `r3_codex_audit_20261213/mechanism-fidelity.md` (3 Blocking, 2 Should Fix) | — | `r3_codex_reaudit_20261213/mechanism-fidelity.md` *(note: auditor explicitly discloses an initial local memory-index lookup on line 5; zero prohibited files opened; 3 non-blocking Should Fix items remain — see below)* | **PASS (0 Blocking)** |
| 4 | **Reproducibility & Statistics** | `r3_codex_audit_20261213/reproducibility-and-stats.md` (12 Blocking, 3 Should Fix) | `r3_codex_reaudit_20261213/reproducibility-and-stats.md` (caught B1/B2/S1–S4) | `r3_codex_reaudit_20261213/final_reproducibility-and-stats.md` (B1, B2, S1–S3 CLOSED; 1 non-blocking Should Fix `S4` remains — see below) | **PASS (0 Blocking)** |
| 5 | **Strategic-Layer Symmetry & NF Isolation** | `r3_codex_audit_20261213/strategic-layer-symmetry.md` (3 Blocking) | `r3_codex_reaudit_20261213/strategic-layer-symmetry.md` → `final_strategic-layer-symmetry.md` *(intermediate FAIL: caught culled-investment pivot & NF innovation reuse)* → `signoff_strategic-layer-symmetry.md` *(intermediate FAIL: closed culled-pivot; caught lookback mutation)* | `r3_codex_reaudit_20261213/signoff_innovation_isolation.md` (NF innovation reuse lookback CLOSED; forward/reversed culled-pivot & expired-use regression tests verified) | **PASS (0 Blocking)** |

See `r3_codex_audit_20261213/04_MERGED_CODEX_AUDIT_REPORT.md` for the complete consolidated human triage across all 19 unique Blocking defects (Tier 1–Tier 4) and intentional architectural boundary dispositions (`SB` sequential `early_signals`, symmetric macro ignorance prior, and symmetric 7% market-wide imitation reuse).

---

## Transparent Accounting of the 4 Residual Non-Blocking `Should Fix` Items

At certified commit `82ac982`, **zero Blocking defects** remain across all five dimensions. Four minor, non-blocking `Should Fix` items documented in the final re-audit transcripts remain intentionally unedited after the `82ac982` freeze so that the production engine `src/` remains strictly locked to the 50-seed ARC execution:

1. **`S1` — Starter-knowledge dictionary layout sensitivity (`mechanism-fidelity.md`, `src/knowledge.jl:336–344`):** `ensure_starter_knowledge!` samples from unsorted dictionary values prior to sorting the accessible set. Affects behavior only under artificial dictionary capacity resizing; fully deterministic under fixed Julia version and verified across architectures (`88/88` live seed replay PASS, `max |Δsurv| = 0.00e+00`).
2. **`S2` — Reuse-history key layout sensitivity (`mechanism-fidelity.md`, `src/innovation.jl:91–95`):** `sample_signature` collects dictionary keys prior to random indexing. Internal combination signatures remain 100% consistent (`190/190` live probe innovations clean); affects selection only under artificial dictionary capacity resizing.
3. **`S3` — 300-month innovation reuse lookback window (`mechanism-fidelity.md`, `src/config.jl:521`, `src/innovation.jl:95–103`):** Sampling precedes the history-window slice. Explicitly noted by the auditor as non-blocking for our canonical 60-month horizon because the entire 60-round simulation fits inside the 300-month window.
4. **`S4` — Appendix A2 column coverage wording (`final_reproducibility-and-stats.md`, `scripts/audit_r3_exhibits_and_docx.py:170–299`):** The Appendix A2 automated check verifies row identities, treatment effects, and confidence intervals rather than every secondary descriptive column, whereas the script's summary banner describes full `"cell-for-cell"` table verification. All 33 capacity cells' effects and CIs are verified against the raw ARC CSV.
