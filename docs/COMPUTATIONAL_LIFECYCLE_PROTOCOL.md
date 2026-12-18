# Stage-Gated Computational Research Lifecycle Protocol (Double-Blind Open-Source Template)

**Provenance & Chronology Note:** This standalone, anonymized methodological protocol codifies the structural governance lessons distilled during the two-year development, cross-family auditing, and remediation of *Into the Flux* (Round 1 through Round 3; canonical engine commit `82ac982`, replication standard `GlimpseABM.jl`). Formalized in October 2026 as a prospective, script-enforced standard for subsequent AI-assisted computational studies (agent-based models, LLM-agent simulations, and NK landscapes), it is shared transparently in response to editorial inquiries on how authors, reviewers, and journals can operationalize verifiable human supervision over AI-assisted simulation research. While *Into the Flux* established the downstream verification, blind-auditing, live-replay, and cryptographic-manifest standards (`Gates 1–8` in Appendix C), this prospective protocol extends those controls upstream with machine-checked reading, problematization, theory-dialogue, specification-trace, and production-freeze gates (`G0`–`G7`).

---

## 1. Core Architectural Principle: Artifact-Only Handoffs

> **Every stage reads the formal handoff artifact written by the prior stage—never the conversational chat history.**

All stage outputs reside as versioned, schema-validated files under `study/` (Markdown for scholarly and specification artifacts; JSON for the production freeze contract). If a downstream stage cannot execute solely from its upstream handoff artifact, the upstream stage is incomplete and cannot close. This rule serves three methodological purposes:
1. It eliminates conversational drift and prompt-history ambiguity across multi-month research projects;
2. It enables lossless role handoffs across independent AI model families (e.g., Builder family vs. Auditor family); and
3. It creates a transparent, self-contained audit trail for peer reviewers without relying on uncurated conversational transcripts.

---

## 2. Separation of Roles & Human Scholarly Authority

Rigorous human supervision in AI-assisted simulation research does not mean manually reading tens of thousands of lines of code in isolation; it means structurally partitioning scholarly authorship, software implementation, adversarial verification, and computational execution:

- **Human Lead Scholar(s) (Six Structural Decision Gates: `G0`, `G1`, `G2`, `G4`, `G6`, `G7`):** Retain exclusive authority over research-question framing (`G0`), primary-text reading and critical argument extension (`G1`), problematization and theory-specification approval (`G2`), adjudication of adversarial audit findings (`G4`), formal approval of the pre-production experimental freeze (`G6`), and theoretical interpretation and proposition induction (`G7`). Automated gate-enforcement scripts structurally refuse to advance until human scholarly inputs and explicit approval notes are recorded.
- **Model Builder (Code Generation & Testing):** Translates the human-approved formal specification (`02d_MODEL_SPEC.md`) into executable simulation and test code, tagging every mechanism (`# [M<n>]`) and parameter (`# [P<n>]`) for automated traceability (`03_SPEC_TRACE.md`).
- **Independent Cross-Family Auditor (Read-Only, Results-Blind):** Uses a distinct AI model family from the builder in a read-only sandbox with access to the theory brief (`02c_THEORY_BRIEF.md`), model specification (`02d_MODEL_SPEC.md`), trace matrix (`03_SPEC_TRACE.md`), and source/test code—*never* the exploratory design log, conversation history, or simulation results (*an auditor that has seen results audits toward them*).
- **Read-Only Critics (`anomaly-reader`, `alternative-mechanism-critic`):** Flag nulls, reversals, and regime boundaries into `05_ANOMALIES.md` and propose competing causal explanations plus discriminating ablations prior to interpretation closure; critics never modify code or overwrite artifacts directly.
- **Deterministic Automation Scripts:** Handle reproducible literature querying, evidence-table compilation, specification-to-code trace verification, freeze-digest validation, HPC job monitoring, cross-architecture live seed replay, and SHA-256 exhibit manifests.

---

## 3. Nine-Stage Lifecycle & Six Script-Enforced Human Gates (`G0`–`G7`)

| Stage | Sub-Stage & Activity | Primary Owner | Reads | Writes (`study/`) | Gate / Close-Out Check |
|---|---|---|---|---|---|
| **0** | Research Question & Simulation Justification | Human Scholar(s) | Prior theory & foundational concepts | `00_RESEARCH_QUESTION.md` | **`G0` (Human):** Worth modeling? Mechanism, outcome, venue, and uninteresting null explicitly stated. |
| **1a** | Systematic Review Protocol | Human-approved protocol | `00` | `01a_REVIEW_PROTOCOL.md` | Explicit human approval line recorded prior to any search. |
| **1b** | Reproducible Search, Screening & Extraction | Scripted OpenAlex search + structured extraction | `01a` | `01b_EVIDENCE_TABLE.md`, `literature/` | Automated: PRISMA counts populated; zero unresolved extraction errors. |
| **1c–1e** | Structured Literature Analysis, Brief & Key-Work Reading Packet | Synthesis agent (keyed to evidence IDs `E<n>`) | `01a`, `01b`, full texts | `01c_LITERATURE_ANALYSIS.md`, `01d_LITERATURE_BRIEF.md`, `01e_READING_PACKET.md` | Automated: Contradiction matrix, assumptions map, and 8–15 primary-text `K<n>` entries with section pointers. |
| **1f** | **Primary-Text Reading & Reflection** | **Human Scholar(s) exclusively** | Primary texts (`K1..Kn`) | `01f_REFLECTIONS.md` | **`G1` (Human Reading Gate):** Script refuses closure until every `K<n>` carries `status: read` or `skipped: <reason>` and ≥1 numbered argument extension (`EXT<n>`). Agents never edit `01f`. |
| **2a** | Literature Problematization | Problematization pass (Alvesson & Sandberg typology) | `01f` first, then `01b–01d`, `00` | `02a_PROBLEMATIZATION.md` | Names assumption challenged with `E<n>` keys; carries forward every human `EXT<n>`. |
| **2b** | Multi-Round Theory Dialogue | Specification architect + **Human Scholar(s)** | `02a`, `01f` | `02b_THEORY_DIALOGUE.md` | Requires ≥1 substantive human dialogue round and explicit human `dialogue: closed` marker. |
| **2c** | Theory Brief & Formal Model Specification | Specification architect (human-reviewed) | Closed `02b` | `02c_THEORY_BRIEF.md`, `02d_MODEL_SPEC.md` | **`G2` (Human Theory Gate):** Human verifies the argument is theirs, focal mechanism is irreducible, parameters are strictly `calibration:` or `premise:`, and expected signatures `S<n>` are falsifiable. |
| **3** | Traceable Model Implementation & Nesting Tests | Builder model family | `02d_MODEL_SPEC.md` only | `model/`, `test/`, `03_SPEC_TRACE.md` | Automated: All unit & exact-nesting ablation tests pass; zero `untraced` `M/P/S/A` rows; any deviation halts for human review. |
| **4** | Cross-Family Results-Blind Adversarial Audit | Distinct Auditor model family (read-only) | `02c`, `02d`, `03`, code | `04_AUDIT_REPORT.md`, `study/audit/` | **`G4` (Human Audit Gate):** Human reviews all `Blocking` and `Should Fix` deltas; every blocker closes with a failing-to-passing probe and re-audit. |
| **5** | Exploratory Calibration, Anomaly Logging & Freeze Proposal | Experiment runner + read-only anomaly critic | `02d`, code, `runs/exploratory/` | `05_DESIGN_LOG.md`, `05_ANOMALIES.md`, proposed `06_FREEZE.json` | **`G6` (Human Freeze Gate):** Script validates freeze proposal against spec IDs and stamps human `approved_by` + cryptographic `approval_digest`. Agents can never stamp approval. |
| **6** | Seal Commit & Provenance-Locked Production | Deterministic seal & HPC run scripts | Approved `06_FREEZE.json` | Sealed `06_FREEZE.json`, `runs/production/`, manifests | Automated: Seal verifies `HEAD == code_revision`, clean tree, unchanged `approval_digest`, fresh seed bank, and manifest parity; hook blocks unsealed writes to `runs/production/`. |
| **7** | Signature Diff, Proposition Induction & Rival Mechanism Critique | Spec architect + fresh rival-mechanism critic | `02d` `S<n>` table, `05_ANOMALIES`, production outputs | `07_INTERPRETATION.md` | **`G7` (Human Interpretation Gate):** Human adjudicates expected-vs.-observed signature ledger, induced propositions, scope boundaries, anomaly accounting, and discriminating rival-mechanism ablations. |
| **8** | Programmatic Exhibits & Replication Package | Programmatic exhibit & replay pipeline | Verified `study/` & `runs/production/` | Manuscript exhibits & public replication repository | Automated: Zero hand-transcribed numbers; cross-architecture live seed replay + SHA-256 source/exhibit verification (`GlimpseABM.jl` standard). |

---

## 4. Seven Structural Rules That Protect Scientific Integrity

1. **Primary Texts Are Read by Human Scholars, Not Replaced by Summaries:** Stage 1 builds a reproducible corpus and reading packet pointing to specific sections of primary works; Gate `G1` structurally refuses to close until human reflections and original argument extensions (`EXT<n>`) are recorded verbatim.
2. **Expected Signatures Precede Simulation Results:** `02d_MODEL_SPEC.md` assigns explicit IDs to mechanisms (`M<n>`), parameters (`P<n>`—strictly partitioned into `calibration: <named external source>` or `premise: <stated reason>`, with no unattributed tuning knobs), expected signatures (`S<n>`), and ablations (`A<n>`). Stage 7 diffs observed production outputs against written expectations so genuine surprises are detectable rather than rationalized post hoc.
3. **Propositions Follow Analysis, Never Precede Exploration:** In exploratory computational theory-building, Stage 2 records verbal derivations and expected contrasts; formal propositions are induced only at Stage 7 from verified production runs and audited for configurational scope conditions.
4. **Anomalies Are First-Class Artifacts, Not Discarded Log Lines:** Every null result, sign reversal, degeneracy, or regime boundary observed from Stage 5 onward receives a persistent ID (`X<n>`) and disposition (`open`, `explained`, `absorbed into spec amendment`, or `contribution candidate`) in `05_ANOMALIES.md`, feeding directly into interpretation.
5. **The Auditor Receives the Theory—Never the Results:** The cross-family audit evaluates six predefined dimensions in priority order—(i) `mechanism-fidelity` (verifying production code matches the verbal theory brief and cannot manufacture signatures by construction), (ii) `spec-trace` (ensuring zero untagged outcome-affecting logic), (iii) `numerical-rng` (seed isolation, floating-point accumulation, parallel determinism), (iv) `reproducibility` (clean smoke reproduction and manifests), (v) `pseudo-realism` (flagging untheorized hard-coded constants), and (vi) `dead-mechanisms` (ensuring every ablation genuinely removes its mechanism). Initial audits execute two independent runs per dimension to mitigate LLM auditor non-determinism (retaining the union and flagging the intersection); every finding requires a `file:line` citation and a live executable probe, and findings are never deleted from `04_AUDIT_REPORT.md` (only resolved or explicitly disputed in `## Disposition`).
6. **Three-Hand Separation on the Production Freeze (`06_FREEZE.json`):** Production execution requires three distinct keys written at three moments by three separate actors: (a) `proposal` keys (parameters, grid, focal outcomes, contrasts, ablations, seed policy) drafted at Stage 5; (b) `approval` keys (`approved_by`, `approval_note`, cryptographic `approval_digest`) stamped exclusively by the human gate script at `G6`; and (c) `seal` keys (`frozen_at`, full `code_revision` SHA, immutable git `tag`) stamped at Stage 6 only if the repo is clean and the proposal digest is unchanged. A structural hook blocks any write into `runs/production/` without a valid sealed freeze.
7. **Mandatory Rival-Mechanism Critique & Cryptographic Reproducibility:** Stage 7 cannot close until a fresh critic proposes a plausible rival mechanism capable of generating the observed signatures and specifies a discriminating ablation (which is then executed or explicitly scoped). All final exhibits are compiled programmatically from frozen production CSVs and certified via cross-architecture live seed replay and SHA-256 input/output manifests.

---

## 5. Canonical Repository Layout & Version Discipline

To eliminate dated sibling folders and "mixed-commit" ambiguity, each study maintains a single canonical repository with an explicit filesystem state pointer (`STATE.md`), git worktrees for exploratory branches (symlinking `STATE.md` and `study/` to the canonical repository so only one freeze contract exists), immutable annotated git tags across editorial rounds (`v1` → `v2` → `v3`), and clean public replication exports following the `GlimpseABM.jl` verification standard:

```text
<study-slug>/
  STATE.md                  # Single canonical pointer: current stage, closed gates (G0-G7), active worktrees
  README.md                 # Study overview and two-command verification entry point
  study/                    # Numbered handoff artifacts (00 through 07) + raw study/audit/ reports
  literature/               # Reproducible OpenAlex search logs, PRISMA screening CSVs, extractions, PDFs
  model/                    # Simulation source code tagged with [M<n>] and [P<n>] IDs
  test/                     # Unit, invariant, placebo, exact-nesting ablation, and probe tests
  arc/                      # Cluster submission scripts and environment manifests
  runs/
    exploratory/            # Clearly separated non-evidentiary exploration batches (exp-<nn>-<slug>/)
    production/             # Hook-gated evidentiary production runs sealed by 06_FREEZE.json
  analysis/                 # Deterministic reducers, statistical analyzers, and live seed-replay verifiers
  visualization/            # Programmatic figure and table builders (zero manual transcription)
  manuscript/               # Drafts, exhibits, SHA-256 manifests, and revision response dossiers
```

---

## 6. How Editorial Teams and Reviewers Can Use This Protocol

- **Low-Friction Editorial Auditing:** Rather than manually inspecting tens of thousands of lines of code, reviewers can verify a study in three targeted steps: (1) read `02c_THEORY_BRIEF.md`, `02d_MODEL_SPEC.md`, `05_ANOMALIES.md`, and `07_INTERPRETATION.md` to judge theoretical substance and scope conditions; (2) inspect `04_AUDIT_REPORT.md` and `study/audit/` (or commission an independent read-only, results-blind cross-family audit using the six dimensions above); and (3) execute the repository's two-command cryptographic manifest and live cross-architecture seed-replay verifiers against the tagged canonical commit.
- **Separated AI Disclosures:** Journals adopting this framework can require authors to disclose AI assistance separately for *(a) manuscript drafting/editing* and *(b) computational engineering/testing*, pairing code disclosure with executable provenance receipts rather than raw personal chat logs.

### Crosswalk: Prospective Protocol Artifacts → *Into the Flux* (`GlimpseABM.jl`) Equivalents

Because *Into the Flux* preceded the October 2026 `study/` filename scaffold, the table below maps each reviewer-facing artifact in this prospective template directly to its live equivalent in `GlimpseABM.jl` and the Round 3 submission package (canonical commit `82ac982`):

| Prospective Template File | *Into the Flux* (`GlimpseABM.jl` / Submission Package) Equivalent |
|---|---|
| `02c_THEORY_BRIEF.md` | Manuscript Theory section + Round 3 Response Letter (Four-Layer GPS synthesis, Tables R1.1–R1.9) + `docs/supplementary_appendices.docx` |
| `02d_MODEL_SPEC.md` | `docs/glimpse-model-v5.md` *(synced to `82ac982` and audited directly in Audit 3: Mechanism Fidelity)* + `docs/supplementary_appendices.docx` (Appendix A) |
| `05_ANOMALIES.md` | `AUDIT_CORRECTIONS.md` + `audit/COMMIT_HISTORY_NOTES.md` + Round 1→3 Forensic Error & Quantitative Impact Ledger (`.docx`) |
| `07_INTERPRETATION.md` | Manuscript Results & Discussion + `manifests/r3_20261213_v2/{r3_numbers_registry.json, table6_strategic_anticipation.csv, table7_third_order_gps.csv}` |
| `04_AUDIT_REPORT.md` & `study/audit/` | `audit/README.md`, `audit/r3_codex_audit_20261213/`, and `audit/r3_codex_reaudit_20261213/` *(all 5 dimensions, raw prompts, raw reports, 5/5 0-Blocking sign-offs)* |
| Two-Command Cryptographic & Replay Verifiers | Fresh-clone: `python3 scripts/audit_r3_exhibits_and_docx.py --check-manifests` (`93/93` source & `49/49` exhibit SHA-256 digests) and `julia --project=. --threads=auto test/runtests.jl` (`3,080` tests); raw ARC replay: `python3 scripts/verify_r3_seed_replay.py --run-tag flux_r3_20261213_v2 --allow-commit-mismatch` (`88/88 + 4/4` archived in `manifests/r3_20261213_v2/seed_replay_verification.csv`) |
| Upstream-Only Prospective Files (`STATE.md`, `00`, `01a–01f`, `02a–02b`, `03_SPEC_TRACE`, `06_FREEZE.json`) | *Prospective October 2026 extensions distilled from Into the Flux for subsequent studies* (not retroactively created as `study/` files in `GlimpseABM.jl`) |
