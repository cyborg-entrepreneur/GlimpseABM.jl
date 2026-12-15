**Verdict: FAIL (4 Blocking)**

The two targeted snapshot defects are closed on the production `step!` path. However, four other channels violate NF’s zero-same-round-peeking requirement. The documented SB sequencing behavior is excluded from this verdict.

Inspection remained within `src/`, `scripts/`, and `test/`. No excluded outputs or `.docx` files were read, and no repository files were changed.

**Verification of prior Blocking items**

| Item | Status | Evidence |
|---|---|---|
| DCAW reads same-round rival commitments | **CLOSED — production path** | Before decisions, `step!` snapshots every market opportunity whenever tool symmetry **or DCAW** is active: [simulation.jl:817–823](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/simulation.jl:817). Both utility and ranking use `TS_ROUND_START_LOAD`: [agents.jl:3571–3583](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:3571), [agents.jl:4509–4521](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4509). Matched probes confirmed unchanged utility and ranking scores across all four tiers after changing live invested capital. |
| Strategic private-reach forecasts read mutable investment, competition, or impact | **CLOSED — production path** | `TS_ROUND_START_SIGNAL` stores the complete signal before decisions: [simulation.jl:819–822](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/simulation.jl:819). `ts_private_reach` preferentially reads that scalar: [agents.jl:4141–4146](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4141). The signal incorporates all three mutable fields: [market.jl:795–805](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/market.jl:795). Simultaneously mutating all three left reach unchanged across all four tiers. |

These closures concern the specific snapshot consumers. They do **not** establish immunity of the complete decision pipeline. Missing-snapshot fallbacks also remain permissive, as noted below.

**New Blocking findings**

1. **B1 — NF private discovery still observes earlier same-round commitments.**

   NF interleaves each agent’s discovery and completed action: [simulation.jl:941–976](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/simulation.jl:941). Investment immediately increases live `total_invested`: [agents.jl:1226–1228](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:1226). The next agent’s discovery calls `opportunity_discovery_probability`, which reads the **live** signal rather than `TS_ROUND_START_SIGNAL`: [market.jl:1608–1613](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/market.jl:1608), [market.jl:850–853](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/market.jl:850).

   **Failure mechanism:** Earlier commitments change later agents’ private candidate sets, which feed strategic forecasts and action choices—even though `ts_private_reach` itself is frozen.

   **Reproduction:** With the load snapshot fixed at zero, changing only live investment from 0 to 20 million raised discovery probability from **0.199159 to 0.247072**. Using the same discovery RNG seed, **104**, the hidden opportunity was absent before and present afterward.

2. **B2 — NF pivot decisions read live focal load.**

   Pivot review runs inside each agent’s decision before utility calculation: [agents.jl:4654–4662](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4654). Its focal crowding calculation directly reads `opp.total_invested`: [agents.jl:2293–2302](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:2293). A pivot immediately releases that capital: [agents.jl:2340–2343](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:2340).

   **Failure mechanism:** Earlier agents’ commitments or liquidations can trigger or suppress a later agent’s pivot within the same NF round, changing its capital and subsequent action choice.

   **Reproduction:** Holding the snapshot at **100,000**, changing live load from 100,000 to 20 million changed **0 pivots → 1 pivot**, recovering **55,555.56**.

   The pivot’s historical reference also embeds execution order: entry saturation is calculated from live capital after commitment and stored for future review: [agents.jl:1233–1236](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:1233), [agents.jl:1284](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:1284).

3. **B3 — Perception bypasses the snapshots and changes strategic participation utility.**

   `make_decision!` passes live opportunity objects into perception: [agents.jl:4626–4648](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4626). The perception signal independently reads live `total_invested`: [uncertainty.jl:1919–1927](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:1919). That signal affects perceived information quality and actor ignorance: [uncertainty.jl:1999–2017](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:1999), [uncertainty.jl:2241–2254](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:2241). Investment utility consumes this perception: [agents.jl:3628–3650](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:3628).

   **Failure mechanism:** Even with an unchanged visible set and protected DCAW/forecast inputs, earlier commitments change a later agent’s confidence and invest-versus-other utility.

   **Reproduction:** Changing only live investment reduced perceived ignorance from **0.410750 to 0.341180** and increased investment utility from **0.136457 to 0.141538**, with snapshots held constant.

4. **B4 — Same-round pivot outcomes immediately enter other agents’ competitive-recursion perceptions.**

   Pivot execution records forecast disconfirmation into the shared uncertainty environment: [agents.jl:2374–2383](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:2374), [agents.jl:2149–2164](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:2149). Recording invalidates the statistics cache: [uncertainty.jl:641–659](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:641). Subsequent perception calls recompute statistics without excluding current-round events and use them in recursion: [uncertainty.jl:557–569](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:557), [uncertainty.jl:2751–2757](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:2751), [uncertainty.jl:2781–2782](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/uncertainty.jl:2781).

   **Failure mechanism:** Later NF agents observe evidence generated by an earlier agent’s same-round liquidation. This remains possible even after freezing opportunity load.

   **Reproduction:** With the observing peer and its visible opportunities held constant, one rival pivot changed shared excess disconfirmation **0 → 1** and the peer’s recursion perception **0.102231 → 0.182231**.

**Should Fix findings**

- **S1 — Missing snapshots silently fall back to live state.** DCAW and strategic load use live-capital defaults; private reach’s fallback freezes, at most, investment while retaining live competition and impact: [agents.jl:3576](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:3576), [agents.jl:4514](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4514), [agents.jl:4255](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4255), [agents.jl:4143–4145](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/agents.jl:4143). Removing only the signal snapshot allowed reach to change **0.518758 → 0.613720**. This is nonblocking for the inspected production snapshot wiring, but weakens enforcement of the invariant.

- **S2 — Regression tests do not establish full NF invariance.** The DCAW regression checks a post-mutation ranking and that the *pre-mutation* utility is finite; it never compares utilities before and after: [test_tool_symmetry_strategic.jl:262–269](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/test/test_tool_symmetry_strategic.jl:262). The production integration checks counts and forecast logging, rather than same-round information isolation: [test_tool_symmetry_strategic.jl:225–241](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/test/test_tool_symmetry_strategic.jl:225).

**Validation and limits**

- **64 existing assertions passed**, plus **12 independent snapshot assertions** across four tiers. All four Blocking mechanisms were reproduced with matched in-memory probes.
- Source inspection confirmed all **33 conditions** consistently map NF/SB to their intended follow settings. Symmetric strategic cells include all four tiers; asymmetric diagnostics are explicitly labeled.
- Julia checks used the model source with only the I/O include omitted in memory. Normal package loading required a sandbox-prohibited temporary file, and escalation failed. This was not a full production-suite run, and no claim is made about the leaks’ aggregate empirical magnitude.