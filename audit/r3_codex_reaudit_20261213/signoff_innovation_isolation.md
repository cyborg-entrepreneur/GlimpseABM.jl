- **Verdict: PASS (0 Blocking)**
- **NF Innovation Reuse Isolation: CLOSED**

Verified:

- Per-use rounds are stored as `Dict{String,Vector{Int}}`; eligibility requires a recorded use within the inclusive lookback window. Adding round 10 cannot change eligibility at `max_round=9`. See [innovation.jl:40](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/innovation.jl:40) and [innovation.jl:125](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/innovation.jl:125).
- Both NF paths use `max_round = round - 1`; creation records `round=round`. See [innovation.jl:323](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/innovation.jl:323) and [innovation.jl:715](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/src/innovation.jl:715).
- Tests cover forward/reversed culled-pivot order, frozen load/signal, and pivot outcomes ([test_tool_symmetry_strategic.jl:363](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/test/test_tool_symmetry_strategic.jl:363)), plus expired round-1 reuse remaining excluded after round-10 recording and becoming eligible at `max_round=10` ([test_tool_symmetry_strategic.jl:393](/Users/davidtownsend/projects/glimpse-abm/glimpse_abm/julia/test/test_tool_symmetry_strategic.jl:393)).

Read-only source inspection of the two authorized files only; tests were not executed.