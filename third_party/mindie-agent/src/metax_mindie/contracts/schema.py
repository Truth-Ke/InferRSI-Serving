"""Schema name constants. One name/version per cross-module document."""

MODEL_STRUCTURE = "metax-model-structure/1"
PROFILE_STRUCTURE_MAPPING = "metax-profile-structure-mapping/1"
PROFILE_STRUCTURE_MAPPING_REPORT = "metax-profile-structure-mapping-report/1"
PROFILE_COHORT = "metax-profile-cohort/1"
SIM_COHORT_COMPARISON = "metax-sim.cohort-comparison/1"
PROFILE_COMPARISON = "metax-profile-comparison/1"
PROFILE_BINDINGS = "metax-profile-bindings/1"
SIM_CASE = "metax-sim.case/1"
BENCH_ENV = "metax-bench-env/1"
BENCH_OBSERVATION = "metax-bench-observation/2"
OBSERVED_PROFILE = "metax-observed-profile/1"
PROFILE_REPORT = "metax-profile-report/1"
DEBUG_CAPSULE = "metax-debug-capsule/1"
UNMODELED_HINT = "metax-unmodeled-structure-hint/1"

# Debugger reporting documents (shared with agents, not module-private).
DEBUG_TRIAGE_REPORT = "metax-debug-triage-report/1"
DEBUG_TRIAGE_CODE = "metax-debug-triage-code/1"
DEBUG_TRIAGE_TABLE = "metax-debug-triage-table/1"
DEBUG_GRAPH = "metax-debug-graph/1"
DEBUG_GRAPH_GUARD = "metax-debug-graph-guard/1"

ALL = [
    MODEL_STRUCTURE,
    PROFILE_STRUCTURE_MAPPING,
    PROFILE_STRUCTURE_MAPPING_REPORT,
    PROFILE_COHORT,
    SIM_COHORT_COMPARISON,
    PROFILE_COMPARISON,
    PROFILE_BINDINGS,
    SIM_CASE,
    BENCH_ENV,
    BENCH_OBSERVATION,
    OBSERVED_PROFILE,
    PROFILE_REPORT,
    DEBUG_CAPSULE,
    UNMODELED_HINT,
    DEBUG_TRIAGE_REPORT,
    DEBUG_TRIAGE_CODE,
    DEBUG_TRIAGE_TABLE,
    DEBUG_GRAPH,
    DEBUG_GRAPH_GUARD,
]
