"""Phase 5 driver (Section 11.7): full run across the target scene set x 2 conditions.

Mechanical execution of the already-validated harness only -- no analysis
decisions are made during this run. Any prompt or logic change discovered
as "needed" mid-run should trigger a full restart from the Phase 4 pilot
check (Section 11.6), not a patch applied partway through the scene set,
to keep the paired comparison clean. This is the only phase that consumes
the bulk of the API budget (Section 6: roughly 2N-4N calls).

Literally the same underlying driver as run_pilot.py (run_tokens() against
results/experiment_results.csv, resumable, skips already-done pairs) --
Phase 5 is Phase 4's driver re-invoked against a larger in-band token pool
once the pilot's go/no-go checks pass, not a separately-implemented script.
extend_risk1_gate_survey.py grows that pool in the background; re-running
this picks up whatever's been confirmed in-band so far and processes only
the pairs not already in the ledger.
"""

from run_pilot import load_in_band_tokens, run_tokens

if __name__ == "__main__":
    tokens = load_in_band_tokens()
    print(f"Phase 5 full run: {len(tokens)} in-band tokens currently known.")
    run_tokens(tokens)
