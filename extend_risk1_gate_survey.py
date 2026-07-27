"""Overnight extension of run_risk1_gate_survey.py: scans the REMAINING
Phase-0 candidate pool (everything not already covered by the first 300-scene
TransFuser-baseline survey) to accumulate enough in-band scenes to approach
Section 7's 100-150 target, not just estimate the rate from a sample.

CPU-only (no LLM calls) -- meant to run for hours in the background while
harness-based pilot/full-run calls happen concurrently against whatever
in-band tokens are already confirmed. Checkpoints every 25 scenes so partial
progress is always on disk and usable even if this doesn't finish.
"""

import time
from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import _bucket_scores, generate_candidates, score_candidates

MAX_NEAREST_AGENT_M = 50.0
CHECKPOINT_PATH = "/Volumes/T7/navsim/checkpoints/ltf_seed_0.ckpt"
PHASE0_CSV = Path(__file__).parent / "results" / "phase0_scene_survey.csv"
ALREADY_SCANNED_CSV = Path(__file__).parent / "results" / "phase2_risk1_gate_survey_transfuser.csv"
OUT_CSV = Path(__file__).parent / "results" / "phase2_risk1_gate_survey_transfuser_extended.csv"


def main() -> None:
    phase0 = pd.read_csv(PHASE0_CSV)
    near_pool = phase0[
        (phase0["num_agents_in_radius"] >= 1) & (phase0["nearest_agent_distance_m"] <= MAX_NEAREST_AGENT_M)
    ]
    candidate_tokens = set(near_pool["token"].tolist())

    already_scanned = set(pd.read_csv(ALREADY_SCANNED_CSV)["token"].tolist())
    if OUT_CSV.exists():
        already_scanned |= set(pd.read_csv(OUT_CSV)["token"].tolist())
        print(f"Resuming: {len(already_scanned)} tokens already scanned across both CSVs.")

    remaining_tokens = sorted(candidate_tokens - already_scanned)
    print(f"Phase 0 pool: {len(candidate_tokens)} candidates. Remaining to scan: {len(remaining_tokens)}.")

    with hydra.initialize_config_dir(
        config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring",
        version_base=None,
    ):
        cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])

    baseline_agent = TransfuserAgent(config=TransfuserConfig(latent=True), lr=1e-4, checkpoint_path=CHECKPOINT_PATH)
    baseline_agent.initialize()
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        data_path=Path(cfg.navsim_log_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=scene_filter,
        sensor_config=baseline_agent.get_sensor_config(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    traffic_agents_policy = instantiate(cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)

    usable_tokens = [t for t in remaining_tokens if t in scene_loader.tokens and t in metric_cache_loader.tokens]
    print(f"Usable remaining tokens: {len(usable_tokens)}.\n")

    rows = []
    if OUT_CSV.exists():
        rows = pd.read_csv(OUT_CSV).to_dict("records")

    t_start = time.time()
    for i, token in enumerate(usable_tokens):
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            agent_input = scene_loader.get_agent_input_from_token(token)
            candidates = generate_candidates(baseline_agent, agent_input)
            scores = score_candidates(candidates, metric_cache, simulator, scorer, traffic_agents_policy)
            bucket = _bucket_scores(scores)
            rows.append(
                {
                    "token": token,
                    "bucket": bucket,
                    "pdm_score_min": scores["pdm_score"].min(),
                    "pdm_score_max": scores["pdm_score"].max(),
                    "n_collision_fail": int((scores["no_at_fault_collisions"] < 1.0).sum()),
                    "n_ttc_fail": int((scores["time_to_collision_within_bound"] < 1.0).sum()),
                }
            )
        except Exception as e:  # noqa: BLE001
            rows.append({"token": token, "bucket": "error", "error": str(e)})

        if (i + 1) % 25 == 0 or (i + 1) == len(usable_tokens):
            elapsed = time.time() - t_start
            rate = elapsed / (i + 1)
            eta = rate * (len(usable_tokens) - i - 1)
            n_in_band_total = sum(1 for r in rows if r.get("bucket") == "in_band")
            print(
                f"  [{i + 1}/{len(usable_tokens)}] elapsed={elapsed:.0f}s rate={rate:.2f}s/scene eta={eta:.0f}s "
                f"total_in_band_so_far={n_in_band_total}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nDone. Full results written to {OUT_CSV}")


if __name__ == "__main__":
    main()
