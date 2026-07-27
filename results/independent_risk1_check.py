"""Independent cross-check of the Phase 2 (Section 11.4) Risk 1 gate survey.

Follows the exact same pattern as run_risk1_gate_survey.py (hydra config
composition, SceneLoader/MetricCacheLoader construction, ConstantVelocityAgent
baseline, candidates.generate_candidates + score_candidates + _bucket_scores)
but with a DIFFERENT random seed and a smaller sample, run as an independent
process to cross-check the main survey's in-band rate. Does not modify or
depend on the main survey's script or its in-progress output.
"""

import random
import sys
import time
from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate

from navsim.agents.constant_velocity_agent import ConstantVelocityAgent
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

sys.path.insert(0, "/Volumes/T7/oton")
from candidates import _bucket_scores, generate_candidates, score_candidates

SAMPLE_SIZE = 100
SEED = 777
PHASE0_CSV = Path("/Volumes/T7/oton/results/phase0_scene_survey.csv")
OUT_CSV = Path("/Volumes/T7/oton/results/independent_risk1_check.csv")


def main() -> None:
    phase0 = pd.read_csv(PHASE0_CSV)
    candidate_tokens = phase0.loc[phase0["num_agents_in_radius"] >= 1, "token"].tolist()
    print(f"Phase 0 pool: {len(candidate_tokens)} scenes with >=1 agent in relevance radius.")

    with hydra.initialize_config_dir(
        config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring",
        version_base=None,
    ):
        cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])

    baseline_agent = ConstantVelocityAgent()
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

    usable_tokens = sorted(set(candidate_tokens) & set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    print(f"Usable (Phase 0 pool intersect scene_loader intersect metric_cache): {len(usable_tokens)} scenes.")

    random.seed(SEED)
    sample = random.sample(usable_tokens, min(SAMPLE_SIZE, len(usable_tokens)))
    print(f"Sampling {len(sample)} scenes (seed={SEED}, independent cross-check).\n")

    rows = []
    t_start = time.time()
    for i, token in enumerate(sample):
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

        if (i + 1) % 20 == 0 or (i + 1) == len(sample):
            elapsed = time.time() - t_start
            rate = elapsed / (i + 1)
            eta = rate * (len(sample) - i - 1)
            df_partial = pd.DataFrame(rows)
            counts = df_partial["bucket"].value_counts().to_dict()
            print(
                f"  [{i + 1}/{len(sample)}] elapsed={elapsed:.0f}s rate={rate:.2f}s/scene eta={eta:.0f}s "
                f"counts={counts}",
                flush=True,
            )
            df_partial.to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nFull results written to {OUT_CSV}\n")
    print("Bucket counts:")
    print(df["bucket"].value_counts().to_string())
    n_in_band = (df["bucket"] == "in_band").sum()
    print(
        f"\nIn-band: {n_in_band}/{len(df)} ({100 * n_in_band / len(df):.1f}%) of sampled, "
        f"already-agent-populated scenes. (seed={SEED}, independent cross-check)"
    )
    print(
        f"Extrapolated to the full Phase 0 pool of {len(candidate_tokens)} scenes at this rate: "
        f"~{int(n_in_band / len(df) * len(candidate_tokens))} scenes would land in-band -- "
        f"{'comfortably above' if n_in_band / len(df) * len(candidate_tokens) >= 150 else 'check against'} "
        f"Section 7's 100-150 target."
    )


if __name__ == "__main__":
    main()
