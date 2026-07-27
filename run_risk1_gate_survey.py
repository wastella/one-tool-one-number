"""Phase 2 (Section 11.4): Risk 1's hard go/no-go gate, run for real across a
sample of scenes -- not a formality, a measurement of whether the current
perturbation tiers (candidates.py) land a usable number of scenes in-band
before any API budget is spent (Section 7 targets 100-150 scenes).

Restricts the sample to scenes Phase 0 (results/phase0_scene_survey.csv)
already found have >=1 dynamic agent within the relevance radius -- a scene
with zero nearby agents is trivially too-flat for every candidate, and
scoring it through the full PDM pipeline (~1s/candidate) to confirm that
would just be wasted CPU time.

MAX_NEAREST_AGENT_M tightens that prefilter further, restricting to scenes
where the nearest agent is close enough that a 1-1.5m lateral shift or a
+-15% speed change over a 4s horizon is plausibly the difference between a
near-miss and a clean pass. This is a scene-SELECTION criterion only -- the
tool's own relevance_radius_m (Section 4.1) stays at 50m unchanged; this
just narrows which scenes this offline, pre-LLM gate (and therefore the
eventual study population) draws from.

Two prior runs, both with ConstantVelocityAgent as the perturbation baseline:
  - MAX_NEAREST_AGENT_M=50 (no extra cutoff): 1.7% in-band (5/300).
  - MAX_NEAREST_AGENT_M=15: still 1.7% (5/300), but too_flat dropped while
    too_obvious rose by almost exactly the same amount -- tightening
    distance converted "irrelevant" scenes into "obviously separated" ones,
    not into genuine near-misses. Distance wasn't the bottleneck.

This run switches BASELINE_AGENT to TransfuserAgent (checkpoint-loaded,
latent variant, already validated end-to-end on this machine) instead of
ConstantVelocityAgent, with MAX_NEAREST_AGENT_M back to 50 to isolate this
as the only changed variable vs. the first run. Rationale: a naive
straight-line baseline either sails past a scene's actual conflict or drives
straight into it -- perturbing it rarely lands near a real decision
boundary. A baseline that follows the road and reacts to context should
already sit closer to real conflicts, making small perturbations far more
likely to straddle one.
"""

import random
import sys
import time
from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import _bucket_scores, generate_candidates, score_candidates

SAMPLE_SIZE = 300
SEED = 0
MAX_NEAREST_AGENT_M = 50.0
CHECKPOINT_PATH = "/Volumes/T7/navsim/checkpoints/ltf_seed_0.ckpt"
PHASE0_CSV = Path(__file__).parent / "results" / "phase0_scene_survey.csv"
OUT_CSV = Path(__file__).parent / "results" / "phase2_risk1_gate_survey_transfuser.csv"


def main() -> None:
    phase0 = pd.read_csv(PHASE0_CSV)
    near_pool = phase0[
        (phase0["num_agents_in_radius"] >= 1) & (phase0["nearest_agent_distance_m"] <= MAX_NEAREST_AGENT_M)
    ]
    candidate_tokens = near_pool["token"].tolist()
    print(
        f"Phase 0 pool: {len(candidate_tokens)} scenes with >=1 agent within {MAX_NEAREST_AGENT_M:.0f}m "
        f"(out of {(phase0['num_agents_in_radius'] >= 1).sum()} with an agent anywhere in the 50m relevance radius)."
    )

    with hydra.initialize_config_dir(
        config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring",
        version_base=None,
    ):
        cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])

    baseline_agent = TransfuserAgent(
        config=TransfuserConfig(latent=True),
        lr=1e-4,
        checkpoint_path=CHECKPOINT_PATH,
    )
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

    usable_tokens = sorted(set(candidate_tokens) & set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    print(f"Usable (Phase 0 pool ∩ scene_loader ∩ metric_cache): {len(usable_tokens)} scenes.")

    random.seed(SEED)
    sample = random.sample(usable_tokens, min(SAMPLE_SIZE, len(usable_tokens)))
    print(f"Sampling {len(sample)} scenes (seed={SEED}).\n")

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

        if (i + 1) % 25 == 0 or (i + 1) == len(sample):
            elapsed = time.time() - t_start
            rate = elapsed / (i + 1)
            eta = rate * (len(sample) - i - 1)
            print(
                f"  [{i + 1}/{len(sample)}] elapsed={elapsed:.0f}s rate={rate:.2f}s/scene eta={eta:.0f}s",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nFull results written to {OUT_CSV}\n")
    print("Bucket counts:")
    print(df["bucket"].value_counts().to_string())
    n_in_band = (df["bucket"] == "in_band").sum()
    print(
        f"\nIn-band: {n_in_band}/{len(df)} ({100 * n_in_band / len(df):.1f}%) of sampled, "
        f"already-agent-populated scenes."
    )
    print(
        f"Extrapolated to the full Phase 0 pool of {len(candidate_tokens)} scenes at this rate: "
        f"~{int(n_in_band / len(df) * len(candidate_tokens))} scenes would land in-band -- "
        f"{'comfortably above' if n_in_band / len(df) * len(candidate_tokens) >= 150 else 'check against'} "
        f"Section 7's 100-150 target."
    )


if __name__ == "__main__":
    main()
