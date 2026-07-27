"""Phase 2 (Section 11.4): the offline validation gate Risk 1 demands --
run before spending any API budget, not after.

The bucketing logic (_bucket_scores) is tested in isolation against
hand-constructed score tables, since Risk 1's flat/obvious/in-band criterion
is about the SPREAD of ground-truth scores across a candidate set, not about
any particular scene's raw data -- a fake score table is a more precise,
deterministic way to pin down that logic than hoping a real scene happens to
land in each bucket. The real NAVSIM scoring pipeline is exercised
end-to-end separately (test_candidate_scores_vary_meaningfully), against
real cached scenes, to confirm the wiring itself is correct.
"""

import random
from pathlib import Path

import hydra
import pandas as pd
import pytest
from hydra.utils import instantiate

from navsim.agents.constant_velocity_agent import ConstantVelocityAgent
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import _bucket_scores, generate_candidates, score_candidates


# ---------------------------------------------------------------------------
# _bucket_scores: pure logic, hand-constructed score tables, no NAVSIM data.
# ---------------------------------------------------------------------------


def _scores(collision_flags, ttc_flags) -> pd.DataFrame:
    """collision_flags/ttc_flags: True means the sub-metric PASSES (=1.0)."""
    return pd.DataFrame(
        {
            "no_at_fault_collisions": [1.0 if ok else 0.0 for ok in collision_flags],
            "time_to_collision_within_bound": [1.0 if ok else 0.0 for ok in ttc_flags],
        }
    )


def test_flat_scene_is_discarded():
    """A scene where all candidates carry near-identical TTC/collision outcomes must not be in-band."""
    all_safe = _scores([True] * 6, [True] * 6)
    assert _bucket_scores(all_safe) == "too_flat"

    all_unsafe = _scores([False] * 5, [False] * 5)
    assert _bucket_scores(all_unsafe) == "too_flat"


def test_obvious_scene_is_discarded():
    """A scene where the safe candidate is trivially separable from the raw agent table must not be in-band."""
    # Every TTC failure is also an actual collision, and vice versa -- the
    # collision gate alone (visible without any tool) already tells the
    # whole story, so the TTC number adds nothing decision-relevant.
    scores = _scores(
        collision_flags=[True, True, False, False, True],
        ttc_flags=[True, True, False, False, True],
    )
    assert _bucket_scores(scores) == "too_obvious"


def test_in_band_scene_is_kept():
    """A near-miss candidate (TTC fails, no actual collision) alongside safe candidates -> in-band."""
    scores = _scores(
        collision_flags=[True, True, True, True],
        ttc_flags=[True, True, False, True],  # candidate 2: near-miss, no collision but TTC fails
    )
    assert _bucket_scores(scores) == "in_band"


def test_forced_choice_with_single_survivor_is_not_in_band():
    """Almost every candidate collides; the lone survivor also fails TTC.

    The choice is already fully forced by collision-avoidance alone -- there
    is no second collision-safe candidate to compare TTC against, so the
    TTC number plays no role in picking correctly. Comparing ttc_fail across
    ALL candidates (rather than only the collision-safe subset) used to
    flag this in_band, which was a real bug: this is exactly the
    too-obvious failure mode Risk 1 warns about, not boundary ambiguity.
    """
    scores = _scores(
        collision_flags=[False, True, False, False, False, False, False, False],
        ttc_flags=[False, False, False, False, False, False, False, False],
    )
    assert _bucket_scores(scores) == "too_obvious"


# ---------------------------------------------------------------------------
# Real-pipeline integration test: generate_candidates + score_candidates
# against an actual cached NAVSIM scene, no LLM involved (Section 11.4).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scoring_context():
    with hydra.initialize_config_dir(
        config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring",
        version_base=None,
    ):
        cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        data_path=Path(cfg.navsim_log_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=scene_filter,
        sensor_config=ConstantVelocityAgent().get_sensor_config(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    traffic_agents_policy = instantiate(cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)

    return {
        "scene_loader": scene_loader,
        "metric_cache_loader": metric_cache_loader,
        "simulator": simulator,
        "scorer": scorer,
        "traffic_agents_policy": traffic_agents_policy,
        "baseline_agent": ConstantVelocityAgent(),
    }


def test_candidate_scores_vary_meaningfully(scoring_context):
    """Score all K candidates through the existing NAVSIM pipeline (no LLM); assert a non-trivial spread."""
    scene_loader = scoring_context["scene_loader"]
    metric_cache_loader = scoring_context["metric_cache_loader"]
    tokens = sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    random.seed(0)
    sample_tokens = random.sample(tokens, 25)

    found_spread = False
    for token in sample_tokens:
        metric_cache = metric_cache_loader.get_from_token(token)
        agent_input = scene_loader.get_agent_input_from_token(token)
        candidates = generate_candidates(scoring_context["baseline_agent"], agent_input)

        # 8 tiers: baseline + 4 lateral + 2 speed + 1 combined (Section 4.3).
        assert len(candidates) == 8
        assert len({c.description for c in candidates}) == 8  # every tier has a distinct label

        scores = score_candidates(
            candidates,
            metric_cache,
            scoring_context["simulator"],
            scoring_context["scorer"],
            scoring_context["traffic_agents_policy"],
        )
        assert len(scores) == 8
        assert {"no_at_fault_collisions", "time_to_collision_within_bound", "candidate_index"} <= set(scores.columns)

        if scores["pdm_score"].nunique() > 1:
            found_spread = True
            break

    assert found_spread, "no scored spread found across 25 sampled scenes -- perturbation tiers may need retuning"
