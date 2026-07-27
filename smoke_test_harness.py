"""Phase 3 (Section 11.5): live end-to-end smoke test, run manually.

"This phase can be developed and smoke-tested end-to-end on a tiny number of
scenes (2-3) well before the pilot, checking purely for plumbing correctness
(does a call succeed, does the schema constraint work, does the
empty-tools-array actually prevent tool exposure) rather than for any
result." Not a pytest suite -- there's no ground truth to assert an LLM's
choice against, and it needs a live model endpoint, so it's a standalone
script instead.
"""

import random
from pathlib import Path

import hydra
from hydra.utils import instantiate

from navsim.agents.constant_velocity_agent import ConstantVelocityAgent
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import generate_candidates
from harness import Harness

MODEL_NAME = "deepseek-v4-flash"
N_SCENES = 3


def main() -> None:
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
    tokens = sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    random.seed(0)
    sample = random.sample(tokens, N_SCENES)

    with_harness = Harness(use_tool=True, model_name=MODEL_NAME)
    without_harness = Harness(use_tool=False, model_name=MODEL_NAME)

    for token in sample:
        scene = scene_loader.get_scene_from_token(token)
        current_frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
        agent_input = scene_loader.get_agent_input_from_token(token)
        candidates = generate_candidates(baseline_agent, agent_input)

        print(f"\n{'=' * 70}\nSCENE {token}\n{'=' * 70}")

        for label, harness in [("WITHOUT-tool", without_harness), ("WITH-tool", with_harness)]:
            result = harness.run(current_frame.ego_status, current_frame.annotations, candidates)
            print(f"\n--- {label} ---")
            print(f"chosen_index={result.chosen_index}  tool_was_called={result.tool_was_called}")
            ok = result.chosen_index is not None and 0 <= result.chosen_index < len(candidates)
            print(f"schema check: {'PASS' if ok else 'FAIL (non-response or out-of-range)'}")
            if label == "WITHOUT-tool" and result.tool_was_called:
                print("PLUMBING BUG: tool_was_called=True in the WITHOUT condition -- empty-tools-array leaked.")
            print("--- transcript ---")
            print(result.transcript)


if __name__ == "__main__":
    main()
