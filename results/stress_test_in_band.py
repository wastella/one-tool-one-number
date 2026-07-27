"""Ad-hoc stress test (NOT part of the pipeline, do not import from this file):

Runs the harness in both conditions (use_tool=True/False) over the ~16
"in_band" tokens from the Phase 2 Risk-1 gate survey
(results/phase2_risk1_gate_survey_transfuser.csv), using TransfuserAgent as
the baseline_agent (same as run_risk1_gate_survey.py) so the candidate set
scored here is the SAME candidate set that earned each token its in_band
label. This is a pre-pilot smoke/stress test at a larger, harder-scene
sample than smoke_test_harness.py's 3 CV-baseline scenes -- looking for
crashes, non-responses, tool-leakage bugs, and latency data, not for any
particular result.
"""

import json
import sys
import time
import traceback
from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import generate_candidates
from harness import Harness

MODEL_NAME = "deepseek-v4-flash"
CHECKPOINT_PATH = "/Volumes/T7/navsim/checkpoints/ltf_seed_0.ckpt"
IN_CSV = Path(__file__).parent / "phase2_risk1_gate_survey_transfuser.csv"
OUT_CSV = Path(__file__).parent / "stress_test_in_band_results.csv"
OUT_LOG = Path(__file__).parent / "stress_test_in_band_transcripts.log"


def main() -> None:
    df = pd.read_csv(IN_CSV)
    in_band = df[df["bucket"] == "in_band"]
    tokens = in_band["token"].tolist()
    print(f"Loaded {len(tokens)} in_band tokens from {IN_CSV}")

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

    usable = sorted(set(tokens) & set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    missing = sorted(set(tokens) - set(usable))
    if missing:
        print(f"WARNING: {len(missing)} in_band tokens NOT found in scene_loader/metric_cache: {missing}")
    print(f"Running stress test on {len(usable)} usable in_band tokens x 2 conditions = {2 * len(usable)} calls.\n")

    with_harness = Harness(use_tool=True, model_name=MODEL_NAME)
    without_harness = Harness(use_tool=False, model_name=MODEL_NAME)

    rows = []
    log_lines = []
    t_all_start = time.time()

    for i, token in enumerate(usable):
        try:
            scene = scene_loader.get_scene_from_token(token)
            current_frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
            agent_input = scene_loader.get_agent_input_from_token(token)
            candidates = generate_candidates(baseline_agent, agent_input)
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            print(f"[{i+1}/{len(usable)}] {token} SCENE-SETUP EXCEPTION: {e}")
            rows.append(
                {
                    "token": token,
                    "condition": "setup",
                    "elapsed_s": None,
                    "chosen_index": None,
                    "tool_was_called": None,
                    "num_candidates": None,
                    "error": str(e),
                }
            )
            log_lines.append(f"===== {token} SETUP EXCEPTION =====\n{tb}\n")
            continue

        num_candidates = len(candidates)

        for label, harness in [("WITHOUT", without_harness), ("WITH", with_harness)]:
            t0 = time.time()
            try:
                result = harness.run(current_frame.ego_status, current_frame.annotations, candidates)
                elapsed = time.time() - t0
                ok_range = result.chosen_index is None or (0 <= result.chosen_index < num_candidates)
                print(
                    f"[{i+1}/{len(usable)}] token={token} cond={label:8s} elapsed={elapsed:6.1f}s "
                    f"chosen_index={result.chosen_index} tool_was_called={result.tool_was_called} "
                    f"num_candidates={num_candidates} range_ok={ok_range}",
                    flush=True,
                )
                if label == "WITHOUT" and result.tool_was_called:
                    print(f"  *** BUG: tool_was_called=True in WITHOUT condition for token {token} ***")
                if not ok_range:
                    print(f"  *** BUG: chosen_index {result.chosen_index} out of range [0,{num_candidates}) ***")
                rows.append(
                    {
                        "token": token,
                        "condition": label,
                        "elapsed_s": elapsed,
                        "chosen_index": result.chosen_index,
                        "tool_was_called": result.tool_was_called,
                        "num_candidates": num_candidates,
                        "error": None,
                    }
                )
                log_lines.append(f"===== {token} {label} (elapsed={elapsed:.1f}s) =====\n{result.transcript}\n")
            except Exception as e:  # noqa: BLE001
                elapsed = time.time() - t0
                tb = traceback.format_exc()
                print(f"[{i+1}/{len(usable)}] token={token} cond={label:8s} EXCEPTION after {elapsed:.1f}s: {e}")
                rows.append(
                    {
                        "token": token,
                        "condition": label,
                        "elapsed_s": elapsed,
                        "chosen_index": None,
                        "tool_was_called": None,
                        "num_candidates": num_candidates,
                        "error": str(e),
                    }
                )
                log_lines.append(f"===== {token} {label} EXCEPTION after {elapsed:.1f}s =====\n{tb}\n")

            # Persist incrementally so partial results survive an early stop.
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            OUT_LOG.write_text("\n".join(log_lines))

    total_elapsed = time.time() - t_all_start
    print(f"\nDone. Total wall clock: {total_elapsed:.0f}s over {len(rows)} calls.")
    print(f"Results CSV: {OUT_CSV}")
    print(f"Transcripts: {OUT_LOG}")


if __name__ == "__main__":
    main()
