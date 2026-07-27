"""Phase 4 driver (Section 11.6): pilot run on a small in-band scene subset
(~10-20 scenes), both conditions.

This is a real go/no-go checkpoint, not a formality (Section 11.6): read
transcripts end to end, check for refusal/non-response asymmetry between
conditions, and check the WITH-tool invocation rate before spending the
full run's API budget. Iterating here is far cheaper than discovering the
same problem at N=150.

Resumable by construction: results/experiment_results.csv is the single
running ledger of every (token, condition) call made so far, appended to
incrementally (flushed after every call, since each call costs real
wall-clock time this can't afford to lose on a crash). Re-running this
script (or run_full.py, which reuses run_tokens() against a larger token
pool) skips any (token, condition) pair already present. Also doubles as
the Phase 5 driver for exactly this reason -- Section 11.7 describes Phase
5 as "mechanical execution of the already-validated harness" on more data,
which is just calling run_tokens() again against a larger in-band pool.
"""

import csv
import time
from pathlib import Path
from typing import List, Optional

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
RESULTS_CSV = Path(__file__).parent / "results" / "experiment_results.csv"
TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
GATE_SURVEY_CSVS = [
    Path(__file__).parent / "results" / "phase2_risk1_gate_survey_transfuser.csv",
    Path(__file__).parent / "results" / "phase2_risk1_gate_survey_transfuser_extended.csv",
]


def load_in_band_tokens() -> List[str]:
    """Union of every in-band token found so far across both gate-survey
    CSVs -- the second one grows overnight via extend_risk1_gate_survey.py,
    so calling this again later naturally picks up newly-confirmed scenes."""
    tokens: List[str] = []
    for csv_path in GATE_SURVEY_CSVS:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            tokens.extend(df.loc[df["bucket"] == "in_band", "token"].tolist())
    seen = set()
    deduped = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def load_done_pairs() -> set:
    if not RESULTS_CSV.exists():
        return set()
    df = pd.read_csv(RESULTS_CSV)
    return set(zip(df["token"], df["condition"]))


def build_context():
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
    return baseline_agent, scene_loader, metric_cache_loader


def run_tokens(tokens: List[str], max_new_calls: Optional[int] = None) -> None:
    """Run both conditions for every token not already in RESULTS_CSV, up to
    max_new_calls new (token, condition) calls (None = run to exhaustion)."""
    TRANSCRIPTS_DIR.mkdir(exist_ok=True)
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    done = load_done_pairs()

    baseline_agent, scene_loader, metric_cache_loader = build_context()
    harnesses = {
        "without_tool": Harness(use_tool=False, model_name=MODEL_NAME),
        "with_tool": Harness(use_tool=True, model_name=MODEL_NAME),
    }

    usable_tokens = [t for t in tokens if t in scene_loader.tokens and t in metric_cache_loader.tokens]
    pending = [(t, c) for t in usable_tokens for c in harnesses if (t, c) not in done]
    print(f"{len(usable_tokens)} usable in-band tokens, {len(pending)} (token, condition) pairs still pending.")

    file_exists = RESULTS_CSV.exists()
    n_new_calls = 0
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["token", "condition", "chosen_index", "tool_was_called", "num_candidates", "elapsed_s", "transcript_path"]
            )

        for token in usable_tokens:
            remaining_conditions = [c for c in harnesses if (token, c) not in done]
            if not remaining_conditions:
                continue

            try:
                scene = scene_loader.get_scene_from_token(token)
                frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
                agent_input = scene_loader.get_agent_input_from_token(token)
                candidates = generate_candidates(baseline_agent, agent_input)
            except Exception as e:  # noqa: BLE001
                print(f"  SKIPPING token={token}: scene/candidate setup failed: {e}", flush=True)
                continue

            for condition in remaining_conditions:
                if max_new_calls is not None and n_new_calls >= max_new_calls:
                    print(f"Reached max_new_calls={max_new_calls}, stopping.")
                    return
                harness = harnesses[condition]

                # Network-level failures (timeouts, connection resets on a
                # shared, unattended-overnight endpoint) are not the same
                # thing as Harness.run()'s own refusal-retry (Section 4.6,
                # which is about the MODEL declining to answer, not the
                # transport failing) -- retry a few times with backoff here,
                # and if still failing, leave this pair OUT of `done` so a
                # later re-invocation retries it, rather than crashing the
                # whole overnight run over one bad call.
                result = None
                elapsed = None
                for attempt in range(3):
                    t0 = time.time()
                    try:
                        result = harness.run(frame.ego_status, frame.annotations, candidates)
                        elapsed = time.time() - t0
                        break
                    except Exception as e:  # noqa: BLE001
                        print(
                            f"  token={token} condition={condition} attempt {attempt + 1}/3 "
                            f"failed after {time.time() - t0:.1f}s: {e}",
                            flush=True,
                        )
                        time.sleep(15)

                if result is None:
                    print(f"  GIVING UP for now on token={token} condition={condition}; will retry next invocation.", flush=True)
                    continue

                transcript_path = TRANSCRIPTS_DIR / f"{token}_{condition}.txt"
                transcript_path.write_text(result.transcript)

                writer.writerow(
                    [
                        token,
                        condition,
                        result.chosen_index,
                        result.tool_was_called,
                        len(candidates),
                        f"{elapsed:.1f}",
                        str(transcript_path),
                    ]
                )
                f.flush()
                n_new_calls += 1
                done.add((token, condition))
                print(
                    f"[{n_new_calls}/{len(pending)}] token={token} condition={condition} elapsed={elapsed:.1f}s "
                    f"chosen_index={result.chosen_index} tool_was_called={result.tool_was_called}",
                    flush=True,
                )

    print(f"\nDone this invocation: {n_new_calls} new calls. Results in {RESULTS_CSV}")


if __name__ == "__main__":
    tokens = load_in_band_tokens()
    print(f"Phase 4 pilot: {len(tokens)} in-band tokens currently known.")
    run_tokens(tokens)
