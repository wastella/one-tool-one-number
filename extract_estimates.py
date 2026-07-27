"""Transcript-mining analysis: does the model's own self-derived nearest-agent
distance/TTC (stated in its WITHOUT-tool reasoning) actually track the
ground-truth value tool.nearest_agent_ttc() would have given it?

Motivated by the primary result showing no measurable effect of tool access
on trajectory choice despite ~97% tool adoption when offered: this asks
directly whether the WITHOUT condition's self-derived numbers are already
accurate, which would explain the null result mechanistically rather than
leaving it unexplained.

Ground truth: tool.nearest_agent_ttc(ego_status, annotations) computed
directly per token/frame -- the exact function INFO_TOOL calls server-side
in the WITH condition, so this doesn't depend on that condition's
transcript or tool-call result at all, just the scene data.

Self-derived value: extracted from the WITHOUT-tool transcript's full
ASSISTANT reasoning/content text via a separate LLM extraction call,
structured via a forced tool call (same reliable-output pattern as
harness.py's report_choice). Free-text regex isn't reliable here: inspection
of real transcripts shows reasoning is one long multi-paragraph block per
turn -- only the first line carries the "ASSISTANT reasoning: " prefix,
every continuation line is unprefixed until the next tagged line.
"""

import csv
import json
import time
from pathlib import Path
from typing import Optional

import hydra
import pandas as pd
from hydra.utils import instantiate
from openai import OpenAI

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import SceneLoader

from harness import API_KEY, BASE_URL
from run_pilot import CHECKPOINT_PATH, load_in_band_tokens
from tool import nearest_agent_ttc

TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
OUT_CSV = Path(__file__).parent / "results" / "transcript_precision_analysis.csv"
EXTRACTION_MODEL = "deepseek-v4-flash"

EXTRACT_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_estimate",
        "description": (
            "Report the specific numeric distance and time-to-collision the "
            "assistant explicitly stated for the single nearest/closest/most "
            "relevant road user in its own reasoning."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "distance_m": {
                    "type": "number",
                    "description": (
                        "The specific numeric distance in meters the assistant "
                        "explicitly wrote down for the nearest/closest/highest-"
                        "priority road user in its reasoning. Use exactly -1 if "
                        "it never gave an explicit numeric distance for that "
                        "agent (vague language like 'nearby' or 'close' does "
                        "not count as explicit)."
                    ),
                },
                "ttc_s": {
                    "type": "number",
                    "description": (
                        "The specific numeric time-to-collision or time-to-"
                        "catch-up in seconds the assistant explicitly wrote "
                        "down for that same nearest/closest/highest-priority "
                        "road user. Use exactly -1 if it never gave an "
                        "explicit numeric TTC value."
                    ),
                },
            },
            "required": ["distance_m", "ttc_s"],
        },
    },
}

EXTRACT_SYSTEM_PROMPT = (
    "You will be shown the reasoning of an AI driving-assistant that had to judge "
    "distances and collision risk itself from a raw table of road-user positions and "
    "velocities -- it did NOT have access to a distance/TTC-calculation tool. Your job "
    "is pure extraction, not judgment: identify the single road user the assistant "
    "treats as nearest/closest/most safety-relevant to its final decision, and report "
    "the specific numeric distance (meters) and time-to-collision (seconds) it "
    "explicitly wrote down for that agent, if any. Only extract a number the assistant "
    "itself explicitly stated -- never compute, estimate, or infer a number yourself. "
    "If it never gave an explicit numeric distance, use exactly -1 for distance_m. If "
    "it never gave an explicit numeric TTC (or an equivalent 'time to catch up' / "
    "'time to reach' value), use exactly -1 for ttc_s. Call extract_estimate with your answer."
)


def _parse_assistant_text(transcript_path: Path) -> str:
    """Reconstruct the full multi-line ASSISTANT reasoning/content text."""
    lines = transcript_path.read_text().splitlines()
    buf: list = []
    capturing = False
    for line in lines:
        if line.startswith("ASSISTANT reasoning: "):
            capturing = True
            buf.append(line[len("ASSISTANT reasoning: "):])
        elif line.startswith("ASSISTANT content: "):
            capturing = True
            buf.append(line[len("ASSISTANT content: "):])
        elif (
            line.startswith("ASSISTANT tool_call:")
            or line.startswith("SYSTEM:")
            or line.startswith("USER:")
            or line.startswith("TOOL RESULT")
            or line.startswith("[")
            or line.startswith("=====")
        ):
            capturing = False
        elif capturing:
            buf.append(line)
    return "\n".join(buf).strip()


def build_scene_loader() -> SceneLoader:
    with hydra.initialize_config_dir(
        config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring",
        version_base=None,
    ):
        cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])
    baseline_agent = TransfuserAgent(config=TransfuserConfig(latent=True), lr=1e-4, checkpoint_path=CHECKPOINT_PATH)
    baseline_agent.initialize()
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    return SceneLoader(
        data_path=Path(cfg.navsim_log_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=scene_filter,
        sensor_config=baseline_agent.get_sensor_config(),
    )


def load_done_tokens() -> set:
    if not OUT_CSV.exists():
        return set()
    return set(pd.read_csv(OUT_CSV)["token"])


def main() -> None:
    tokens = load_in_band_tokens()
    scene_loader = build_scene_loader()
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=300.0, max_retries=3)

    done = load_done_tokens()
    OUT_CSV.parent.mkdir(exist_ok=True)
    file_exists = OUT_CSV.exists()

    usable_tokens = [t for t in tokens if t in scene_loader.tokens]
    pending = [t for t in usable_tokens if t not in done]
    print(f"{len(usable_tokens)} usable tokens, {len(pending)} pending extraction.", flush=True)

    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["token", "gt_distance_m", "gt_ttc_s", "gt_bearing", "self_distance_m", "self_ttc_s"])

        for i, token in enumerate(pending):
            transcript_path = TRANSCRIPTS_DIR / f"{token}_without_tool.txt"
            if not transcript_path.exists():
                print(f"  SKIP {token}: no without_tool transcript", flush=True)
                continue

            try:
                scene = scene_loader.get_scene_from_token(token)
                frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
                gt = nearest_agent_ttc(frame.ego_status, frame.annotations)
            except Exception as e:  # noqa: BLE001
                print(f"  SKIP {token}: scene load failed: {e}", flush=True)
                continue

            assistant_text = _parse_assistant_text(transcript_path)
            if not assistant_text:
                print(f"  SKIP {token}: empty assistant text", flush=True)
                continue

            response = None
            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=EXTRACTION_MODEL,
                        messages=[
                            {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                            {"role": "user", "content": assistant_text},
                        ],
                        tools=[EXTRACT_TOOL],
                        tool_choice={"type": "function", "function": {"name": "extract_estimate"}},
                        parallel_tool_calls=False,
                    )
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  {token} attempt {attempt + 1}/3 failed: {e}", flush=True)
                    time.sleep(10)

            if response is None:
                print(f"  GIVING UP for now on {token}; will retry next invocation.", flush=True)
                continue

            message = response.choices[0].message
            tool_calls = message.tool_calls or []
            self_distance: Optional[float] = None
            self_ttc: Optional[float] = None
            if tool_calls:
                try:
                    args = json.loads(tool_calls[0].function.arguments)
                    d, t = args.get("distance_m"), args.get("ttc_s")
                    self_distance = None if d is None or float(d) == -1 else float(d)
                    self_ttc = None if t is None or float(t) == -1 else float(t)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass

            writer.writerow([token, gt.nearest_distance_m, gt.min_ttc_s, gt.relative_bearing, self_distance, self_ttc])
            f.flush()
            print(
                f"[{i + 1}/{len(pending)}] {token}: gt_dist={gt.nearest_distance_m} self_dist={self_distance} "
                f"gt_ttc={gt.min_ttc_s} self_ttc={self_ttc}",
                flush=True,
            )

    print(f"\nDone this invocation. Results in {OUT_CSV}")


if __name__ == "__main__":
    main()
