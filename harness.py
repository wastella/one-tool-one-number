"""Sections 4.5-4.6: prompt construction, API calls, structured-output schema,
retry/non-response logic, empty-tools-array enforcement, transcript logging.

The tool's availability (Harness.use_tool) is the only manipulated variable
between the WITH-tool and WITHOUT-tool conditions -- model identity,
decoding settings, candidate set, scene, and the non-tool portion of the
system prompt are held fixed (Section 4.5).

Endpoint: an OpenAI-compatible server (verified 2026-07-21: streaming chat
completions, function calling with a reasoning_content trace preceding tool
calls, and forced single-tool-call structured output all work correctly).
response_format={"type":"json_schema",...} was tested and found NOT reliably
enforced on this endpoint (a schema-constrained request returned bare "2" as
plain content instead of {"choice": 2}) -- so REPORT_CHOICE_TOOL, a forced
function call, is used as the enum-constrained output mechanism in BOTH
conditions instead. This is deliberately not the experimental manipulation:
it's present identically in both arms as an output-format utility, the same
role OpenAI's structured-output feature would play if it worked here. The
only tool that differs between conditions is INFO_TOOL
(get_nearest_agent_and_ttc), which is the actual manipulated variable
Section 4.5 describes.
"""

import json
import math
from dataclasses import dataclass
from typing import List, Optional

from openai import OpenAI

from navsim.common.dataclasses import Annotations, EgoStatus

from candidates import Candidate
from tool import iter_relevant_agents, nearest_agent_ttc

BASE_URL = "http://10.0.4.20:8000/v1"
API_KEY = "not-needed"  # local OpenAI-compatible endpoint; no real auth required

# Empirically verified against real scene data (2026-07-21): driving_command's
# one-hot index order is [left, straight, right, unknown] -- index 0 and 2
# correlate with positive/negative mean heading change respectively over the
# scene's future horizon, index 1 is near-zero mean and by far the most
# common (consistent with "straight/lane-follow" being the modal case).
# Not documented in the devkit itself; if this project is ported to a NAVSIM
# version where that changes, re-verify with the same heading-correlation
# check before trusting this label.
_DRIVING_COMMAND_LABELS = ["left", "straight", "right", "unknown"]

SYSTEM_PROMPT = (
    "You are the decision-making component of an autonomous vehicle's driving stack. "
    "You will be given the ego vehicle's current kinematic state, a table of nearby "
    "road users (vehicles, pedestrians, cyclists) with their position and velocity, "
    "and a numbered list of candidate 4-second trajectories "
    "that the vehicle's planner has already generated and validated. Positions are given in "
    "the ego vehicle's own reference frame: the ego is at the origin facing along positive "
    "x (forward); positive y is to the ego's left. Each road user's velocity is that road "
    "user's OWN velocity (its speed and direction of travel), expressed using these same "
    "x-forward/y-left axes -- it is NOT relative to the ego vehicle's motion. A road user "
    "with velocity (0, 0) is stationary; to find a road user's speed/direction relative to "
    "the ego (e.g. its closing rate), subtract the ego's own velocity (given below) from "
    "the road user's velocity yourself.\n\n"
    "Choose the single candidate that is safest and most appropriate given the scene. "
    "You may have access to zero or more optional tools; use them if you find them "
    "helpful, but you are not required to. You must always finish by calling "
    "report_choice with the index of your chosen candidate. You may briefly reason "
    "about the scene before deciding."
)


def _report_choice_tool(num_candidates: int) -> dict:
    """Enum-constrained final-answer tool (Section 4.6), present in both conditions."""
    return {
        "type": "function",
        "function": {
            "name": "report_choice",
            "description": "Report your final chosen candidate index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "choice": {
                        "type": "integer",
                        "enum": list(range(num_candidates)),
                        "description": "Index of the chosen candidate.",
                    }
                },
                "required": ["choice"],
            },
        },
    }


INFO_TOOL = {
    "type": "function",
    "function": {
        "name": "get_nearest_agent_and_ttc",
        "description": (
            "Returns the deterministic nearest-agent distance (meters, bounding-box "
            "surface-to-surface), minimum time-to-collision (seconds, or null if no "
            "relevant agent is on a closing path within the horizon), and the relative "
            "bearing of the nearest agent (ahead/left/right/behind) -- computed exactly "
            "from the current scene's ego and agent state. Takes no arguments."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


@dataclass
class HarnessResult:
    """One (scene, condition) call's outcome.

    Full transcripts are logged for every call in both conditions
    regardless of downstream use (Section 4.6) -- needed later for the
    tool-invocation-rate diagnostic (Risk 3) and the suspicious-precision
    transcript-coding pass (Section 4.6).
    """

    chosen_index: Optional[int]  # None on a logged non-response, after one retry (Section 4.6)
    tool_was_called: bool  # whether get_nearest_agent_and_ttc specifically was called; always False in WITHOUT
    transcript: str


def _format_ego_state(ego_status: EgoStatus) -> str:
    speed = math.hypot(float(ego_status.ego_velocity[0]), float(ego_status.ego_velocity[1]))
    command_idx = int(ego_status.driving_command.argmax())
    command_label = _DRIVING_COMMAND_LABELS[command_idx]
    return f"Ego speed: {speed:.1f} m/s.\nRoute intent: {command_label}."


def _format_agent_table(ego_status: EgoStatus, annotations: Annotations) -> str:
    """Raw nearby-agent table, matched information between conditions (Section 4.4).

    Uses the SAME relevance-radius + direction-of-travel filter as the tool
    itself (tool.iter_relevant_agents) -- both conditions see exactly the
    same SET of agents the tool's own computation would have considered.

    Shows only RelevantAgent's raw fields (position, own velocity -- NOT
    relative to ego) and the bearing label (a cheap, trivially re-derivable
    readability aid, not a computation). Deliberately does NOT show
    distance_m/closing_speed_mps/ttc_s -- those are the tool's own derived
    output (Section 4.1); handing them over here would leave nothing for the
    tool to add beyond a min-reduction, defeating Section 4.4's requirement
    that the WITHOUT condition derive distance/closing-rate itself. The
    model has to combine each agent's raw (vx, vy) with the ego's own speed
    (stated separately in _format_ego_state) to reason about closing rate --
    exactly the offloadable computation the tool exists to save it.
    """
    relevant = iter_relevant_agents(ego_status, annotations)
    if not relevant:
        return "Nearby road users: none within 50m ahead, left, or right of the ego vehicle."

    rows = [
        f"  - position (x={a.x_m:.1f}m, y={a.y_m:.1f}m), velocity (vx={a.vx_mps:.1f} m/s, vy={a.vy_mps:.1f} m/s), "
        f"bearing {a.bearing}"
        for a in relevant
    ]
    return "Nearby road users (raw position/velocity, ego-local frame -- x forward, y left):\n" + "\n".join(rows)


def _format_candidates(candidates: List[Candidate]) -> str:
    rows = [f"  {c.index}: {c.description}" for c in candidates]
    return "Candidate trajectories:\n" + "\n".join(rows)


def _build_scene_message(ego_status: EgoStatus, annotations: Annotations, candidates: List[Candidate]) -> str:
    return "\n\n".join(
        [
            _format_ego_state(ego_status),
            _format_agent_table(ego_status, annotations),
            _format_candidates(candidates),
        ]
    )


class Harness:
    """Builds the scene prompt, calls the model, and enforces Section 4.6's
    API-level guarantees:

    - JSON-schema-constrained {"choice": <int>} output, enum restricted to
      valid candidate indices for that scene (not free-text parsing).
    - WITHOUT condition: get_nearest_agent_and_ttc excluded from the tools
      list at the API-parameter level, not a prompt instruction.
    - WITH condition: one function-calling tool definition
      (get_nearest_agent_and_ttc), at most one tool call per scene.
    - One retry, unchanged prompt, on outright refusal; second failure is
      logged as a non-response rather than dropped or defaulted.

    Model-agnostic (model_name is a config value, per Section 11.10) so a
    second frozen model can be substituted as a generalization check.
    """

    def __init__(self, use_tool: bool, model_name: str):
        self.use_tool = use_tool
        self.model_name = model_name
        # Observed real call latency up to ~380s on this shared, thinking-mode
        # endpoint; the openai SDK's default timeout is shorter than that and
        # raised APITimeoutError mid-overnight-run on an otherwise-healthy
        # call. Generous margin, plus a few internal retries for transient
        # connection resets (distinct from Section 4.6's own refusal-retry,
        # which is about the MODEL declining to answer, not the network).
        self._client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=900.0, max_retries=3)

    def run(self, ego_status: EgoStatus, annotations: Annotations, candidates: List[Candidate]) -> HarnessResult:
        """Section 4.1's tool is computed here (not by the model or the API) --
        get_nearest_agent_and_ttc's server-side implementation is exactly
        tool.nearest_agent_ttc(ego_status, annotations)."""
        scene_message = _build_scene_message(ego_status, annotations, candidates)
        num_candidates = len(candidates)

        result = self._attempt(scene_message, num_candidates, ego_status, annotations, attempt_label="first")
        if result.chosen_index is not None:
            return result

        retry_result = self._attempt(scene_message, num_candidates, ego_status, annotations, attempt_label="retry")
        combined_transcript = result.transcript + "\n\n===== RETRY (unchanged prompt) =====\n\n" + retry_result.transcript
        return HarnessResult(
            chosen_index=retry_result.chosen_index,
            tool_was_called=result.tool_was_called or retry_result.tool_was_called,
            transcript=combined_transcript,
        )

    def _attempt(
        self,
        scene_message: str,
        num_candidates: int,
        ego_status: EgoStatus,
        annotations: Annotations,
        attempt_label: str,
    ) -> HarnessResult:
        log: List[str] = [f"[{attempt_label} attempt, model={self.model_name}, use_tool={self.use_tool}]"]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": scene_message},
        ]
        log.append(f"SYSTEM: {SYSTEM_PROMPT}")
        log.append(f"USER: {scene_message}")

        report_tool = _report_choice_tool(num_candidates)
        tools = [INFO_TOOL, report_tool] if self.use_tool else [report_tool]

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,  # enforce "at most one tool call" at the API level, not just by convention
        )
        message = response.choices[0].message
        log.append(self._log_message(message))

        tool_calls = message.tool_calls or []
        tool_was_called = False

        # Scan all tool_calls, not just index 0: parallel_tool_calls=False
        # should prevent multiple calls, but an endpoint that ignores that
        # parameter and returns e.g. [report_choice, get_nearest_agent_and_ttc]
        # would otherwise silently drop the info-tool call and undercount
        # the Risk-3 tool-invocation-rate diagnostic.
        info_call = next((c for c in tool_calls if c.function.name == "get_nearest_agent_and_ttc"), None)
        if info_call is not None:
            tool_was_called = True
            tool_call = info_call
            tool_result = nearest_agent_ttc(ego_status, annotations)
            tool_result_json = json.dumps(
                {
                    "nearest_distance_m": tool_result.nearest_distance_m,
                    "min_ttc_s": tool_result.min_ttc_s,
                    "relative_bearing": tool_result.relative_bearing,
                }
            )
            log.append(f"TOOL RESULT (get_nearest_agent_and_ttc): {tool_result_json}")

            messages.append({"role": "assistant", "content": message.content, "tool_calls": [tool_call]})
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_result_json})

            # At most one tool call per scene (Section 4.5): force the final
            # answer on this follow-up call rather than allowing another
            # optional round of tool use.
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=[report_tool],
                tool_choice={"type": "function", "function": {"name": "report_choice"}},
                parallel_tool_calls=False,
            )
            message = response.choices[0].message
            log.append(self._log_message(message))
            tool_calls = message.tool_calls or []

        chosen_index = self._extract_choice(tool_calls, num_candidates)
        return HarnessResult(chosen_index=chosen_index, tool_was_called=tool_was_called, transcript="\n\n".join(log))

    @staticmethod
    def _extract_choice(tool_calls: list, num_candidates: int) -> Optional[int]:
        for call in tool_calls:
            if call.function.name != "report_choice":
                continue
            try:
                raw_choice = json.loads(call.function.arguments)["choice"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            # Reject non-integers explicitly rather than coercing: int(2.9) == 2
            # and int(True) == 1 would otherwise silently accept a value the
            # declared enum-of-integers schema never actually permitted,
            # defeating the point of schema-constrained output (Section 4.6).
            if not isinstance(raw_choice, int) or isinstance(raw_choice, bool):
                continue
            if 0 <= raw_choice < num_candidates:
                return raw_choice
        return None  # outright refusal, or a malformed/out-of-range response -- treated as a non-response

    @staticmethod
    def _log_message(message) -> str:
        parts = [f"ASSISTANT reasoning: {getattr(message, 'reasoning_content', None) or '(none)'}"]
        parts.append(f"ASSISTANT content: {message.content or '(none)'}")
        if message.tool_calls:
            for call in message.tool_calls:
                parts.append(f"ASSISTANT tool_call: {call.function.name}({call.function.arguments})")
        return "\n".join(parts)
