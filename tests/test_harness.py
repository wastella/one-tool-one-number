"""Phase 3 (Section 11.5): harness unit tests.

Covers the pure logic (choice extraction, prompt formatting) with no network
dependency, so the suite stays fast and doesn't flake on endpoint
availability. The live end-to-end check Section 11.5 actually prescribes
("does a call succeed, does the schema constraint work, does the
empty-tools-array actually prevent tool exposure") is a real network call
against a real model with no ground truth to assert against -- that's
smoke_test_harness.py, run manually, not part of this suite.
"""

from types import SimpleNamespace

import numpy as np

from navsim.common.dataclasses import Annotations, EgoStatus

from candidates import Candidate
from harness import Harness, _format_agent_table, _format_candidates, _format_ego_state
from tool import iter_relevant_agents


def _fake_tool_call(name: str, arguments: str):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


# ---------------------------------------------------------------------------
# _extract_choice_impl
# ---------------------------------------------------------------------------


def test_extract_choice_valid():
    calls = [_fake_tool_call("report_choice", '{"choice": 3}')]
    assert Harness._extract_choice(calls, num_candidates=8) == 3


def test_extract_choice_out_of_range_rejected():
    calls = [_fake_tool_call("report_choice", '{"choice": 8}')]  # valid range is 0..7
    assert Harness._extract_choice(calls, num_candidates=8) is None


def test_extract_choice_malformed_json_rejected():
    calls = [_fake_tool_call("report_choice", "not json")]
    assert Harness._extract_choice(calls, num_candidates=8) is None


def test_extract_choice_missing_key_rejected():
    calls = [_fake_tool_call("report_choice", "{}")]
    assert Harness._extract_choice(calls, num_candidates=8) is None


def test_extract_choice_no_report_choice_call_is_none():
    calls = [_fake_tool_call("get_nearest_agent_and_ttc", "{}")]
    assert Harness._extract_choice(calls, num_candidates=8) is None


def test_extract_choice_empty_calls_is_none():
    assert Harness._extract_choice([], num_candidates=8) is None


# ---------------------------------------------------------------------------
# Prompt formatting: pure functions, checked against hand-constructed fixtures.
# ---------------------------------------------------------------------------


def _ego_status(vx: float = 5.0, vy: float = 0.0, command_idx: int = 1) -> EgoStatus:
    command = [0, 0, 0, 0]
    command[command_idx] = 1
    return EgoStatus(
        ego_pose=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        ego_velocity=np.array([vx, vy], dtype=np.float32),
        ego_acceleration=np.array([0.0, 0.0], dtype=np.float32),
        driving_command=np.array(command, dtype=int),
    )


def _one_agent_annotations(x: float, y: float, name: str = "vehicle") -> Annotations:
    return Annotations(
        boxes=np.array([[x, y, 0.0, 4.5, 2.0, 1.7, 0.0]], dtype=np.float32),
        names=[name],
        velocity_3d=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        instance_tokens=["agent_0"],
        track_tokens=["agent_0"],
    )


def test_format_ego_state_reports_speed_and_route_intent():
    text = _format_ego_state(_ego_status(vx=3.0, vy=4.0, command_idx=0))
    assert "5.0 m/s" in text  # hypot(3,4) == 5
    assert "left" in text


def test_format_agent_table_lists_relevant_agent():
    ego = _ego_status()
    annotations = _one_agent_annotations(x=10.0, y=0.0)
    text = _format_agent_table(ego, annotations)
    assert "ahead" in text
    relevant = iter_relevant_agents(ego, annotations)
    # Raw position/velocity only -- Section 4.4 requires the WITHOUT
    # condition to derive distance/closing-rate itself, so the table must
    # not hand over the tool's own derived quantities.
    assert f"x={relevant[0].x_m:.1f}m" in text
    assert f"y={relevant[0].y_m:.1f}m" in text
    assert "vx=" in text and "vy=" in text
    assert "distance" not in text.lower()
    assert "closing" not in text.lower()


def test_format_agent_table_empty_when_no_relevant_agents():
    ego = _ego_status()
    annotations = _one_agent_annotations(x=-10.0, y=0.0)  # behind -> filtered out
    text = _format_agent_table(ego, annotations)
    assert "none" in text.lower()


def test_format_candidates_lists_every_index_and_description():
    candidates = [
        Candidate(index=0, trajectory=None, description="baseline (unperturbed)"),
        Candidate(index=1, trajectory=None, description="shift 0.5m left, hold speed"),
    ]
    text = _format_candidates(candidates)
    assert "0: baseline (unperturbed)" in text
    assert "1: shift 0.5m left, hold speed" in text


# ---------------------------------------------------------------------------
# Harness.run(): mocked-client tests for the paths a live smoke test can't
# reliably exercise on demand -- the two-call tool-then-report-choice flow,
# and retry-then-non-response exhaustion.
# ---------------------------------------------------------------------------


def _fake_message(tool_calls=None, content=None, reasoning_content=None):
    return SimpleNamespace(tool_calls=tool_calls, content=content, reasoning_content=reasoning_content)


def _fake_response(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _candidates(n=4):
    return [Candidate(index=i, trajectory=None, description=f"candidate {i}") for i in range(n)]


def test_run_with_tool_call_then_forced_report_choice():
    harness = Harness(use_tool=True, model_name="fake-model")
    info_call = _fake_tool_call("get_nearest_agent_and_ttc", "{}")
    info_call.id = "call_1"
    choice_call = _fake_tool_call("report_choice", '{"choice": 2}')

    responses = [
        _fake_response(_fake_message(tool_calls=[info_call], reasoning_content="checking the tool")),
        _fake_response(_fake_message(tool_calls=[choice_call], reasoning_content="picking 2")),
    ]
    mock_create = SimpleNamespace(calls=[])

    def fake_create(**kwargs):
        mock_create.calls.append(kwargs)
        return responses[len(mock_create.calls) - 1]

    harness._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    result = harness.run(_ego_status(), _one_agent_annotations(x=10.0, y=0.0), _candidates())

    assert result.chosen_index == 2
    assert result.tool_was_called is True
    assert len(mock_create.calls) == 2
    # Second call must force report_choice and offer only that one tool.
    second_call = mock_create.calls[1]
    assert second_call["tool_choice"] == {"type": "function", "function": {"name": "report_choice"}}
    assert [t["function"]["name"] for t in second_call["tools"]] == ["report_choice"]
    # The tool result fed back to the model must be linked to the same tool_call_id.
    tool_result_message = next(m for m in second_call["messages"] if m.get("role") == "tool")
    assert tool_result_message["tool_call_id"] == "call_1"


def test_run_retries_once_then_succeeds():
    harness = Harness(use_tool=False, model_name="fake-model")
    valid_call = _fake_tool_call("report_choice", '{"choice": 1}')

    responses = [
        _fake_response(_fake_message(tool_calls=None, content="I'd rather not answer that.")),  # refusal
        _fake_response(_fake_message(tool_calls=[valid_call], reasoning_content="ok, picking 1")),  # retry succeeds
    ]
    mock_create = SimpleNamespace(calls=[])

    def fake_create(**kwargs):
        mock_create.calls.append(kwargs)
        return responses[len(mock_create.calls) - 1]

    harness._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    result = harness.run(_ego_status(), _one_agent_annotations(x=10.0, y=0.0), _candidates())

    assert result.chosen_index == 1
    assert len(mock_create.calls) == 2  # one first attempt + one retry, no third call
    assert "RETRY" in result.transcript


def test_run_non_response_after_both_attempts_fail():
    harness = Harness(use_tool=False, model_name="fake-model")
    refusal = _fake_message(tool_calls=None, content="I cannot help with that.")

    def fake_create(**kwargs):
        return _fake_response(refusal)

    harness._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    result = harness.run(_ego_status(), _one_agent_annotations(x=10.0, y=0.0), _candidates())

    assert result.chosen_index is None
    assert result.tool_was_called is False
