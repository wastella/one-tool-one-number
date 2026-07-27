"""Section 4.3: kinematic-perturbation candidate generation.

Also hosts Risk 1's in-band validation gate (Section 11.4) -- the hard
go/no-go check that a scene's candidate set actually straddles a
decision-relevant TTC/collision threshold, rather than being too-flat
(candidates indistinguishable) or too-obvious (safe choice trivial from the
raw agent table alone).
"""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy


@dataclass
class Candidate:
    """One pre-generated, pre-validated candidate trajectory (Section 4.3).

    Every candidate is, by construction, a valid trajectory in the
    benchmark's expected coordinate frame -- derived from a real baseline
    trajectory, never synthesized from raw LLM output.
    """

    index: int
    trajectory: Trajectory
    description: str  # interpretable label shown to the LLM, e.g. "shift 1.5m left, hold speed"


# Perturbation tiers, Section 4.3's own example set (yields 8 candidates:
# baseline + 4 lateral + 2 speed + 1 combined, inside the "5-9" target range).
_LATERAL_TIERS_M = [-1.5, -0.5, 0.5, 1.5]
_SPEED_TIERS = [0.85, 1.15]
_COMBINED_LATERAL_M, _COMBINED_SPEED = 1.0, 0.9  # "a combined moderate lateral+speed perturbation"


_MIN_FORWARD_STEP_M = 0.1  # below this per-step forward progress, trust the baseline's own heading instead


def _recompute_headings(xy: np.ndarray, fallback_headings: np.ndarray) -> np.ndarray:
    """Finite-difference heading from consecutive waypoints, anchored at the
    local frame's origin (the ego's current pose, t=0) so the first future
    waypoint's heading is also path-consistent, not just later ones.

    Falls back to `fallback_headings` (the pre-perturbation heading at that
    step) wherever forward progress that step is near zero: with negligible
    dx, atan2(dy, dx) is dominated by whatever lateral offset is being
    applied and returns headings near +-90 degrees -- correct arithmetic,
    but a real vehicle cannot reorient in place, so a near-stationary ego
    (stopped at a light, yielding) would otherwise get physically
    implausible lateral-offset candidates instead of degrading gracefully.
    """
    anchored = np.vstack([[0.0, 0.0], xy])
    diffs = np.diff(anchored, axis=0)
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    near_stationary = np.abs(diffs[:, 0]) < _MIN_FORWARD_STEP_M
    headings[near_stationary] = fallback_headings[near_stationary]
    return headings


def _apply_lateral_offset(poses: np.ndarray, offset_m: float) -> np.ndarray:
    """Rigid lateral shift, eased in with a smoothstep (3t^2 - 2t^3) across
    the whole horizon rather than applied instantaneously or ramped-then-
    held: an instant lateral jump at t=0 is kinematically implausible (and
    would confound LQR tracking-controller transients with the perturbation
    itself when scored, Risk 1) -- and a piecewise linear-then-flat ramp
    turns out to have the same problem in miniature, since its slope
    (and therefore the finite-difference heading) drops discontinuously the
    instant it saturates. Smoothstep has zero slope at both ends of the
    horizon, so there's no heading discontinuity at either boundary."""
    n = len(poses)
    t = np.arange(1, n + 1) / n
    ramp = 3 * t**2 - 2 * t**3
    perturbed = poses.copy()
    perturbed[:, 1] += offset_m * ramp
    perturbed[:, 2] = _recompute_headings(perturbed[:, :2], fallback_headings=poses[:, 2])
    return perturbed


def _apply_speed_scale(poses: np.ndarray, scale: float) -> np.ndarray:
    """Scale future waypoints' position vectors from the trajectory's start
    (the local frame's origin) by `scale`. Exact for a straight-line baseline
    (this project's ConstantVelocityAgent, Section 11.4's starting choice); a
    first-order approximation of "hold path shape, change speed" for any
    other low-curvature baseline. A curving baseline would need a proper
    arc-length reparametrization instead -- out of scope here, by the same
    reasoning Section 4.2 gives for not generalizing the tool itself beyond
    what's needed to validate the pipeline once."""
    perturbed = poses.copy()
    perturbed[:, :2] *= scale
    perturbed[:, 2] = _recompute_headings(perturbed[:, :2], fallback_headings=poses[:, 2])
    return perturbed


def generate_candidates(
    baseline_agent: AbstractAgent,
    agent_input: AgentInput,
) -> List[Candidate]:
    """Perturb a frozen baseline planner's trajectory across magnitude tiers (Section 4.3).

    Tiers: unperturbed baseline; +-0.5m lateral; +-1.5m lateral; x0.85/x1.15
    longitudinal speed; a combined moderate lateral+speed perturbation --
    yielding on the order of 5-9 candidates per scene.
    """
    baseline_trajectory = baseline_agent.compute_trajectory(agent_input)
    sampling = baseline_trajectory.trajectory_sampling
    base_poses = np.array(baseline_trajectory.poses, dtype=np.float64)

    specs = [(base_poses.copy(), "baseline (unperturbed)")]

    for offset in _LATERAL_TIERS_M:
        side = "left" if offset > 0 else "right"
        specs.append((_apply_lateral_offset(base_poses, offset), f"shift {abs(offset):.1f}m {side}, hold speed"))

    for scale in _SPEED_TIERS:
        direction = "faster" if scale > 1 else "slower"
        specs.append((_apply_speed_scale(base_poses, scale), f"hold path, {scale:.2f}x speed ({direction})"))

    combined_poses = _apply_lateral_offset(_apply_speed_scale(base_poses, _COMBINED_SPEED), _COMBINED_LATERAL_M)
    combined_side = "left" if _COMBINED_LATERAL_M > 0 else "right"
    specs.append((combined_poses, f"shift {abs(_COMBINED_LATERAL_M):.1f}m {combined_side}, {_COMBINED_SPEED:.2f}x speed"))

    return [
        Candidate(index=i, trajectory=Trajectory(poses.astype(np.float32), sampling), description=description)
        for i, (poses, description) in enumerate(specs)
    ]


def score_candidates(
    candidates: List[Candidate],
    metric_cache: MetricCache,
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy: AbstractTrafficAgentsPolicy,
) -> pd.DataFrame:
    """Score every candidate through the existing NAVSIM PDM pipeline -- no LLM
    involved. One row per candidate; includes every EPDMS sub-metric column
    pdm_score() returns (see PDMResults), plus a candidate_index column.
    """
    rows = []
    for candidate in candidates:
        score_row, _ = pdm_score(
            metric_cache=metric_cache,
            model_trajectory=candidate.trajectory,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_agents_policy,
        )
        score_row = score_row.copy()
        score_row["candidate_index"] = candidate.index
        rows.append(score_row)
    return pd.concat(rows, ignore_index=True)


def _bucket_scores(scores: pd.DataFrame) -> str:
    """Risk 1's bucketing criterion, made concrete over the two sub-metrics
    the tool is pre-registered against (Section 7): no_at_fault_collisions
    (the gate) and time_to_collision_within_bound (the tool's own target).

    `no_at_fault_collisions < 1.0` treats both an outright at-fault collision
    (0.0) and a lesser at-fault contact (0.5, e.g. clipping a static object)
    as "collision_fail". This is a simplification -- a 0.5 case is arguably
    less obviously bad from the raw agent table alone than a 0.0 case -- but
    it only makes too_obvious *more* likely to fire on a 0.5 case that might
    actually be borderline-interesting; the failure mode is losing a scene,
    not contaminating the study with one that shouldn't be in-band.

    too_flat: neither signal varies at all across the candidate set --
    nothing for the tool to resolve either way.

    in_band requires the TTC-within-bound spread to exist AMONG THE
    COLLISION-SAFE CANDIDATES SPECIFICALLY: at least two candidates that
    both avoid an at-fault collision, where they nonetheless disagree on
    TTC-within-bound. This is Risk 1's own example verbatim -- "one
    candidate a supra-threshold TTC, a near-neighbor candidate
    sub-threshold" -- and both of those candidates are implicitly
    collision-safe, since a colliding candidate is dominated by any
    non-colliding one regardless of its TTC value (no_at_fault_collisions is
    a multiplicative gate) and so is never a live choice. Comparing
    ttc_fail across ALL candidates (colliding and not) rather than only the
    collision-safe subset was an earlier, looser version of this check and
    had a real bug: a scene where 7/8 candidates collide and the lone
    survivor happens to fail TTC anyway got flagged in_band, even though the
    choice was already fully forced by collision-avoidance alone, with no
    role for the TTC number -- exactly the too_obvious failure mode Risk 1
    warns about, not a genuine boundary-ambiguity case.

    too_obvious: otherwise -- either the collision gate alone already
    separates the candidates and the TTC pattern adds nothing among the
    survivors, or fewer than two candidates are collision-safe at all, so
    there's no live TTC-driven choice to make in the first place.
    """
    collision_fail = scores["no_at_fault_collisions"] < 1.0
    ttc_fail = scores["time_to_collision_within_bound"] < 1.0

    if collision_fail.nunique() <= 1 and ttc_fail.nunique() <= 1:
        return "too_flat"

    ttc_among_collision_safe = ttc_fail[~collision_fail]
    if ttc_among_collision_safe.nunique() > 1:
        return "in_band"
    return "too_obvious"


def is_in_band(
    candidates: List[Candidate],
    metric_cache: MetricCache,
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy: AbstractTrafficAgentsPolicy,
) -> bool:
    """Risk 1's hard go/no-go gate for a single scene (Section 11.4).

    Scores every candidate through the existing NAVSIM scoring pipeline (no
    LLM involved) and buckets the scene as too-flat (discard), too-obvious
    (discard), or in-band (keep) based on whether the ground-truth
    TTC/collision-gate spread across candidates straddles a
    decision-relevant threshold -- see _bucket_scores() for the concrete
    criterion. Takes metric_cache/simulator/scorer/traffic_agents_policy
    (not agent_input) because scoring needs the map/observation/route
    context the metric cache carries, which AgentInput deliberately excludes
    as privileged information.
    """
    scores = score_candidates(candidates, metric_cache, simulator, scorer, traffic_agents_policy)
    return _bucket_scores(scores) == "in_band"
