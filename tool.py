"""Section 4.1: the deterministic tool -- nearest-agent distance and time-to-collision.

Pure geometry over the current frame's ego pose/velocity and annotated-agent
boxes/velocities. No perception model, no forward simulation, no dependency
on benchmark-specific scoring machinery. Implemented in Phase 1 (Section
11.3), unit-tested first (tests/test_tool.py) against hand-computed cases
before ever pointing it at real scene data.

NAVSIM stores annotations.boxes/velocity_3d already in the ego-centric,
ego-heading-aligned frame (x forward, y left) -- confirmed by cross-checking
navsim_scenario_utils.gt_boxes_oriented_box(), which rotates+translates these
same fields *away* from ego to build global-frame nuPlan objects. So this
tool does no coordinate transform of its own; ego_status.ego_pose is not
needed, only ego_status.ego_velocity (also already ego-local, same
convention nuPlan's EgoState.build_from_rear_axle expects).
"""

import math
from dataclasses import dataclass
from typing import List, Literal, Optional

from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

from navsim.common.dataclasses import Annotations, EgoStatus
from navsim.common.enums import BoundingBoxIndex

# "Agent" here means a dynamic tracked object (has a meaningful velocity), as
# opposed to static map furniture (traffic_cone, barrier, generic_object)
# that annotations.names also includes. Matches the vehicle/pedestrian/bicycle
# split navsim_scenario_utils.py draws between its Agent and StaticObject
# branches, and phase0_scene_survey.py's use of get_agents() for the same
# distinction.
AGENT_NAMES = {"vehicle", "pedestrian", "bicycle"}

Bearing = Literal["ahead", "left", "right", "behind"]


@dataclass
class RelevantAgent:
    """One agent that survived the relevance-radius + direction-of-travel
    filter (Section 4.1, step 2), carrying both its RAW state and the
    DERIVED quantities the tool computes from it.

    Shared between nearest_agent_ttc() (which reduces a list of these to the
    tool's single structured value, using the derived fields) and the
    harness's raw agent-table builder (Section 4.4), which must show only
    the raw fields (x_m, y_m, vx_mps, vy_mps) -- the same candidate set of
    agents the tool's own computation considers, but WITHOUT its derived
    distance/closing-speed/TTC, which is precisely the computation Section
    4.4 requires the WITHOUT condition to do for itself if it wants it.
    Handing over distance_m/closing_speed_mps in the raw table would leave
    almost nothing for the tool to add beyond a min-reduction -- an earlier
    version of the harness did exactly that; this split exists because of
    that bug.
    """

    # Raw (agent's own position/velocity in the ego-local frame, x forward,
    # y left) -- exactly what Section 4.4 says both conditions must see.
    x_m: float
    y_m: float
    vx_mps: float  # agent's own velocity, NOT relative to ego
    vy_mps: float
    bearing: Bearing  # coarse quadrant of x_m/y_m; a readability label, trivially re-derivable from x_m/y_m's signs

    # Derived (the tool's own computation; must NOT appear in the raw table).
    distance_m: float  # bounding-box surface-to-surface
    ttc_s: Optional[float]  # None if non-closing or beyond ttc_horizon_s
    closing_speed_mps: float  # positive = closing


@dataclass
class NearestAgentTTC:
    """Return type for nearest_agent_ttc(), per Section 4.1's structured-value spec.

    nearest_distance_m/relative_bearing and min_ttc_s can describe DIFFERENT
    agents -- Section 4.1 defines "nearest distance" and "min TTC" as two
    independent minimums over the filtered agent set, not one agent's stats.
    A nearby-but-not-closing agent can set nearest_distance_m/relative_bearing
    while a farther, fast-closing agent sets min_ttc_s. Harness/prompt design
    (Section 4.5) must not present relative_bearing as if it locates the
    min_ttc_s agent.
    """

    nearest_distance_m: Optional[float]
    min_ttc_s: Optional[float]
    relative_bearing: Optional[Bearing]


def _bearing(local_x: float, local_y: float) -> Bearing:
    """Quadrant classification in the ego-local frame (x forward, y left).

    Four 90-degree quadrants centered on ahead/left/right/behind, matching
    the convention already validated in phase0_scene_survey.py's _bearing().
    """
    angle = math.degrees(math.atan2(local_y, local_x))
    if -45 <= angle < 45:
        return "ahead"
    if 45 <= angle < 135:
        return "left"
    if -135 <= angle < -45:
        return "right"
    return "behind"


def _ego_polygon():
    """Ego's own oriented footprint at the local-frame origin, heading 0."""
    footprint = CarFootprint.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0),
        vehicle_parameters=get_pacifica_parameters(),
    )
    return footprint.oriented_box.geometry


def iter_relevant_agents(
    ego_status: EgoStatus,
    annotations: Annotations,
    relevance_radius_m: float = 50.0,
    ttc_horizon_s: float = 5.0,
) -> List[RelevantAgent]:
    """Extract state -> filter to relevance radius -> per-agent distance/TTC/bearing (Section 4.1, steps 1-2).

    :param ego_status: current-frame ego pose/velocity, from AgentInput.ego_statuses[-1].
    :param annotations: current-frame annotated agents (boxes, velocity_3d), ego-centric frame.
    :param relevance_radius_m: agents beyond this are discarded (Section 4.1, step 2).
    :param ttc_horizon_s: TTC is bounded to this horizon; non-closing agents -> None (Section 4.1, step 4).
    """
    ego_vx, ego_vy = float(ego_status.ego_velocity[0]), float(ego_status.ego_velocity[1])
    ego_polygon = _ego_polygon()

    relevant: List[RelevantAgent] = []

    for box, name, velocity in zip(annotations.boxes, annotations.names, annotations.velocity_3d):
        if name not in AGENT_NAMES:
            continue

        x, y, heading = (
            float(box[BoundingBoxIndex.X]),
            float(box[BoundingBoxIndex.Y]),
            float(box[BoundingBoxIndex.HEADING]),
        )
        center_distance = math.hypot(x, y)
        if center_distance > relevance_radius_m:
            continue

        bearing = _bearing(x, y)
        if bearing == "behind":
            continue

        length, width, height = (
            float(box[BoundingBoxIndex.LENGTH]),
            float(box[BoundingBoxIndex.WIDTH]),
            float(box[BoundingBoxIndex.HEIGHT]),
        )
        agent_polygon = OrientedBox(StateSE2(x, y, heading), length, width, height).geometry
        surface_distance = ego_polygon.distance(agent_polygon)

        agent_vx, agent_vy = float(velocity[0]), float(velocity[1])
        rel_vx = agent_vx - ego_vx
        rel_vy = agent_vy - ego_vy
        # Closing speed = negative rate of change of range: positive when the
        # agent is approaching along the ego-to-agent line of sight.
        if center_distance > 0:
            los_x, los_y = x / center_distance, y / center_distance
            closing_speed = -(rel_vx * los_x + rel_vy * los_y)
        else:
            closing_speed = 0.0

        ttc: Optional[float] = None
        if closing_speed > 0:
            candidate_ttc = surface_distance / closing_speed
            if candidate_ttc <= ttc_horizon_s:
                ttc = candidate_ttc

        relevant.append(
            RelevantAgent(
                x_m=x,
                y_m=y,
                vx_mps=agent_vx,
                vy_mps=agent_vy,
                bearing=bearing,
                distance_m=surface_distance,
                ttc_s=ttc,
                closing_speed_mps=closing_speed,
            )
        )

    return relevant


def nearest_agent_ttc(
    ego_status: EgoStatus,
    annotations: Annotations,
    relevance_radius_m: float = 50.0,
    ttc_horizon_s: float = 5.0,
) -> NearestAgentTTC:
    """Nearest distance -> TTC -> single structured value (Section 4.1, steps 3-5).

    See iter_relevant_agents() for the extraction/filtering steps (1-2) this reduces.
    """
    relevant = iter_relevant_agents(ego_status, annotations, relevance_radius_m, ttc_horizon_s)

    if not relevant:
        return NearestAgentTTC(nearest_distance_m=None, min_ttc_s=None, relative_bearing=None)

    nearest = min(relevant, key=lambda a: a.distance_m)
    finite_ttcs = [a.ttc_s for a in relevant if a.ttc_s is not None]
    min_ttc = min(finite_ttcs) if finite_ttcs else None

    return NearestAgentTTC(
        nearest_distance_m=nearest.distance_m,
        min_ttc_s=min_ttc,
        relative_bearing=nearest.bearing,
    )
