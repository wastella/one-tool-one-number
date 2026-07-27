"""Phase 1 (Section 11.3): unit tests against hand-computed distance/TTC cases.

Written and run before nearest_agent_ttc() has any real implementation, per
Section 11.3's unit-tests-first ordering: only after these pass does the
function get pointed at real cached scene data for a manual sanity check.
"""

import numpy as np
import pytest
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

from navsim.common.dataclasses import Annotations, EgoStatus

from tool import nearest_agent_ttc


def _ego_status(vx: float = 0.0, vy: float = 0.0) -> EgoStatus:
    return EgoStatus(
        ego_pose=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        ego_velocity=np.array([vx, vy], dtype=np.float32),
        ego_acceleration=np.array([0.0, 0.0], dtype=np.float32),
        driving_command=np.array([0, 0, 0, 0], dtype=int),
    )


def _one_agent_annotations(
    x: float,
    y: float,
    heading: float = 0.0,
    length: float = 4.5,
    width: float = 2.0,
    height: float = 1.7,
    vx: float = 0.0,
    vy: float = 0.0,
    name: str = "vehicle",
) -> Annotations:
    return Annotations(
        boxes=np.array([[x, y, 0.0, length, width, height, heading]], dtype=np.float32),
        names=[name],
        velocity_3d=np.array([[vx, vy, 0.0]], dtype=np.float32),
        instance_tokens=["agent_0"],
        track_tokens=["agent_0"],
    )


def _expected_surface_distance(x: float, y: float, heading: float, length: float, width: float, height: float) -> float:
    """Independent oracle: same nuPlan geometry primitives tool.py uses, computed
    directly rather than through nearest_agent_ttc(), so the test isn't circular."""
    ego_polygon = CarFootprint.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0),
        vehicle_parameters=get_pacifica_parameters(),
    ).oriented_box.geometry
    agent_polygon = OrientedBox(StateSE2(x, y, heading), length, width, height).geometry
    return ego_polygon.distance(agent_polygon)


def test_stationary_agent_dead_ahead():
    """A stationary agent dead ahead at a fixed distance -> known nearest_distance_m, min_ttc_s=None."""
    x, y, heading, length, width, height = 20.0, 0.0, 0.0, 4.5, 2.0, 1.7
    ego = _ego_status(vx=0.0, vy=0.0)
    annotations = _one_agent_annotations(x, y, heading, length, width, height, vx=0.0, vy=0.0)

    result = nearest_agent_ttc(ego, annotations)

    expected_distance = _expected_surface_distance(x, y, heading, length, width, height)
    assert result.nearest_distance_m == pytest.approx(expected_distance)
    assert result.min_ttc_s is None
    assert result.relative_bearing == "ahead"


def test_closing_agent_known_relative_velocity():
    """A closing agent at a known relative velocity -> min_ttc_s = distance / closing_speed."""
    x, y, heading, length, width, height = 30.0, 0.0, 0.0, 4.5, 2.0, 1.7
    closing_speed = 5.0  # agent driving straight at a stationary ego, along the line of sight
    ego = _ego_status(vx=0.0, vy=0.0)
    annotations = _one_agent_annotations(x, y, heading, length, width, height, vx=-closing_speed, vy=0.0)

    result = nearest_agent_ttc(ego, annotations, ttc_horizon_s=100.0)

    expected_distance = _expected_surface_distance(x, y, heading, length, width, height)
    assert result.min_ttc_s == pytest.approx(expected_distance / closing_speed)
    assert result.nearest_distance_m == pytest.approx(expected_distance)
    assert result.relative_bearing == "ahead"


def test_agent_outside_relevance_radius_is_filtered():
    """An agent beyond relevance_radius_m must not affect nearest_distance_m or min_ttc_s."""
    ego = _ego_status()
    annotations = _one_agent_annotations(x=60.0, y=0.0, vx=-5.0)

    result = nearest_agent_ttc(ego, annotations, relevance_radius_m=50.0)

    assert result.nearest_distance_m is None
    assert result.min_ttc_s is None
    assert result.relative_bearing is None


def test_agent_behind_ego_is_excluded_by_bearing():
    """An agent behind the ego should be excluded per Section 4.1's direction-of-travel filter."""
    ego = _ego_status()
    annotations = _one_agent_annotations(x=-10.0, y=0.0, vx=5.0)

    result = nearest_agent_ttc(ego, annotations)

    assert result.nearest_distance_m is None
    assert result.min_ttc_s is None
    assert result.relative_bearing is None
