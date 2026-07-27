"""Phase 0 (Section 11.2): environment verification and scene-count survey.

Fast, scriptable check against existing cached scene metadata -- no LLM
calls, no scoring pipeline invocation. For every scene already present in
the local NAVSIM metric_cache, load the cached MetricCache pickle directly
(it already carries ego_state and current_tracked_objects, which is all a
relevance-radius proxy check needs) and count how many dynamic agents fall
within the tool's relevance radius (Section 4.1).

This produces Phase 0's concrete output: a count of how many already-cached
scenes plausibly clear the relevance-radius bar. It does NOT run Risk 1's
full boundary-ambiguity gate (Section 11.4) -- that requires scoring
perturbed candidate trajectories through the NAVSIM pipeline, which needs
Phase 2's candidate generator (candidates.py) to exist first. Boundary
ambiguity is out of scope here by design, not by oversight.
"""

import lzma
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import pandas as pd

METRIC_CACHE_ROOT = Path("/Volumes/T7/navsim/exp/metric_cache")
REFERENCE_SCORE_CSV = Path(
    "/Volumes/T7/navsim/exp/latent_transfuser_agent/2026.07.09.18.04.16/2026.07.09.19.14.26.csv"
)
RELEVANCE_RADIUS_M = 50.0


@dataclass
class SceneRelevance:
    token: str
    log_name: str
    num_tracked_objects: int
    num_dynamic_agents: int
    num_agents_in_radius: int
    nearest_agent_distance_m: Optional[float]
    nearest_agent_bearing: Optional[Literal["ahead", "left", "right", "behind"]]


def _bearing(local_x: float, local_y: float) -> Literal["ahead", "left", "right", "behind"]:
    angle = math.degrees(math.atan2(local_y, local_x))
    if -45 <= angle < 45:
        return "ahead"
    if 45 <= angle < 135:
        return "left"
    if -135 <= angle < -45:
        return "right"
    return "behind"


def _to_ego_frame(ego_x: float, ego_y: float, ego_heading: float, px: float, py: float) -> tuple[float, float]:
    dx, dy = px - ego_x, py - ego_y
    cos_h, sin_h = math.cos(ego_heading), math.sin(ego_heading)
    local_x = dx * cos_h + dy * sin_h
    local_y = -dx * sin_h + dy * cos_h
    return local_x, local_y


def load_scene_relevance(pkl_path: Path, relevance_radius_m: float = RELEVANCE_RADIUS_M) -> SceneRelevance:
    with lzma.open(pkl_path, "rb") as f:
        cache = pickle.load(f)

    ego = cache.ego_state
    ego_x, ego_y, ego_heading = ego.center.x, ego.center.y, ego.center.heading

    tracked_objects = cache.current_tracked_objects[0].tracked_objects
    all_objects = tracked_objects.tracked_objects
    dynamic_agents = tracked_objects.get_agents()

    distances = []
    for agent in dynamic_agents:
        local_x, local_y = _to_ego_frame(ego_x, ego_y, ego_heading, agent.center.x, agent.center.y)
        dist = math.hypot(local_x, local_y)
        distances.append((dist, _bearing(local_x, local_y)))

    in_radius = [d for d, _ in distances if d <= relevance_radius_m]
    nearest = min(distances, key=lambda t: t[0]) if distances else None

    return SceneRelevance(
        token=pkl_path.parent.name,
        log_name=pkl_path.parents[2].name,
        num_tracked_objects=len(all_objects),
        num_dynamic_agents=len(dynamic_agents),
        num_agents_in_radius=len(in_radius),
        nearest_agent_distance_m=nearest[0] if nearest else None,
        nearest_agent_bearing=nearest[1] if nearest else None,
    )


def main() -> None:
    scored = pd.read_csv(REFERENCE_SCORE_CSV)
    valid_tokens = set(scored.loc[scored["valid"] == True, "token"])  # noqa: E712
    print(f"Reference run: {len(valid_tokens)} valid, already-scored tokens (latent_transfuser_agent).")

    pkl_paths = sorted(METRIC_CACHE_ROOT.glob("*/unknown/*/metric_cache.pkl"))
    print(f"Local metric_cache: {len(pkl_paths)} cached scene pickles across "
          f"{len(set(p.parents[2].name for p in pkl_paths))} log clips.")

    candidate_paths = [p for p in pkl_paths if p.parent.name in valid_tokens]
    print(f"Intersection (cached AND already validly scored): {len(candidate_paths)} scenes.\n")

    results = []
    for i, p in enumerate(candidate_paths):
        try:
            results.append(load_scene_relevance(p))
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}] FAILED to load {p}: {e}")
        if (i + 1) % 500 == 0:
            print(f"  ... processed {i + 1}/{len(candidate_paths)}")

    df = pd.DataFrame([r.__dict__ for r in results])
    out_path = Path(__file__).parent / "results" / "phase0_scene_survey.csv"
    out_path.parent.mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)

    n_total = len(df)
    n_in_band = (df["num_agents_in_radius"] >= 1).sum()
    print(f"\nScenes surveyed: {n_total}")
    print(f"Scenes with >=1 dynamic agent within {RELEVANCE_RADIUS_M}m relevance radius: "
          f"{n_in_band} ({100 * n_in_band / n_total:.1f}%)")
    print(f"Scenes with 0 agents in radius (tool has nothing to say): {n_total - n_in_band}")
    print("\nDistribution of in-radius agent count:")
    print(df["num_agents_in_radius"].value_counts().sort_index().to_string())
    print(f"\nFull per-scene results written to {out_path}")
    print(
        "\nNOTE: this is the relevance-radius proxy only. Risk 1's full boundary-ambiguity "
        "gate (Section 11.4) requires scoring perturbed candidates through the NAVSIM pipeline "
        "and is deferred to Phase 2, once candidates.py exists."
    )


if __name__ == "__main__":
    main()
