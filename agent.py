"""Section 4.5: the WITH-tool and WITHOUT-tool agent variant(s).

Subclasses AbstractAgent per the NAVSIM devkit interface
(navsim/agents/abstract_agent.py: name(), get_sensor_config(),
initialize(), compute_trajectory()). compute_trajectory() looks up the
model's chosen candidate index and returns that pre-validated trajectory
unmodified -- it never constructs a trajectory from raw model output
(Section 4.3), which is what makes the discrete-choice harness structurally
immune to trajectory-format/coordinate-frame mismatches (Section 5).

requires_scene=True: Section 4.4's raw agent-detection table needs ground-
truth Annotations, which AgentInput deliberately excludes as privileged
information (it represents what a perception-based agent would see). The
NAVSIM devkit's own dispatch (run_pdm_score.py) passes the full Scene to
compute_trajectory() when requires_scene is set, exactly for this case.
"""

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory

from candidates import generate_candidates
from harness import Harness


class OneToolOneNumberAgent(AbstractAgent):
    """A single agent class parameterized by use_tool, rather than two
    separate classes -- use_tool toggles the only manipulated variable
    between conditions (Section 4.5, Section 5); everything else (model
    identity, decoding settings, candidate set, scene, non-tool system
    prompt) is held fixed.
    """

    def __init__(
        self,
        use_tool: bool,
        model_name: str,
        baseline_agent: AbstractAgent,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
    ):
        # AbstractAgent.__init__ sets self.requires_scene from its own
        # requires_scene=False default and OVERWRITES any class-level
        # attribute of the same name -- must be passed explicitly here, not
        # declared as a class attribute (that was a real bug: requires_scene
        # silently read back as False, which would have made the real
        # scoring pipeline's dispatch call compute_trajectory(agent_input)
        # with no scene argument and crash).
        super().__init__(trajectory_sampling, requires_scene=True)
        self.use_tool = use_tool
        self.model_name = model_name
        self.baseline_agent = baseline_agent  # frozen planner perturbed into candidates (Section 4.3)
        self.harness = Harness(use_tool=use_tool, model_name=model_name)
        self.last_result = None  # most recent HarnessResult; a driver script logs/persists this per scene

    def name(self) -> str:
        """Inherited, see superclass."""
        condition = "with_tool" if self.use_tool else "without_tool"
        return f"{self.__class__.__name__}_{condition}_{self.model_name}"

    def initialize(self) -> None:
        """Inherited, see superclass."""

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass. Structured-text scene description only -- no camera/lidar (Section 4.5)."""
        return SensorConfig.build_no_sensors()

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene) -> Trajectory:
        """Inherited, see superclass.

        Generate candidates (candidates.py) -> run the harness to get a
        chosen index (harness.py) -> return that candidate's trajectory
        unmodified.

        On a genuine non-response (chosen_index is None -- outright refusal
        surviving one retry, Section 4.6), falls back to the baseline
        (unperturbed) candidate purely so the scoring pipeline doesn't crash
        on a missing trajectory. This scene must still be treated as a
        non-response and excluded from the primary paired analysis (Phase 6,
        Section 11.8) -- the fallback is a pipeline-safety measure, not a
        substitute choice, and self.last_result carries the real
        chosen_index=None so a driver script can log/filter it correctly.
        """
        current_frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
        candidates = generate_candidates(self.baseline_agent, agent_input)
        result = self.harness.run(current_frame.ego_status, current_frame.annotations, candidates)
        self.last_result = result

        index = result.chosen_index if result.chosen_index is not None else 0
        return candidates[index].trajectory
