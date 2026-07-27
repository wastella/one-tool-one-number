from pathlib import Path
import hydra
from hydra.utils import instantiate
from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from candidates import generate_candidates
from harness import Harness
import pandas as pd

with hydra.initialize_config_dir(config_dir="/Volumes/T7/navsim/repo/navsim/planning/script/config/pdm_scoring", version_base=None):
    cfg = hydra.compose(config_name="default_run_pdm_score", overrides=["train_test_split=navhard_two_stage"])

baseline_agent = TransfuserAgent(config=TransfuserConfig(latent=True), lr=1e-4, checkpoint_path="/Volumes/T7/navsim/checkpoints/ltf_seed_0.ckpt")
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

in_band = pd.read_csv("results/phase2_risk1_gate_survey_transfuser.csv")
tokens = in_band.loc[in_band["bucket"] == "in_band", "token"].tolist()
token = [t for t in tokens if t in scene_loader.tokens and t in metric_cache_loader.tokens][0]
print("token:", token, flush=True)

agent_input = scene_loader.get_agent_input_from_token(token)
scene = scene_loader.get_scene_from_token(token)
frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
candidates = generate_candidates(baseline_agent, agent_input)

for use_tool in [False, True]:
    h = Harness(use_tool=use_tool, model_name="deepseek-v4-flash")
    result = h.run(frame.ego_status, frame.annotations, candidates)
    print(f"use_tool={use_tool} chosen_index={result.chosen_index} tool_was_called={result.tool_was_called}", flush=True)
    assert "position (x=" in result.transcript or "none within" in result.transcript
print("VERIFIED: fixed harness works end-to-end on a real in-band scene.", flush=True)
