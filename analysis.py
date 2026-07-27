"""Phase 6 (Section 11.8): paired stats, sub-metric decomposition, diagnostics.

Primary paired test (WITH minus WITHOUT per scene, paired t-test or
Wilcoxon signed-rank, Section 7), full sub-metric decomposition with TTC
and no-collision called out as the pre-registered targets, plus the
diagnostics that must be first-class outputs of this phase rather than
afterthoughts: non-response-rate asymmetry between conditions (Section
4.6), tool-invocation rate in the WITH condition (Risk 3), the
transcript-coding pass for suspiciously tool-shaped self-computed numbers
in the WITHOUT condition (Section 4.6), and the stratified near-collision
subset result alongside the full-set result (Section 7). Effect sizes and
confidence intervals are reported regardless of significance (Risk 2) --
a null result is a valid, plannable outcome of this phase, not a failure.

experiment_results.csv (run_pilot.py/run_full.py's ledger) only stores
chosen_index per (token, condition) -- not the chosen candidate's actual
driving-quality score. This module re-scores every token's full 8-candidate
set once (same baseline/tiers as the run itself; deterministic, so this is
exact, not an approximation) and reads off the WITH/WITHOUT chosen row from
that single scored table, rather than storing redundant score data twice.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from scipy import stats

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from candidates import generate_candidates, score_candidates

CHECKPOINT_PATH = "/Volumes/T7/navsim/checkpoints/ltf_seed_0.ckpt"
RESULTS_CSV = Path(__file__).parent / "results" / "experiment_results.csv"
PHASE0_CSV = Path(__file__).parent / "results" / "phase0_scene_survey.csv"
TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
OUT_DIR = Path(__file__).parent / "results"

# Pre-registered primary targets (Section 7): if the tool has any effect, it
# should appear here first. Everything else is a specificity check.
PRIMARY_TARGETS = ["no_at_fault_collisions", "time_to_collision_within_bound"]
SPECIFICITY_CHECK_METRICS = [
    "ego_progress",
    "lane_keeping",
    "history_comfort",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "traffic_light_compliance",
]
ALL_SUBMETRICS = PRIMARY_TARGETS + SPECIFICITY_CHECK_METRICS
PDM_SCORE_COL = "pdm_score"

# A heuristic proxy for Section 4.6's suspicious-precision transcript-coding
# pass -- flags a WITHOUT-condition transcript that states a decimal-precise
# distance/TTC-shaped number without any visible arithmetic near it. This is
# NOT a substitute for a real human/LLM coding pass (deliberately
# conservative regex, will under- and over-flag), just a cheap first-pass
# signal worth a manual look, given no one is available to do that pass by
# hand overnight.
_PRECISE_NUMBER = re.compile(r"\b\d+\.\d\s*(?:m|s|m/s)\b")
_ARITHMETIC_HINT = re.compile(r"[/=]|distance|speed|approx|about|roughly|≈|~")


def _build_scoring_context():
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
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    traffic_agents_policy = instantiate(cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)
    return baseline_agent, scene_loader, metric_cache_loader, simulator, scorer, traffic_agents_policy


def build_paired_table(results_csv: Path = RESULTS_CSV) -> pd.DataFrame:
    """One row per token with both conditions' chosen candidate's real
    EPDMS scores, plus non-response/tool-use bookkeeping. Re-scores each
    token's full candidate set exactly once (shared between both
    conditions' chosen-index lookups)."""
    raw = pd.read_csv(results_csv)
    baseline_agent, scene_loader, metric_cache_loader, simulator, scorer, traffic_agents_policy = (
        _build_scoring_context()
    )

    rows = []
    for token, group in raw.groupby("token"):
        by_condition = {r["condition"]: r for _, r in group.iterrows()}
        without_row = by_condition.get("without_tool")
        with_row = by_condition.get("with_tool")
        if without_row is None or with_row is None:
            continue  # only one condition done so far for this token; skip until both land

        row: Dict[str, object] = {
            "token": token,
            "without_chosen_index": without_row["chosen_index"],
            "with_chosen_index": with_row["chosen_index"],
            "with_tool_was_called": bool(with_row["tool_was_called"]),
            "without_non_response": pd.isna(without_row["chosen_index"]),
            "with_non_response": pd.isna(with_row["chosen_index"]),
        }

        if row["without_non_response"] or row["with_non_response"]:
            rows.append(row)  # keep for diagnostics; excluded from the paired primary analysis later
            continue

        try:
            agent_input = scene_loader.get_agent_input_from_token(token)
            metric_cache = metric_cache_loader.get_from_token(token)
            candidates = generate_candidates(baseline_agent, agent_input)
            scores = score_candidates(candidates, metric_cache, simulator, scorer, traffic_agents_policy)
        except Exception as e:  # noqa: BLE001
            row["score_error"] = str(e)
            rows.append(row)
            continue

        without_idx, with_idx = int(without_row["chosen_index"]), int(with_row["chosen_index"])
        without_scores = scores[scores["candidate_index"] == without_idx].iloc[0]
        with_scores = scores[scores["candidate_index"] == with_idx].iloc[0]

        for col in [PDM_SCORE_COL] + ALL_SUBMETRICS:
            row[f"{col}_without"] = float(without_scores[col])
            row[f"{col}_with"] = float(with_scores[col])
            row[f"{col}_delta"] = float(with_scores[col]) - float(without_scores[col])

        rows.append(row)

    return pd.DataFrame(rows)


def _paired_test(deltas: np.ndarray) -> dict:
    """Paired t-test + Wilcoxon signed-rank + 95% CI + Cohen's d, reported
    regardless of significance (Risk 2) -- a null result is a valid,
    plannable outcome, not something to omit."""
    n = len(deltas)
    empty = {
        "n": n,
        "mean_delta": float(np.mean(deltas)) if n > 0 else float("nan"),
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "cohens_d": float("nan"),
        "paired_t_stat": float("nan"),
        "paired_t_p": float("nan"),
        "wilcoxon_stat": float("nan"),
        "wilcoxon_p": float("nan"),
    }
    if n < 2:
        empty["note"] = "n<2, cannot compute a paired test's spread/significance -- mean_delta only"
        return empty

    mean = float(np.mean(deltas))
    sem = float(stats.sem(deltas)) if n > 1 else float("nan")
    t_stat, t_p = stats.ttest_rel(deltas, np.zeros(n)) if np.std(deltas) > 0 else (float("nan"), float("nan"))
    try:
        w_stat, w_p = stats.wilcoxon(deltas)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")  # all-zero deltas, wilcoxon undefined

    ci_low, ci_high = (float("nan"), float("nan"))
    if n > 1 and sem > 0:
        ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)

    cohens_d = mean / np.std(deltas, ddof=1) if n > 1 and np.std(deltas, ddof=1) > 0 else float("nan")

    return {
        "n": n,
        "mean_delta": mean,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_d": float(cohens_d),
        "paired_t_stat": float(t_stat),
        "paired_t_p": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
    }


_ASSISTANT_OUTPUT_LINE = re.compile(r"^ASSISTANT (?:reasoning|content): (.*)$", re.MULTILINE)


def suspicious_precision_scan(tokens: List[str]) -> List[dict]:
    """Heuristic first-pass flag over WITHOUT-condition transcripts; see
    module docstring. Returns one row per flagged transcript.

    Scans only ASSISTANT reasoning/content lines (harness._log_message's own
    format) -- the full transcript also echoes the SYSTEM/USER prompt back
    verbatim, which itself contains decimal-precise numbers (candidate
    descriptions like "shift 1.5m right"); scanning those would flag the
    prompt's own text, not anything the model derived.
    """
    flagged = []
    for token in tokens:
        path = TRANSCRIPTS_DIR / f"{token}_without_tool.txt"
        if not path.exists():
            continue
        full_text = path.read_text()
        text = "\n".join(_ASSISTANT_OUTPUT_LINE.findall(full_text))
        for match in _PRECISE_NUMBER.finditer(text):
            window = text[max(0, match.start() - 80) : match.start()]
            if not _ARITHMETIC_HINT.search(window):
                flagged.append({"token": token, "match": match.group(0), "context": window[-60:]})
    return flagged


def near_collision_subset(tokens: List[str], distance_threshold_m: float = 15.0) -> List[str]:
    """Section 7's stratified near-collision subset: tokens whose nearest
    agent (Phase 0's own survey) is within distance_threshold_m."""
    phase0 = pd.read_csv(PHASE0_CSV)
    near = set(phase0.loc[phase0["nearest_agent_distance_m"] <= distance_threshold_m, "token"])
    return [t for t in tokens if t in near]


def run_analysis(results_csv: Path = RESULTS_CSV) -> None:
    if not results_csv.exists():
        print(f"No results yet at {results_csv}.")
        return

    paired = build_paired_table(results_csv)
    OUT_DIR.mkdir(exist_ok=True)
    paired.to_csv(OUT_DIR / "analysis_paired_table.csv", index=False)

    n_tokens = len(paired)
    print(f"Tokens with both conditions attempted: {n_tokens}")
    if n_tokens == 0:
        print("No token has both conditions completed yet -- nothing to analyze this invocation.")
        return

    n_without_nonresponse = int(paired["without_non_response"].sum())
    n_with_nonresponse = int(paired["with_non_response"].sum())
    print(f"Non-responses -- WITHOUT: {n_without_nonresponse}, WITH: {n_with_nonresponse}")
    tool_rate = paired["with_tool_was_called"].mean()
    print(f"WITH-condition tool-invocation rate: {tool_rate:.1%}")

    clean = paired[~paired["without_non_response"] & ~paired["with_non_response"]]
    if "score_error" in clean.columns:
        clean = clean[clean["score_error"].isna()]
    print(f"\nUsable paired scenes for primary analysis (both non-response-free, scored): {len(clean)}")

    if len(clean) == 0:
        print("Not enough data yet for a paired test.")
        return

    print("\n=== Primary paired test: pdm_score, WITH minus WITHOUT ===")
    result = _paired_test(clean[f"{PDM_SCORE_COL}_delta"].to_numpy())
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\n=== Sub-metric decomposition (pre-registered targets first) ===")
    for metric in ALL_SUBMETRICS:
        tag = "TARGET" if metric in PRIMARY_TARGETS else "specificity check"
        r = _paired_test(clean[f"{metric}_delta"].to_numpy())
        print(f"  [{tag}] {metric}: mean_delta={r.get('mean_delta'):.4f} "
              f"(95% CI [{r.get('ci95_low'):.4f}, {r.get('ci95_high'):.4f}]), "
              f"wilcoxon_p={r.get('wilcoxon_p'):.4f}, n={r.get('n')}")

    near_tokens = near_collision_subset(clean["token"].tolist())
    near_subset = clean[clean["token"].isin(near_tokens)]
    print(f"\n=== Near-collision stratified subset (<=15m nearest agent): n={len(near_subset)} ===")
    if len(near_subset) >= 2:
        r = _paired_test(near_subset[f"{PDM_SCORE_COL}_delta"].to_numpy())
        for k, v in r.items():
            print(f"  {k}: {v}")
    else:
        print("  Too few scenes in this subset yet.")

    flags = suspicious_precision_scan(clean["token"].tolist())
    print(f"\n=== Suspicious-precision heuristic scan (WITHOUT transcripts): {len(flags)} flagged instance(s) ===")
    for f in flags[:20]:
        print(f"  token={f['token']}  ...{f['context']}[{f['match']}]")


if __name__ == "__main__":
    run_analysis()
