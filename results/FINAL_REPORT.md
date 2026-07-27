# One Tool, One Number — Full Experiment Report

Status: complete, 2026-07-22 → 2026-07-24. Two linked experiments: (1) the main tool-use ablation,
334/334 in-band pairs (668 calls), 0 non-responses; (2) a follow-up transcript-mining analysis over
all 334 without-tool transcripts, explaining *why* experiment 1 came back null.

## Experiment 1: does the tool change trajectory choice?

A TransFuser baseline planner (`latent=True`) generates 8 candidate 4-second trajectories per scene.
An LLM (`deepseek-v4-flash`, thinking mode on, local OpenAI-compatible endpoint) picks one of the 8,
given the ego state and a raw table of nearby road users' position/velocity. In the **with-tool**
condition it additionally has access to `get_nearest_agent_and_ttc`, a deterministic function
returning the nearest agent's distance and time-to-collision — values it otherwise has to derive
itself from the raw table. Everything else is identical between conditions.

Scenes were restricted to an exhaustively-scanned **in-band** pool: 334 of the full 4,795-scene
candidate set (6.97%), flagged via the Risk-1 gate survey as scenes where the baseline planner's own
candidates are risk-relevant. Each scene ran both conditions; chosen candidates were re-scored via
NAVSIM's EPDMS suite for a paired comparison (paired t-test, Wilcoxon signed-rank, 95% CI, Cohen's d).

### Result: no detectable effect

| Metric | Role | Δ mean (with − without) | 95% CI | Wilcoxon p | Read |
|---|---|---|---|---|---|
| pdm_score (overall) | primary | −0.0160 | [−0.0437, 0.0117] | 0.227 | n.s. |
| no_at_fault_collisions | target | −0.0090 | [−0.0421, 0.0241] | 0.581 | n.s. |
| time_to_collision_within_bound | target | −0.0150 | [−0.0595, 0.0295] | 0.508 | n.s. |
| ego_progress | check | −0.0036 | [−0.0065, −0.0008] | 0.013 | flagged |
| lane_keeping | check | 0.0240 | [−0.0009, 0.0488] | 0.059 | borderline |
| history_comfort | check | 0.0030 | [−0.0029, 0.0089] | 0.317 | n.s. |
| drivable_area_compliance | check | −0.0120 | [−0.0443, 0.0203] | 0.465 | n.s. |
| driving_direction_compliance | check | 0.0120 | [−0.0075, 0.0315] | 0.231 | n.s. |
| traffic_light_compliance | check | 0.0000 | no variance | — | n.s. |

Near-collision subset (nearest agent ≤15m, n=230): Δ = −0.0134, 95% CI [−0.0506, 0.0238], Wilcoxon p = 0.469 — same null pattern.

Tool-invocation rate when offered: **97.3%**. Non-responses: 0/668. So this isn't a case of the tool
going unused — it engaged with it almost every time and still landed on effectively the same
trajectory choices as when it had to derive distance/closing-speed itself. Across nine outcome
measures, only `ego_progress` crosses p < 0.05, and it's a small effect (−0.0036) on a
specificity-check metric, not one of the two pre-registered safety targets — with nine comparisons
run, one marginal hit is close to what chance alone would produce.

## Experiment 2: why no effect? Mining the without-tool transcripts

A null result on experiment 1 is consistent with two very different mechanisms: (a) the model was
already deriving accurate distance/TTC numbers on its own, so the tool added nothing new; or (b) the
decision itself (pick 1 of 8 pre-filtered candidates) is coarse enough that numeric precision rarely
changes which one looks best, regardless of accuracy. These have opposite implications, so all 334
without-tool transcripts were mined for two things: whether the model ever committed to an explicit
numeric distance/TTC for the road user it treated as most relevant, and — when it did — how that
number compared to the deterministic ground truth (`tool.nearest_agent_ttc`, the exact function the
tool calls server-side, computed independently of any transcript).

Extraction used a separate structured LLM call per transcript (forced tool call, same
enum-constrained-output pattern as the harness itself) rather than regex, since a first-pass
inspection showed reasoning is one long multi-paragraph block per turn — not reliably line-parseable.

### Coverage: explicit numbers are the exception, not the rule

| | Distance | TTC |
|---|---|---|
| Explicitly stated | 167/334 (50.0%) | 135/334 (40.4%) |

Half the time, the model made its choice without ever committing to a specific distance number for
the nearest agent at all — reasoning qualitatively ("there's a vehicle nearby," "clear on the right")
rather than numerically.

### Accuracy, when a number was given: poor

| | Distance | TTC |
|---|---|---|
| Median absolute error | 6.7 m | 1.14 s |
| Median relative error | ~99.5% | — |
| Within a tight tolerance (2m / 1s) | 23/167 (13.8%) | 52/113 (46.0%) |
| Correlation with ground truth | r = 0.53 | r = 0.36 |

167 has a typo-adjacent asymmetry worth flagging: 135 transcripts stated a TTC, but only 113 of those
had a defined ground-truth TTC to compare against (the rest — 22 of 135, 16% — stated a specific
collision countdown for a scenario where the deterministic tool says no agent is actually on a
closing path within the horizon at all).

**Neither original hypothesis survives cleanly.** It isn't (a): median distance error is ~100% of
the true value, so self-derived numbers are not quietly accurate. But it also isn't a simple version
of (b) either, because if precision genuinely didn't matter for *any* reason, accuracy shouldn't
predict anything about outcomes — and it doesn't, which is itself the finding (see below).

### Does self-estimate accuracy predict outcome quality? No — and that's the real finding

Joining the mined estimates back to experiment 1's per-token scores:

- **Scenes where the model stated an explicit number vs. didn't**: mean Δpdm_score −0.0174 (n=175)
  vs. −0.0144 (n=159) — statistically indistinguishable (Mann-Whitney p=0.858). Committing to a
  number doesn't correlate with the tool mattering more or less.
- **Self-estimate error vs. the tool's effect (Δpdm_score) for that same scene**: Pearson r=0.002
  (p=0.98), Spearman r=0.012 (p=0.87). Essentially zero. If the tool were rescuing scenes where the
  model's own arithmetic was worst, this correlation would be strongly negative (bigger error →
  bigger with-minus-without gain). It isn't.
- **Self-estimate error vs. the without-condition's own score directly** (not the delta — does being
  wrong simply hurt, tool or no tool?): r=0.004 (p=0.96). Also nothing.

So: whether the model gives a precise number, a wildly wrong one, or no number at all, outcome
quality on this task is statistically unaffected. This is a more specific and more useful finding
than a bare null — it says the discrete 8-candidate selection appears to be driven by qualitative
scene structure (which side has traffic, is anything very close, which direction is clear) rather
than by the kind of precise arithmetic a tool is built to supply, which is why *supplying* accurate
arithmetic via the tool has nothing to grab onto.

The earlier suspicious-precision regex heuristic (501 flagged lines in the without-tool transcripts)
is now superseded by this analysis and should be dropped from the final writeup — it was mostly
flagging the model quoting candidate labels verbatim, not fabricated sensor precision; the LLM-based
extraction above is the reliable version of the same question.

## Interpretation and applicability

For anyone building an LLM-based decision layer over a pre-filtered candidate set (as opposed to
free-form continuous control): this is evidence against reflexively instrumenting the model with a
bespoke tool for every derived kinematic quantity. The tool call is not free — it adds a synchronous
round trip (several with-tool calls were *slower* than their without-tool counterpart on the same
scene, not faster) and a larger action surface — and here it bought nothing measurable, despite near-
universal adoption when offered. The likely reason is specific and mechanistic, not just "LLMs are
fine at this": the decision is coarse (8 discrete, already-filtered options) relative to the noise in
the model's own numeric reasoning, so precision improvements don't have room to change the answer.

That mechanism claim predicts where the result *should* break, which is the natural next step rather
than a vague "more research needed": a harder discrimination regime — denser or more closely-spaced
candidates, or continuous control instead of discrete selection — should be where tool-supplied
precision starts to earn its keep. Testing that would convert this from a single null point into a
characterization of *when* tool access matters, which is the more publishable shape of this project.
A cheaper generalization check worth doing first: rerun the same 334-scene ablation on a second,
weaker model, since a null on one strong model doesn't establish that this isn't just about
`deepseek-v4-flash` specifically being unusually good at qualitative (if not quantitative) scene
reasoning.

## Operational timeline

- **07-22, evening** — Harness built. Three parallel code audits caught real bugs pre-data-collection,
  most importantly that the "raw" agent table was silently showing the tool's own pre-computed
  distance/closing-speed, which would have collapsed the WITH/WITHOUT distinction.
- **07-22 → 07-23, overnight** — Autonomous run launched. Mandated manual transcript read caught a
  factual error in the system prompt (claimed road-user velocity was ego-relative; it's actually
  each agent's own absolute velocity). Per the pre-registered mid-run-fix rule, the 34 pairs
  collected under the wrong prompt were archived (`results/archived_wrong_velocity_prompt_run/`)
  and the run restarted clean.
- **07-23, early hours** — Repeated T7 disconnects; added network timeout/retry hardening.
- **07-23, ~05:30–10:30** — Host machine rebooted outright overnight; no process-level safeguard
  survives that. Run sat idle ~5 hours before being noticed.
- **07-23, through the day** — Relaunched repeatedly around further T7 disconnects (drive travels
  with the user). A macOS launchd auto-restart service was set up and approved but turned out to
  silently crash-loop (612 failed spawns, exit 78) — abandoned in favor of a plain background
  process, restarted by hand each time.
- **07-24, 08:40** — Experiment 1 completes. 334/334, zero non-responses, ledger intact throughout.
- **07-24, 11:37–17:44** — Experiment 2 (transcript mining) runs: 334/334 extraction calls, zero
  failures, ~6 hours unattended.

## Where this leaves things

Both datasets are complete and clean. On this sample, the tool does not measurably change trajectory
choice, and the mined transcripts show why: outcome quality is decoupled from the precision of the
model's own distance/TTC reasoning, whether or not it has tool access. No writeup/paper draft has
been produced — per standing instruction this was deliberately held until the experiments were
genuinely finished, and they now are. This report is the complete, real result set to write from.

**Data locations:**
- Main results ledger: `/Volumes/T7/oton/results/experiment_results.csv` (668 rows)
- Re-scored paired table: `/Volumes/T7/oton/results/analysis_paired_table.csv`
- Transcript-mining results: `/Volumes/T7/oton/results/transcript_precision_analysis.csv`
- Transcripts: `/Volumes/T7/oton/transcripts/`
- Archived pre-fix batch: `/Volumes/T7/oton/results/archived_wrong_velocity_prompt_run/`
- Full analysis output: `/Volumes/T7/oton/results/final_analysis_output.txt`
