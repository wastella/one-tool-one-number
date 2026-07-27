This batch (34 calls, 17 in-band tokens x 2 conditions) was collected before
a bug fix to `harness.py`'s SYSTEM_PROMPT: it incorrectly told the model that
nearby road users' velocities were "relative to the ego vehicle," when
`annotations.velocity_3d` is actually each agent's own absolute velocity
(expressed along the ego's local axes, not ego-subtracted) -- see
tool.py's own `rel_vx = velocity[0] - ego_vx` computation, which only makes
sense under the "absolute velocity" reading.

Caught during Section 11.6's mandated manual transcript read: the model's
WITHOUT-condition reasoning on token 1a2a9699acac9d639 spent enormous effort
trying to reconcile why many stationary objects showed velocity (0, 0) under
the (wrong) "relative to ego" assumption, arriving at a confused, convoluted
interpretation, rather than the simple correct one ("velocity 0 = stationary
in the world").

Per Section 11.7 ("any prompt or logic change discovered as needed mid-run
should trigger a full restart from the Phase 4 pilot check, not a patch
applied partway through the scene set, to keep the paired comparison
clean"), this batch was archived rather than merged with corrected-prompt
data, and Phase 4 was restarted from scratch on the same 17 tokens.
