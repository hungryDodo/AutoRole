# Current Task

The current experimental series is closed and paused for owner review.

The last bounded task, `persistent_signed_causal_kernel_filter_train_v1`, ran its train-only tune
exactly once. The fit-selected `gaussian_sigma12m_q12` decoder improved the exact same legal-local
trace over sample-hold by `36.961%` in aggregate and improved task loss versus the strongest
whole-arm references by `27.701%`. It nevertheless passed only `1/2` tune cases: aggregate sensing,
compute, listening, idle-listen and prediction-age guards failed. The terminal decision is
`STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM`.

The result is bound in `EXPERIMENT_INDEX.jsonl` and independently reproduced from its raw rows.
The six-case admission roster remains pending/false and unopened. Do not start a new experiment,
learner, fresh evaluation, Q7 continuation or hardware action until the owner gives new direction.
