# AutoRole Operating Rules

## Scope

AutoRole studies homogeneous nRF52840 sensor nodes that share one deployable local model but can
differentiate their persistent resource state and fast actions from local observations, causal
messages and recurrent state. The active work is fixed-node sensing and collaboration, not robots.
Nodes have no per-node trainable weights; node differences must come from causal state and inputs.

The target contribution is an end-to-end evidence chain, not a collection of isolated oracle,
training or firmware wins. A state is called a **role** only when persistence, specialization,
behavioral causality and additional system value are all measured against a matched direct
controller. Otherwise call it adaptive resource control.

## Execution priorities

- Code and decisive experiments come first. Aim for at least 70% of effort on implementation and
  actual evaluation; routine governance and reproduction preparation should stay below 10%.
- Use one physical/task definition across baselines, teachers, students, Q7 runtime and HIL.
- Diagnose in this order: future information, causal global observability, H-hop information,
  legal-local capacity/training, quantization/runtime, then hardware.
- Use CTDE or MARL only after a same-information causal reference demonstrates sequential value.
- Stop a weak mechanism instead of lowering thresholds or sweeping adjacent hyperparameters.
- Hardware is downstream of an admitted software candidate. PPK2 and board wiring require explicit
  owner approval at the time of the physical action.

## Experiment records

`EXPERIMENT_INDEX.jsonl` is the only experiment/terminal ledger. Every retained run has one JSON
object containing, when applicable:

- `id`, `date`, `status`, `evidence_class`;
- config/contract path and Git commit;
- task, topology and transport seeds;
- exact command;
- concise result summary and claim boundary;
- raw-result path and SHA-256;
- opened/closed evaluation roster and hardware use.

Exploration needs no additional contract chain. A confirmatory or once-only evaluation may freeze
one recipe and one access marker, but it must still collapse to one index row. An ID with terminal
status is never reused; a materially new experiment receives a new descriptive ID.

## Evidence discipline

- Report positive and negative evidence. Never relabel infrastructure smoke, future-aware oracle,
  synthetic transport, virtual topology or retrospective analysis as deployable performance.
- Decisions use subject/episode/topology units, matched schedules and complete relevant work axes.
- Data normalization, split membership and causal time cuts are fit on allowed training data only.
- Keep raw results and hashes. Generated caches, builds and third-party raw archives stay outside
  Git.
- Public datasets need pinned source identity and license/usage terms before scientific use.
- WESAD is authorized only for research/non-commercial use and every resulting artifact or
  publication must include the official required attribution/citation.

## Engineering discipline

- Hand-written files should stay near 500 lines; 600 lines triggers a responsibility review.
- Prefer fast deterministic tests, then a bounded integration smoke, then long experiments.
- Numerical/tests default to one thread. Builds use at most two jobs. Keep the workstation
  responsive.
- `make check` is the normal host gate; `make test-full` is an explicit broad regression, not a
  default startup tax.
- Use `apply_patch` for source edits. Preserve unrelated dirty changes and make destructive cleanup
  recoverable before executing it.
- Inspect `git status` at every milestone. Remove temporary tests, duplicate documents and obsolete
  one-shot drivers after their evidence is indexed.

## Authority boundaries

Proceed autonomously on ordinary engineering, public downloads covered by recorded terms, data
processing, simulation and software experiments. Ask only for credentials, irreversible external
operations, physical wiring/power actions, or a deletion that may remove unmerged human work.

Commits use the existing verified human Git identity. Never install or invent an agent identity and
never add AI co-author trailers.
