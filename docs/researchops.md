# ResearchOps integration

AutoRole uses the owner's ResearchOps Toolkit in project-native mode. Installed Skills are
local links under `.agents/skills/`; the existing state, source register and evidence index
remain authoritative. ResearchOps adds no managed runtime, model router or dashboard here;
the project `.codex/` overlay delegates execution using Codex's native agents.

Source: https://github.com/hungryDodo/researchops-toolkit.git
Local checkout: `/home/dodo/projects/researchops-toolkit`
Adaptation branch: `adapt/autorole-native-workflow-20260907`
Adaptation base: `71d4c86`; local working-tree changes take precedence over this commit.
Workflow: `docs/project-native-workflow.md` in that checkout.

The personal-marketplace checkout under `projects/researchops/researchops-toolkit-github/`
is independently maintained (`4f5b501` at inspection); the globally enabled plugin cache is
`2.1.0+codex.20260908084806`. Both and global settings are preserved; neither supplies
the project Skill links. The project overlay disables this duplicate plugin only in AutoRole;
its cached Skill catalog otherwise duplicates seven local entries and advertises the old router.
The local `.researchops/runtime/behavior/config.json` requests `{"mode":"off","audit":"none"}`.
Do not treat it as a version-independent no-write guarantee: the adapted checkout has emitted
metadata-only audit lines in a temporary-project check. The project plugin exclusion prevents
the duplicate project plugin path from loading. Host-installed hooks can still emit metadata;
off/audit-none is non-enforcing, not a no-execution or no-write guarantee. This installation
setting is not an evidence ledger.

## Install or repair

This project is already enabled. Start with the read-only doctor; do not reinstall to activate
dispatch. Only repair missing links from the adaptation checkout when actually needed:

```bash
python3 -m rops doctor --target codex --project /home/dodo/projects/AutoRole
```

Run `rops` from `/home/dodo/projects/researchops-toolkit`, not AutoRole:
the project uses linked Skills, not a globally installed Python module.

For link repair, use the existing `.agents/skills/.researchops-install.json` selection,
not a default routed preset that enables the automatic Behavior Runtime.
Keep the source checkout available for the links. A new Codex session can discover these Skills;
the current session can read the installed paths directly and follow them immediately.
On repair, preserve the project plugin exclusion and hook off-switch; do not reinstall upstream
over the adapted checkout. Other projects' plugin behavior remains unchanged.

## Operating choices

- Reuse scoped user authority; internal software checkpoints use self-review and continue.
- Preserve independent-reproduction labels, frozen data boundaries and physical safeguards.
- The project pins Astra/medium as its control tier. Provider, approvals and permissions remain
  host-owned; child capability tiers are project-local. ResearchOps's
  `adaptive-agent-orchestration`, Model Intelligence and provider gateways remain outside this
  project's execution path. Their shared source and user provider profiles are not deleted.
- Read only the Skill/reference needed for the active task. Its outputs go into current project
  records, not another contract, receipt, archive or approval tree.
- Simulator UI remains a local project implementation; external Sites deployment needs that
  specific request. This integration does not alter globally installed Sites/Visualize plugins.

The current `AGENTS.md` defines ordinary research-branch push authority. Remote release,
force-push/deletion, paid services and physical actions keep their specific approval boundaries.

## Native capability overlay

Current catalog mappings (2026-09-21), not permanent role identities:

| Capability | Current selection | Work |
|---|---|---|
| High-value reasoning | Project root: Astra/medium | Research validity, architecture, hard diagnosis and synthesis; high/max only when needed |
| Read-only routine | `readonly_scout`: Luna/low | Exploration, evidence/log inspection and focused research |
| Routine execution | Child default: Luna/low | Small bounded work and test execution |
| Medium execution | `bounded_worker`: Terra/medium | Bounded implementation and local debugging |
| Consequential review | `critical_reviewer`: Astra/high | Difficult/high-risk review only; never a routine gate |

`.codex/config.toml` pins the control model/effort, lightweight defaults, three concurrent
children, depth one and the duplicate-plugin exclusion. It does not override provider, approval
or write permissions. Three capability roles consolidate the upstream explorer/worker/tester/
researcher/reviewer personas: a read-only scout, one bounded writer and an exceptional reviewer.
Task labels remain scopes, not more role files. Wrapper dispatch passes the mapped model/effort
explicitly because its API has no native role selector.

Quick recheck (no install, research run or global configuration change):

```bash
codex --version
codex debug models | python3 -c 'import json,sys; print([(m["slug"], m.get("default_reasoning_level")) for m in json.load(sys.stdin)["models"]])'
codex debug prompt-input '$astra-orchestrator: inspect one bounded scope without editing'
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_repository_hygiene.py -k native_codex
```

The rendered prompt confirms discovery, not execution. Verify a bounded spawn through host
model/effort metadata, not worker self-report. For strict App Server `config/read`, pass
`{"cwd":"/home/dodo/projects/AutoRole","includeLayers":true}`: without `cwd`, the response
can omit the project overlay even when the server was launched from the project directory.
The local overlay is ignored installation state; preserve it when transferring the project.

Reference reviewed: [Astra/Luna orchestrator](https://github.com/donvito/codex-astra-luna-orchestrator)
at `21710352ec201f8634874d8298e0eca694e298a8` (2026-09-21). It was cloned to a temporary
directory; no installer ran. The compact local Skill retains bounded dispatch and ownership,
while omitting mandatory fan-out, Luna/max defaults, compulsory review and permission changes.
ResearchOps links, hooks and local changes remain untouched.
Native format: [official subagents documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents).

## Validation and cost boundary

Validate with strict App Server `config/read` using project `cwd`, model-catalog inspection,
the native-overlay hygiene tests, ResearchOps doctor/smoke and one bounded lightweight child.
Verify child model/effort from session metadata, not self-report. `readonly_scout` and
`critical_reviewer` request read-only role defaults; live parent permission overrides can take
precedence, so their no-edit instructions remain part of the ownership boundary. The writer
inherits the host write boundary.
Existing sessions do not hot-reload project settings, so start a fresh root session to receive
the new control model. No runtime reinstall, research run or global configuration change is needed.

2026-09-21 result: Codex 0.153.4 strict `config/read` resolved Astra/medium, all three roles,
Luna/low defaults, depth one and three child slots without warnings; the local catalog contains
all configured models. ResearchOps doctor found all 11 links healthy and its full smoke passed;
the project plugin exclusion and behavior off-switch are unchanged. Prompt rendering discovers
both the dispatcher and ResearchOps Skills. Fresh bounded probes recorded Luna/low for upstream
exploration and Terra/medium for two local audits in their session metadata. This already-running
root remains on its launch-time model because project config is not hot-reloaded; a new root
resolves to the project's Astra/medium control tier. The collaboration wrapper inherits the
parent sandbox, so read-only scope there is procedural. Native roles request their configured
sandbox, but a live parent permission override can still supersede that default. This proves
capability use, not an end-to-end quota saving.

## Historical bounded cost comparison (2026-09-08)

One 2026-09-08 suite-mapping/5-test comparison found both paths correct:

| Execution component | Input / cached input tokens | Output | Total tokens | Wall time |
|---|---:|---:|---:|---:|
| Astra/high | 76,912 / 42,880 | 630 | 77,542 | 37.38 s |
| Luna/low | 107,469 / 98,048 | 1,207 | 108,676 | 43.73 s |

Source: local Codex rollouts `01a08141-f28b-7d21-b3a4-45f90401b1a0` (Astra) and
`01a08142-287a-7ac3-94e7-18cf07292f76` (Luna), last cumulative token event and session timestamps.
Cached input is a subset of input. This is not an end-to-end savings benchmark: root coordination
is excluded and cache states differ. Luna used 40.2% more total tokens and 17.0% more time in
that sample, so quota savings remain unproven. The policy therefore keeps tiny work local,
batches routine delegation and avoids compulsory fan-out or duplicate review.
