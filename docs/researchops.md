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
is independently maintained (`4f5b501` at inspection); the enabled plugin cache is
`2.1.0+codex.20260908084806`. Both and global settings are preserved; neither supplies
the project Skill links. The project overlay disables this duplicate plugin only in AutoRole;
its cached Skill catalog otherwise duplicates seven local entries and advertises the old router.
Its native hook also respects the local `.researchops/runtime/behavior/config.json` off-switch
(`{"mode":"off","audit":"none"}`), which prevents duplicate prompt injection and audit writes.
This is an ignored installation setting, not a research state or additional evidence ledger.

## Install or repair

From the adaptation checkout, run:

```bash
python3 -m rops install --target codex --scope project --project /home/dodo/projects/AutoRole \
  --mode link --skills research-program-orchestrator,research-discovery,research-route-evaluator,experimental-research,research-engineering,research-validation,research-writing,research-communication,software-development,project-hygiene,hardware-experiment-loop
python3 -m rops doctor --target codex --project /home/dodo/projects/AutoRole
```

Explicit Skill selection avoids the default routed preset and its automatic Behavior Runtime.
Keep the source checkout available for the links. A new Codex session can discover these Skills;
the current session can read the installed paths directly and follow them immediately.
On repair, preserve the project plugin exclusion and hook off-switch; do not reinstall upstream
over the adapted checkout. Other projects' plugin behavior remains unchanged.

## Operating choices

- Reuse scoped user authority; internal software checkpoints use self-review and continue.
- Preserve independent-reproduction labels, frozen data boundaries and physical safeguards.
- Root model/provider/effort remain global. The owner now authorizes native child capability
  tiers; this supersedes the earlier prohibition on child overrides. ResearchOps's
  `adaptive-agent-orchestration`, Model Intelligence and provider gateways remain outside this
  project's execution path. Their shared source and user provider profiles are not deleted.
- Read only the Skill/reference needed for the active task. Its outputs go into current project
  records, not another contract, receipt, archive or approval tree.
- Simulator UI remains a local project implementation; external Sites deployment needs that
  specific request. This integration does not alter globally installed Sites/Visualize plugins.

The current `AGENTS.md` defines ordinary research-branch push authority. Remote release,
force-push/deletion, paid services and physical actions keep their specific approval boundaries.

## Native capability overlay

Current catalog mappings (2026-09-08), not permanent role identities:

| Capability | Current selection | Work |
|---|---|---|
| High-value reasoning | Host root: Astra/high | Research validity, architecture, hard diagnosis, synthesis |
| Medium execution | `bounded_worker`: Terra/medium | Bounded implementation/debugging, risk-driven review |
| Routine execution | Child default: Luna/low | Repository mapping, tests, logs, bounded collection |

`.codex/config.toml` sets the routine default, three concurrent children, depth one, and the
project-only duplicate-plugin exclusion. It does not override root model or permissions.
`.codex/agents/bounded_worker.toml` is an on-demand native role, not an always-running agent.
On hosts exposing only model overrides (including this session's collaboration wrapper), pass
the mapped model/effort explicitly with `fork_turns="none"`; role files are not selected by name
through that wrapper. New sessions load the defaults; this existing session uses explicit
overrides, not a hot-reloaded tool schema. Children still receive host/system/project instructions.
The global root remains unchanged; neither model prices nor Codex quota savings are guaranteed.

On a model-availability error, inspect `codex debug models` (filter the JSON; do not dump its
large embedded prompts) and intersect visible models with the host's spawn choices. Retry once
with the least-cost adequate available model/effort; disclose fallback. If none is suitable,
continue locally. Do not switch provider, install a router, or block independent work.
Refresh these mappings when availability changes, not on every task. Keep trivial work local.
The role inherits host permissions; file ownership is procedural, not a security sandbox.
Untrusted-code execution needs an actually enforced isolation boundary, not a reviewer persona.

Reference reviewed: [Astra/Luna orchestrator](https://github.com/donvito/codex-astra-luna-orchestrator)
at `f1de1b8729c8ccfb7978321b4764c58bd34c8493`; no setup script was run. Adopted bounded
context/ownership, not its mandatory fan-out, fixed Astra reviewer or copied root configuration.
Native format: [official subagents documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents).

## Bounded verification (2026-09-08)

CLI and running App Server: `0.153.4`. `app-server --stdio --strict-config` plus `config/read`
loads the project layer without warnings and retains global Astra/high. Native multi-agent
is enabled; wrapper children actually used Luna/low, Astra/high and Terra/medium (session
`turn_context`, not self-report). All inherited `danger-full-access` in this host session.
ResearchOps doctor: 11 links healthy; `rops validate --smoke` passes. Its four native hook
events return only event envelopes, with no injected instructions, denials or audit writes.
The duplicate plugin is now excluded, avoiding those no-op calls in fresh project sessions.
Project-native install smoke and temporary package build pass; the packaging command's generated
release report was restored, not added to this change. Project focused checks: 23 passed in
1.23 s (hygiene, causal mesh, runtime accounting and covariance-factorial unit checks).
`codex doctor` loads config successfully; its `TERM=dumb` terminal failure and 4.92 GB shared
rollout-store note are host conditions, not configuration errors. No shared sessions were deleted.

Entry size: AGENTS 79 → 77 lines; guide plus current state is 249 lines. With identical current
guide/prompt, `codex debug prompt-input` renders 24,083 → 21,126 text characters after suppressing
the duplicate catalog (−12.3%; characters, not billed tokens). ResearchOps catalog entries fall
15 → 7; all 11 local Skill links remain healthy (four are explicit/on-demand). No Skill body grew.

Identical bounded suite-mapping/5-test audit before catalog deduplication, fresh child contexts,
both correct:

| Execution component | Input / cached input tokens | Output | Total tokens | Wall time |
|---|---:|---:|---:|---:|
| Astra/high | 76,912 / 42,880 | 630 | 77,542 | 37.38 s |
| Luna/low | 107,469 / 98,048 | 1,207 | 108,676 | 43.73 s |

Source: local Codex rollouts `01a08141-f28b-7d21-b3a4-45f90401b1a0` (Astra) and
`01a08142-287a-7ac3-94e7-18cf07292f76` (Luna), last cumulative token event and session timestamps.
Cached input is a subset of input, not an additional charge here. This compares execution
components, NOT an end-to-end savings benchmark: root coordination is excluded, cache states
differ, one sample cannot predict quota. Luna used 40.2% more total tokens and 17.0% more time.
Its execution displaced strong-model work, but total/quota savings are unproven. Consequently
AGENTS keeps single fast tests/known command batches local and delegates substantial independent
work, batching routine checks. No compulsory fan-out or duplicate review was introduced.
