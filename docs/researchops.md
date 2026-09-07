# ResearchOps integration

AutoRole uses the owner's ResearchOps Toolkit in project-native mode. Installed Skills are
local links under `.agents/skills/`; the existing state, source register and evidence index
remain authoritative. This installation adds no managed runtime, hooks, model router or dashboard.

Source: https://github.com/hungryDodo/researchops-toolkit.git
Local checkout: `/home/dodo/projects/researchops-toolkit`
Adaptation branch: `adapt/autorole-native-workflow-20260907`
Adaptation commit: `71d4c86` (local; not published to the plugin remote).
Workflow: `docs/project-native-workflow.md` in that checkout.

The personal-marketplace checkout under `projects/researchops/` was concurrently updated to
`675dfeb` and enabled globally by another process. Those changes and global settings were
preserved; it is not the source of these project Skills. Use the explicit project Skill paths.
Its native hook respects the local `.researchops/runtime/behavior/config.json` off-switch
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
On reinstall, preserve the local hook off-switch above if the native plugin is globally enabled.

## Operating choices

- Reuse scoped user authority; internal software checkpoints use self-review and continue.
- Preserve independent-reproduction labels, frozen data boundaries and physical safeguards.
- Follow the global Codex model/provider/effort configuration unchanged. Do not install or invoke
  `adaptive-agent-orchestration`, model benchmarks, provider gateways or native agent overrides.
- Read only the Skill/reference needed for the active task. Its outputs go into current project
  records, not another contract, receipt, archive or approval tree.
- Simulator UI remains a local project implementation; external Sites deployment needs that
  specific request. This integration does not alter globally installed Sites/Visualize plugins.

The current `AGENTS.md` defines ordinary research-branch push authority. Remote release,
force-push/deletion, paid services and physical actions keep their specific approval boundaries.
