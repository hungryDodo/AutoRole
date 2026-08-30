# Evidence Registry Scope

`registry.json` is a retained historical bundle for six curated *key evidence* records. Its
`autorole_key_evidence` ID and successful schema/local-hash validation mean only that those six
declarations are internally consistent. It is not an exhaustive catalog and is not an execution
gate.

`EXPERIMENT_INDEX.jsonl` is the repository's only current experiment and terminal ledger. New
retained evidence must be recorded there with its actual artifact paths, SHA-256 values, sizes,
status and claim boundary. Presence in this historical registry, `.researchops`, or the filesystem
does not by itself make an artifact paper-eligible.

`.researchops/state/evidence/ledger.json` is an older noncanonical dashboard-state file. Preserve it
as provenance, but do not use it as a complete project ledger or rewrite it to backfill history.
