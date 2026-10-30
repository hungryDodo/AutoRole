# Evidence retention

## Single index

`EXPERIMENT_INDEX.jsonl` is the only active evidence ledger. Each JSONL row records a unique
evidence identity, date, class, lifecycle/status, plain-language conclusion, historical config
path and SHA-256, optional commit/command/seeds, and one or more raw artifacts with path, kind,
size, and SHA-256.

Positive, negative, failed, and read-only results are retained under the same schema. Historical
contracts and one-shot validators are not copied into the current tree: their path and hash stay
in the index, while their bytes remain recoverable from Git history. A current source register may
evolve at the same path; the validator then requires the row's exact old SHA to exist at that path
in reachable Git history instead of comparing it to the newer working-tree bytes.

## Raw stores

| Path | Contents | Git behavior |
|---|---|---|
| `artifacts/` | hardware captures, build reports, and measured traces | ignored |
| `outputs/` | compact results and read-only audits | ignored |
| `runs/` | training, evaluation, and simulator result trees | ignored |
| `data/` | selected local source/materialization evidence | ignored |
| `.researchops/` | legacy raw experiment state and receipts | ignored |

`.researchops` is a legacy local evidence directory. The separately installed ResearchOps Skills
reuse this index and the current state; they do not activate its old approval system.

`artifacts/` is not a compiler-build directory. Its 21 retained files (206,896 bytes) are one
WESAD adapter audit plus five nRF52840/PPK2 measurement bundles. Each power bundle keeps the
measured role-energy table together with its session manifest, capture-retention record, and
service-session report. These files are valuable because they connect later energy summaries to
the exact board-side capture and build context; deleting them would leave only derived numbers.
All 21 are referenced and hash-bound by the index, and there are no unindexed files in this
directory.

The validator reports current row/artifact counts. Ordinary Git clones may not contain ignored
raw files, so metadata validation and local-byte validation are separate.

A large run may bind its individual files through one retained file manifest containing each
path, byte count and SHA-256. The index binds that manifest and the principal results. Its
run-specific verifier must check every manifest entry; the generic index validator checks the
manifest's own bytes and does not recursively validate its entries. Exclude the manifest itself
and any live validation output explicitly, then regenerate and verify the final manifest after
all run files are terminal. This is a file inventory within one indexed experiment, not another
experiment ledger.

## Validation

Validate schema, IDs, hashes, sizes, and any locally present files:

```bash
uv run python scripts/evidence/validate_experiment_index.py
```

On the evidence workstation, require and hash every raw file:

```bash
uv run python scripts/evidence/validate_experiment_index.py \
  --require-local
```

The validator rejects duplicate JSON keys, duplicate IDs, unsafe paths, conflicting identities,
non-finite JSON, and artifacts outside the five retained stores.

## Finding evidence

Search the index instead of loading it in every agent session:

```bash
rg -n 'persistent_signed|STOP_NO_TUNING|ppk2' EXPERIMENT_INDEX.jsonl
```

Then inspect only the matching row and named raw artifact. If a historical config or runner is
needed, recover its indexed path from the Git commit/history rather than recreating an archive in
the working tree.

## Retention rules

- Do not delete an indexed raw file until it has an independently verified backup or the owner
  explicitly accepts its loss.
- Do not create a parallel registry, terminal namespace chain, receipt tree, or derived summary
  index.
- New evidence within the authorized research loop adds one compact row and raw artifact bindings
  to this index. Use a distinct output path for reproduction; preserve the original result.
- A result file is evidence, not an instruction to rerun it. Closed and once-only boundaries are
  expressed by row lifecycle/status and the retained raw result.
- When a final aggregator fails after component proofs succeed, preserve its failed output
  and source. A separately versioned adapter may correct authentication or parsing while
  retaining the component bindings and frozen arithmetic; record that scope explicitly.
- A value-blind audit may retain compressed and decompressed station bytes to verify ZIP CRC
  while parsing only authorized metadata columns. Retention does not authorize weather analysis.
  Plaine Morte's clock row binds all 13 members, three initial TLS failures and recoveries, and
  an independent byte-level replay. Its zero overlap in reserved development dates rejects that
  task before weather access; it is not a negative adaptive-policy result.
