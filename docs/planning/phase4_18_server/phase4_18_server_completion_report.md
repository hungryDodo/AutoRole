# Phase 4.18 Server Completion Report

This batch replaces fake PASS with explicit PASS/CHECKPOINT/BLOCKED semantics.

COMPILED is not PASS.
CODE_READY is not PASS.
SCRIPT_READY is not PASS.
STAGED is not PASS.
LOOPBACK is not real-node evidence.
A command without logs is not evidence.
A timeout without process/GPU/memory diagnostics is not root-cause analysis.
If the main path is not unblocked within the diagnostic timebox, switch to fallback for this batch.
Do not block independent lanes on the main path.
If any push gate passes, push is mandatory.
"user should run this" is failure.
