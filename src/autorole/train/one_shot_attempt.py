"""Durable, fail-closed receipts for one-shot research executions.

The permanent state is represented by an immutable ``started`` receipt and an
optional immutable terminal receipt.  This avoids rewriting evidence in place:
a process crash leaves ``started`` behind, and a later call to ``begin_attempt``
must refuse the already-consumed path.

Publication inherits ``single_writer_linkat_linearization_v1`` from
``AnchoredEvidenceFile``.  It does not claim protection from an arbitrary
same-UID namespace mutator after the no-replace link linearization point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
    canonical_sha256,
    read_json,
)


START_SCHEMA = "autorole.one-shot-attempt-started.v1"
TERMINAL_SCHEMA = "autorole.one-shot-attempt-terminal.v1"
THREAT_MODEL = "single_writer_linkat_linearization_v1"
_TERMINAL_STATES = {"terminal_success", "terminal_failure"}


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_commit(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) in (40, 64)
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True)
class AttemptBindings:
    """Immutable authority and runner identity for exactly one attempt."""

    plan_sha256: str
    source_snapshot_sha256: str
    approval_sha256: str
    commit_sha: str
    runner_id: str

    def validated(self) -> dict[str, str]:
        values = {
            "plan_sha256": self.plan_sha256,
            "source_snapshot_sha256": self.source_snapshot_sha256,
            "approval_sha256": self.approval_sha256,
            "commit_sha": self.commit_sha,
            "runner_id": self.runner_id,
        }
        if not all(
            _is_sha256(values[key])
            for key in ("plan_sha256", "source_snapshot_sha256", "approval_sha256")
        ):
            raise ValueError("one-shot attempt SHA binding is invalid")
        if not _is_commit(self.commit_sha):
            raise ValueError("one-shot attempt commit binding is invalid")
        if (
            not isinstance(self.runner_id, str)
            or not self.runner_id
            or self.runner_id != self.runner_id.strip()
            or len(self.runner_id) > 256
            or not all(character.isprintable() for character in self.runner_id)
        ):
            raise ValueError("one-shot attempt runner binding is invalid")
        return values


@dataclass(frozen=True)
class ResultBinding:
    """Exact published result consumed by a successful terminal receipt."""

    path: str
    file_sha256: str
    canonical_result_sha256: str

    def validated(self) -> dict[str, str]:
        if (
            not isinstance(self.path, str)
            or not self.path
            or Path(self.path).as_posix() != self.path
            or self.path.endswith(".attempt.json")
            or self.path.endswith(".attempt.terminal.json")
        ):
            raise ValueError("one-shot result path binding is invalid")
        if not _is_sha256(self.file_sha256) or not _is_sha256(
            self.canonical_result_sha256
        ):
            raise ValueError("one-shot result hash binding is invalid")
        return {
            "path": self.path,
            "file_sha256": self.file_sha256,
            "canonical_result_sha256": self.canonical_result_sha256,
        }

    @classmethod
    def from_mapping(cls, value: object) -> "ResultBinding":
        if not isinstance(value, Mapping) or set(value) != {
            "path", "file_sha256", "canonical_result_sha256",
        }:
            raise ValueError("one-shot result binding fields are invalid")
        try:
            binding = cls(**dict(value))
        except TypeError as error:
            raise ValueError("one-shot result binding fields are invalid") from error
        binding.validated()
        return binding


def _controlled_identifier(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 64
        and value[0] in "abcdefghijklmnopqrstuvwxyz"
        and all(character in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in value)
    )


@dataclass(frozen=True)
class FailureBinding:
    """Controlled failure classification; arbitrary exception text is forbidden."""

    failure_stage: str
    failure_type: str

    def validated(self) -> dict[str, str]:
        if not _controlled_identifier(
            self.failure_stage
        ) or not _controlled_identifier(self.failure_type):
            raise ValueError("one-shot failure binding is invalid")
        return {
            "failure_stage": self.failure_stage,
            "failure_type": self.failure_type,
        }

    @classmethod
    def from_mapping(cls, value: object) -> "FailureBinding":
        if not isinstance(value, Mapping) or set(value) != {
            "failure_stage", "failure_type",
        }:
            raise ValueError("one-shot failure binding fields are invalid")
        try:
            binding = cls(**dict(value))
        except TypeError as error:
            raise ValueError("one-shot failure binding fields are invalid") from error
        binding.validated()
        return binding


@dataclass(frozen=True)
class AttemptState:
    status: str
    bindings: AttemptBindings
    binding_sha256: str
    receipt_sha256: str
    terminal_sha256: str | None
    result: ResultBinding | None
    failure: FailureBinding | None


def _terminal_relative(relative: str | Path) -> str:
    path = Path(relative)
    suffix = ".attempt.json"
    if not path.name.endswith(suffix) or path.name == suffix:
        raise ValueError("one-shot attempt path must end in canonical .attempt.json")
    prefix = path.name[: -len(suffix)]
    return path.with_name(f"{prefix}.attempt.terminal.json").as_posix()


def _started_payload(bindings: AttemptBindings) -> dict[str, object]:
    values = bindings.validated()
    return {
        "schema": START_SCHEMA,
        "status": "started",
        "threat_model": THREAT_MODEL,
        "bindings": values,
        "binding_sha256": canonical_sha256(values),
    }


def _validate_started(
    document: Mapping, evidence: Mapping[str, object]
) -> tuple[AttemptBindings, str]:
    required = {"schema", "status", "threat_model", "bindings", "binding_sha256"}
    values = document.get("bindings")
    if (
        set(document) != required
        or document.get("schema") != START_SCHEMA
        or document.get("status") != "started"
        or document.get("threat_model") != THREAT_MODEL
        or not isinstance(values, Mapping)
        or set(values)
        != {
            "plan_sha256", "source_snapshot_sha256", "approval_sha256",
            "commit_sha", "runner_id",
        }
    ):
        raise ValueError("one-shot attempt started receipt is invalid")
    try:
        bindings = AttemptBindings(**dict(values))
    except TypeError as error:
        raise ValueError("one-shot attempt binding fields are invalid") from error
    canonical = bindings.validated()
    binding_sha256 = canonical_sha256(canonical)
    if document.get("binding_sha256") != binding_sha256:
        raise ValueError("one-shot attempt binding hash changed")
    receipt_sha256 = evidence.get("sha256")
    if not _is_sha256(receipt_sha256):
        raise ValueError("one-shot attempt receipt hash is invalid")
    return bindings, binding_sha256


def _optional_json(
    root: Path, relative: str
) -> tuple[dict, dict[str, object]] | None:
    try:
        return read_json(root, relative)
    except ValueError as read_error:
        with AnchoredEvidenceFile(root, relative) as evidence:
            try:
                evidence.require_absent()
            except ValueError:
                raise read_error
        return None


def _validate_terminal(
    document: Mapping,
    evidence: Mapping[str, object],
    *,
    bindings: AttemptBindings,
    binding_sha256: str,
    receipt_sha256: str,
    root: Path,
) -> tuple[str, ResultBinding | None, FailureBinding | None]:
    status = document.get("status")
    common = {
        "schema", "status", "threat_model", "attempt_receipt_sha256",
        "binding_sha256", "runner_id",
    }
    if (
        set(document) not in (common | {"result"}, common | {"failure"})
        or document.get("schema") != TERMINAL_SCHEMA
        or not isinstance(status, str)
        or status not in _TERMINAL_STATES
        or document.get("threat_model") != THREAT_MODEL
        or document.get("attempt_receipt_sha256") != receipt_sha256
        or document.get("binding_sha256") != binding_sha256
        or document.get("runner_id") != bindings.runner_id
        or not _is_sha256(evidence.get("sha256"))
    ):
        raise ValueError("one-shot attempt terminal receipt is invalid")
    if status == "terminal_success" and set(document) == common | {"result"}:
        result = ResultBinding.from_mapping(document["result"])
        _verify_result(root, result)
        return status, result, None
    if status == "terminal_failure" and set(document) == common | {"failure"}:
        failure = FailureBinding.from_mapping(document["failure"])
        return status, None, failure
    raise ValueError("one-shot attempt terminal payload disagrees with status")


def _verify_result(root: Path, binding: ResultBinding) -> None:
    values = binding.validated()
    document, evidence = read_json(root, values["path"])
    claimed = document.get("result_sha256")
    body = dict(document)
    body.pop("result_sha256", None)
    if (
        evidence.get("sha256") != values["file_sha256"]
        or claimed != values["canonical_result_sha256"]
        or canonical_sha256(body) != values["canonical_result_sha256"]
    ):
        raise ValueError("one-shot published result binding changed")


def inspect_attempt(
    root: Path,
    relative: str | Path,
    *,
    expected_bindings: AttemptBindings | None = None,
) -> AttemptState:
    """Reopen permanent receipt files and verify their content hashes."""

    relative_string = Path(relative).as_posix()
    terminal_relative = _terminal_relative(relative_string)
    started, started_evidence = read_json(root, relative_string)
    bindings, binding_sha256 = _validate_started(started, started_evidence)
    if expected_bindings is not None and bindings != expected_bindings:
        raise ValueError("one-shot attempt binding differs from consumer expectation")
    receipt_sha256 = str(started_evidence["sha256"])
    terminal = _optional_json(root, terminal_relative)
    if terminal is None:
        return AttemptState(
            status="started",
            bindings=bindings,
            binding_sha256=binding_sha256,
            receipt_sha256=receipt_sha256,
            terminal_sha256=None,
            result=None,
            failure=None,
        )
    terminal_document, terminal_evidence = terminal
    status, result, failure = _validate_terminal(
        terminal_document,
        terminal_evidence,
        bindings=bindings,
        binding_sha256=binding_sha256,
        receipt_sha256=receipt_sha256,
        root=root,
    )
    return AttemptState(
        status=status,
        bindings=bindings,
        binding_sha256=binding_sha256,
        receipt_sha256=receipt_sha256,
        terminal_sha256=str(terminal_evidence["sha256"]),
        result=result,
        failure=failure,
    )


class AttemptSession:
    """Own the temporary lease for a newly published started receipt."""

    def __init__(
        self,
        root: Path,
        relative: str,
        bindings: AttemptBindings,
        receipt_sha256: str,
        evidence: AnchoredEvidenceFile,
        lease_name: str,
        lease_identity: tuple[int, int],
    ) -> None:
        self.root = root
        self.relative = relative
        self.bindings = bindings
        self.receipt_sha256 = receipt_sha256
        self._evidence = evidence
        self._lease_name = lease_name
        self._lease_identity = lease_identity
        self._active = True

    def __enter__(self) -> "AttemptSession":
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if not self._active:
            return
        try:
            failure = FailureBinding(
                failure_stage="attempt_scope",
                failure_type="exception" if exc_type is not None else "terminal_not_declared",
            )
            self.finish_failure(failure)
        except BaseException:
            self.release_lease()
            if exc_type is None:
                raise

    def release_lease(self) -> None:
        """Release temporary ownership without deleting permanent evidence.

        Calling this before a terminal receipt intentionally abandons the run in
        ``started``.  A later ``begin_attempt`` still fails closed.
        """

        if self._active:
            self._evidence.release_lease(self._lease_name, self._lease_identity)
            self._evidence.close()
            self._active = False

    def _finish(
        self,
        status: str,
        terminal_binding: ResultBinding | FailureBinding,
    ) -> AttemptState:
        if status not in _TERMINAL_STATES:
            raise ValueError("one-shot attempt terminal state is invalid")
        if not self._active:
            raise ValueError("one-shot attempt terminal state is already finalized")
        finalized = False
        try:
            current = inspect_attempt(
                self.root,
                self.relative,
                expected_bindings=self.bindings,
            )
            if current.receipt_sha256 != self.receipt_sha256:
                raise ValueError("one-shot attempt started receipt hash changed")
            if current.status != "started":
                raise ValueError("one-shot attempt terminal receipt already exists")
            if status == "terminal_success" and isinstance(
                terminal_binding, ResultBinding
            ):
                _verify_result(self.root, terminal_binding)
                terminal_key = "result"
            elif status == "terminal_failure" and isinstance(
                terminal_binding, FailureBinding
            ):
                terminal_binding.validated()
                terminal_key = "failure"
            else:
                raise ValueError("one-shot attempt terminal binding type is invalid")
            payload = {
                "schema": TERMINAL_SCHEMA,
                "status": status,
                "threat_model": THREAT_MODEL,
                "attempt_receipt_sha256": self.receipt_sha256,
                "binding_sha256": current.binding_sha256,
                "runner_id": self.bindings.runner_id,
                terminal_key: terminal_binding.validated(),
            }
            terminal_relative = _terminal_relative(self.relative)
            with AnchoredEvidenceFile(self.root, terminal_relative) as terminal:
                terminal.publish_json(payload)
            reopened = inspect_attempt(
                self.root,
                self.relative,
                expected_bindings=self.bindings,
            )
            if reopened.status != status:
                raise ValueError("one-shot attempt terminal state changed after publication")
            finalized = True
            return reopened
        finally:
            # A recoverable publication error must leave this session able to
            # publish a controlled failure terminal for the same attempt.
            if finalized:
                self.release_lease()

    def finish_success(self, result: ResultBinding) -> AttemptState:
        return self._finish("terminal_success", result)

    def finish_failure(self, failure: FailureBinding) -> AttemptState:
        return self._finish("terminal_failure", failure)


def begin_attempt(
    root: Path, relative: str | Path, bindings: AttemptBindings
) -> AttemptSession:
    """Publish ``started`` durably before the caller may access sealed inputs."""

    payload = _started_payload(bindings)
    relative_string = Path(relative).as_posix()
    terminal_relative = _terminal_relative(relative_string)
    evidence = AnchoredEvidenceFile(root, relative_string)
    lease_name: str | None = None
    lease_identity: tuple[int, int] | None = None
    try:
        evidence.require_absent()
        with AnchoredEvidenceFile(root, terminal_relative) as terminal:
            terminal.require_absent()
        lease_name, lease_identity = evidence.acquire_lease()
        evidence.require_absent()
        with AnchoredEvidenceFile(root, terminal_relative) as terminal:
            terminal.require_absent()
        evidence.publish_json(payload)
        state = inspect_attempt(root, relative_string, expected_bindings=bindings)
        if state.status != "started":
            raise ValueError("one-shot attempt did not reopen as started")
        return AttemptSession(
            root,
            relative_string,
            bindings,
            state.receipt_sha256,
            evidence,
            lease_name,
            lease_identity,
        )
    except BaseException:
        if lease_name is not None and lease_identity is not None:
            evidence.release_lease(lease_name, lease_identity)
        evidence.close()
        raise


__all__ = [
    "AttemptBindings", "AttemptSession", "AttemptState", "FailureBinding",
    "ResultBinding", "START_SCHEMA", "TERMINAL_SCHEMA", "THREAT_MODEL",
    "begin_attempt", "inspect_attempt",
]
