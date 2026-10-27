#!/usr/bin/env python3
"""One frozen 180--360 s DiPCo FIT PCM extension; no held-session access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time
import urllib.request

import numpy as np
import yaml

import collect_dipco_signal as signal
from autorole.data.bounded_http import hf_range_to_file
from autorole.data.dipco_signal import audit_mono_pcm16
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state


ROOT = signal.ROOT
CONFIG = ROOT / "configs/tasks/dipco_fit_extension_v1.yaml"
BASE = ROOT / "outputs/p1r_activity/dipco_fit_extension_v1"
NODES = signal.NODES
MODULES = (*signal.MODULES, "scripts/data/collect_dipco_fit_extension.py")
FIRST, LAST, BODY_BYTES = 5_760_044, 11_520_043, 5_760_000


def require(value, message):
    if not value:
        raise ValueError(message)


def _stable(value):
    return {key: item for key, item in value.items() if key not in ("argv", "git_status")}


def _binding(path, digest, purpose):
    path = ROOT / path
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 << 20, f"{purpose} file")
    require(signal.headers.metadata.sha(path.read_bytes()) == digest, f"{purpose} digest")
    return path


def _request_identity(parent_cfg, node, entry, request, body):
    require(request["url"] == signal.source_url(parent_cfg, node), "immutable source URL")
    require(request["complete"] and request["status"] == 206, "complete partial response")
    require(request["range"] == f"bytes={FIRST}-{LAST}", "tail byte range")
    require(request["content_range"] == f"bytes {FIRST}-{LAST}/{entry['size_bytes']}", "tail content range")
    require(request["content_length"] == str(BODY_BYTES) and request["size_bytes"] == BODY_BYTES, "tail body length")
    require(body.stat().st_size == BODY_BYTES and signal.headers.metadata.sha(body.read_bytes()) == request["sha256"], "tail body digest")


def load():
    parent_cfg, _, inherited_bindings = signal.load()
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG, ROOT, head)
    cfg = yaml.safe_load(raw)
    require(cfg["schema"] == "autorole.dipco.fit-extension.v1" and cfg["status"] == "frozen_one_contiguous_FIT_extension_no_fresh_evaluation", "frozen extension config")
    source = cfg["source"]
    require(source["coverage_result"] == "outputs/p1r_activity/dipco_fit_coverage_v1/prepare/result.json", "coverage result path")
    require(source["coverage_result_sha256"] == "1915dc69cf7d36a46f7bd5517c6a1ebfae57857fa23ae7c9c087f96a93229d74", "coverage result pin")
    require(source["parent_signal_config"] == "configs/tasks/dipco_signal_prefix_v1.yaml", "parent config path")
    require(source["parent_signal_config_sha256"] == "838fbcec90a42e5151397ed3b17271c220626b773629ac2f36d686423c6980c8", "parent config pin")
    coverage = _binding(source["coverage_result"], source["coverage_result_sha256"], "coverage result")
    parent = _binding(source["parent_signal_config"], source["parent_signal_config_sha256"], "parent signal config")
    report = json.loads(coverage.read_bytes())
    require(report.get("complete") and report.get("additional_PCM_resource_eligible") is True, "eligible coverage")
    require(report.get("new_PCM_values_opened") is False and report.get("new_source_GETs") == 0, "label-only coverage")
    proof_path=_binding(source['coverage_replay'],source['coverage_replay_sha256'],'coverage replay')
    proof=json.loads(proof_path.read_bytes())
    require(proof['complete'] and proof['resource_eligible'] and proof['old180_unchanged'],'independently verified coverage before new PCM')
    coverage_bindings = [file_evidence(coverage, purpose="eligible_label_coverage"), file_evidence(parent, purpose="frozen_parent_signal_config"),file_evidence(proof_path,purpose='independent_label_coverage_replay')]
    for artifact in report.get("artifacts", []):
        path = Path(artifact["path"])
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == artifact["size_bytes"], "coverage artifact")
        require(signal.headers.metadata.sha(path.read_bytes()) == artifact["sha256"], "coverage artifact digest")
        coverage_bindings.append(file_evidence(path, purpose="authenticated_private_360_reference"))
    provenance = {"commit": head, "git_status": dirty.splitlines(), "config": str(CONFIG.relative_to(ROOT)),
                  "config_sha256": signal.headers.metadata.sha(raw), "argv": sys.argv, "python": sys.version,
                  "numpy": np.__version__, "pyyaml": yaml.__version__, "module_sha256": {
                      path: signal.headers.metadata.sha(committed_bytes(ROOT / path, ROOT, head)) for path in MODULES}}
    return cfg, parent_cfg, provenance, inherited_bindings + coverage_bindings


def collect(parent_cfg, node, out, report):
    _, entry, _, _ = signal.headers.load(node)
    request = hf_range_to_file(urllib.request.build_opener(signal.headers.NoRedirect()).open, signal.source_url(parent_cfg, node),
                               FIRST, LAST, entry["size_bytes"], out / "pcm.bin")
    signal.headers.metadata.archive.exclusive(out / "request.json", (json.dumps(request, sort_keys=True, indent=2) + "\n").encode())
    report.update(request=request, entry=entry, complete=request["complete"], waveform_samples_numerically_decoded=False)
    report["source_exposure"]["original_Dev_S02_tail_PCM_bytes_acquired"] = request["size_bytes"] > 0
    if not request["complete"]:
        raise ValueError("bounded extension transfer failed; partial body retained; no automatic retry")


def _authenticated_paths(parent_cfg, provenance, bindings):
    paths = []
    for node in NODES:
        folder = BASE / node; record_path = folder / "result.json"; body = folder / "pcm.bin"
        record = json.loads(record_path.read_bytes()); _, entry, _, _ = signal.headers.load(node)
        require(record.get("complete") and record.get("stage") == node and _stable(record["provenance"]) == _stable(provenance), "stage provenance")
        require(record.get("entry") == entry and entry["path"] == f"audio/dev/S02_{node}.CH1.wav", "header entry identity")
        for binding in record.get("input_bindings", []):
            path = Path(binding["path"])
            require(path.is_file() and not path.is_symlink() and path.stat().st_size == binding["size_bytes"], "stage input")
            require(signal.headers.metadata.sha(path.read_bytes()) == binding["sha256"], "stage input digest")
        for artifact in record.get("artifacts", []):
            path = Path(artifact["path"])
            require(path.is_file() and not path.is_symlink() and path.resolve().parent == folder.resolve(), "stage artifact path")
            require(path.stat().st_size == artifact["size_bytes"] and signal.headers.metadata.sha(path.read_bytes()) == artifact["sha256"], "stage artifact digest")
        require(record["request"] == json.loads((folder / "request.json").read_bytes()), "request receipt")
        _request_identity(parent_cfg, node, entry, record["request"], body)
        paths.append(body); bindings.extend((file_evidence(record_path, purpose="tail_PCM_stage"), file_evidence(body, purpose="fixed_FIT_tail_PCM")))
    return paths


def audit(parent_cfg, provenance, bindings, out, report):
    paths = _authenticated_paths(parent_cfg, provenance, bindings)
    report["source_exposure"]["original_Dev_S02_tail_PCM_bytes_acquired"] = True
    channels = [np.fromfile(path, dtype="<i2").reshape(180, 16_000) for path in paths]
    report.update(waveform_samples_numerically_decoded=True, decoded_nodes=list(NODES))
    diagnostic = audit_mono_pcm16(np.column_stack([channel.reshape(-1) for channel in channels])); gate = signal.timing_gate(diagnostic)
    envelope, frontend = diagnostic["envelope"], diagnostic["shared_frontend"]
    np.savez_compressed(out / "diagnostic.npz", rms_envelope=envelope.pop("rms"), log1p_envelope=envelope.pop("log1p"), features=frontend.pop("features"))
    report.update(complete=True, diagnostic=diagnostic, gate=gate, input_bindings=bindings, source_samples_decoded=3 * 180 * 16_000,
                  source_PCM_bytes=3 * BODY_BYTES, scope="One contiguous FIT extension only; no S04/S05 or held evaluation access, labels, models, or scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("stage", choices=(*NODES, "audit")); args = parser.parse_args()
    cfg, parent_cfg, provenance, bindings = load(); out = signal.headers.metadata.output_guard(BASE / args.stage); out.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    report = {"schema": "autorole.dipco.fit-extension-result.v1", "stage": args.stage, "complete": False, "provenance": provenance,
              "input_bindings": bindings, "source_exposure": {"original_Dev_S02_tail_PCM_bytes_acquired": False,
              "original_Dev_S02_tail_PCM_numerically_decoded": False, "S04_S05_or_held_values_opened": False,
              "labels_models_or_scores_computed": False}}
    try:
        signal.headers.metadata.archive.establish_resources(); report["resources"] = signal.headers.metadata.archive.resource_gate()
        if args.stage in NODES:
            collect(parent_cfg, args.stage, out, report)
        else:
            audit(parent_cfg, provenance, bindings, out, report); report["source_exposure"]["original_Dev_S02_tail_PCM_numerically_decoded"] = True
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report.update(elapsed_seconds=time.monotonic() - start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25, artifacts=[file_evidence(path, purpose="fixed_FIT_tail_PCM_or_diagnostic") for path in sorted(out.iterdir()) if path.is_file()])
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    encoded = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    require(len(encoded) + sum(path.stat().st_size for path in out.iterdir() if path.is_file()) <= 8 << 20, "output cap")
    signal.headers.metadata.archive.exclusive(out / "result.json", encoded)
    print(json.dumps({key: report.get(key) for key in ("stage", "complete", "terminal_error")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
