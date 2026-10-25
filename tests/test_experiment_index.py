import importlib.util
import base64
import binascii
import csv
import hashlib
import json
import math
import io
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_experiment_index", ROOT / "scripts/evidence/validate_experiment_index.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
validate_index = MODULE.validate_index
git_history_has_config = MODULE._git_history_has_config


def _locata_cached_zip(result, extra_attempts=()):
    chunks = []
    for attempt in [*result["attempts"], *extra_attempts]:
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert len(body) == attempt["bytes"] == attempt["end"] - attempt["start"] + 1
        assert hashlib.sha256(body).hexdigest() == attempt["body_sha256"] and attempt["status"] == 206
        assert attempt["headers"]["Content-Range"] == f'bytes {attempt["start"]}-{attempt["end"]}/{result["archive_bytes"]}'
        chunks.append((attempt["start"], attempt["end"], body))

    class CachedOnly(io.RawIOBase):
        position = 0
        def seek(self, offset, whence=0):
            self.position = (0 if whence == 0 else self.position if whence == 1 else result["archive_bytes"]) + offset
            return self.position
        def tell(self): return self.position
        def read(self, size=-1):
            if size < 0: size = result["archive_bytes"] - self.position
            for start, end, body in chunks:
                if start <= self.position and self.position + size <= end + 1:
                    value = body[self.position-start:self.position-start+size]; self.position += size
                    return value
            raise AssertionError("directory requested an unretained archive range")

    return zipfile.ZipFile(CachedOnly())


def test_locata_fusion_saved_posteriors_and_all_subsets_replay():
    import itertools
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-fusion-opportunity-v1-20261021')
    for item in row['artifacts']:
        raw = (ROOT / item['path']).read_bytes()
        assert len(raw) == item['size_bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256']
    report = json.loads((ROOT / row['raw_result']).read_bytes())
    assert report['complete'] and report['csv_rows'] == 5940 and not report['source_pcm_opened']
    assert not report['recording3_opened'] and not report['model_training']
    saved = np.load(ROOT / row['artifacts'][2]['path'], allow_pickle=False)
    inputs = []
    for item in report['inputs']:
        raw = Path(item['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item['sha256'] and len(raw) == item['size_bytes']
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            inputs.append((a['features'], a['labels']))
    with (ROOT / row['artifacts'][1]['path']).open(newline='') as f:
        table = list(csv.DictReader(f))
    assert len(table) == 5940
    for method in ('energy', 'mlp'):
        binding = report['models'][method]
        raw = Path(binding['npz_path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == binding['npz_sha256']
        assert hashlib.sha256(Path(binding['report_path']).read_bytes()).hexdigest() == binding['report_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as m:
            posterior = []
            for features, _ in inputs:
                x = (features.astype(np.float64) - m['mean']) / m['std']
                logits = (x[..., :4] if method == 'energy' else x) @ m['parameter_0'] + m['parameter_1']
                if method == 'mlp': logits = np.maximum(logits, 0) @ m['parameter_2'] + m['parameter_3']
                exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
                posterior.append((exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32))
        np.testing.assert_array_equal(posterior, saved[method + '_posterior'])
        for split, (probs, (_, labels)) in enumerate(zip(posterior, inputs), 1):
            for ki, k in enumerate((1, 2, 4)):
                candidates = [r for r in table if r['model'] == method and int(r['recording']) == split and int(r['k']) == k]
                subsets = list(itertools.combinations(range(15), k)); assert len(candidates) == len(subsets)
                scored = []; oracle = np.zeros(256, dtype=bool)
                for entry, subset in zip(candidates, subsets):
                    assert tuple(map(int, entry['subset'].split('|'))) == subset
                    pred = probs[:, subset, :].mean(axis=1, dtype=np.float64).argmax(axis=1)
                    conf = np.zeros((3, 3), dtype=np.int64); np.add.at(conf, (labels, pred), 1)
                    denom = conf.sum(0) + conf.sum(1)
                    f1 = np.divide(2 * np.diag(conf), denom, out=np.zeros(3), where=denom != 0)
                    acc = float((pred == labels).mean()); macro = float(f1.mean())
                    assert json.loads(entry['confusion']) == conf.tolist()
                    np.testing.assert_allclose([float(entry['accuracy']), float(entry['macro_f1']), *[float(entry[f'f1_class_{i}']) for i in range(3)]], [acc, macro, *f1], atol=1e-14)
                    oracle |= pred == labels; scored.append((subset, macro, acc))
                np.testing.assert_array_equal(oracle, saved[method + '_oracle'][ki, split - 1])
                group = report['summaries'][method][str(k)]; detail = group[f'r{split}']
                assert detail['oracle_correct'] == int(oracle.sum())
                assert detail['oracle_class_correct'] == [int((oracle & (labels == c)).sum()) for c in range(3)]
                macrobest = min(scored, key=lambda x: (-x[1], -x[2], x[0]))
                accbest = min(scored, key=lambda x: (-x[2], -x[1], x[0]))
                assert group['r1_selected_subset' if split == 1 else 'r2_in_sample_subset'] == list(macrobest[0])
                assert detail['controls']['best_static_accuracy']['subset'] == list(accbest[0])
                for name, chosen in [('r1_selected', group['r1_selected_subset']), ('r2_in_sample', group['r2_in_sample_subset'])]:
                    reference = next(v for v in scored if v[0] == tuple(chosen))
                    assert detail['controls'][name]['subset'] == chosen
                    np.testing.assert_allclose([detail['controls'][name]['macro_f1'], detail['controls'][name]['accuracy']], reference[1:], atol=1e-14)
                assert abs(detail['oracle_minus_best_static_accuracy'] - (oracle.mean() - accbest[2])) < 1e-14
                assert group['fixed_cost']['history_samples'] == k * 9600
                assert group['fixed_cost']['float32_posterior_payload_bytes'] == k * 12
                assert group['fixed_cost']['classifier_macs'] == k * (12 if method == 'energy' else 23264)
            pred = probs.mean(axis=1, dtype=np.float64).argmax(axis=1)
            conf = np.zeros((3, 3), dtype=np.int64); np.add.at(conf, (labels, pred), 1)
            assert report['summaries'][method][f'r{split}_all15']['metrics']['confusion'] == conf.tolist()
            assert report['summaries'][method][f'r{split}_all15']['cost']['history_samples'] == 15 * 9600


def test_locata_zip_directory_replays_without_audio_or_network() -> None:
    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-locata-zip-metadata-v1-20261020")
    raw = (ROOT / row["raw_result"]).read_bytes()
    assert len(raw) == row["artifacts"][0]["size_bytes"] and hashlib.sha256(raw).hexdigest() == row["raw_result_sha256"]
    result = json.loads(raw)
    with _locata_cached_zip(result) as archive:
        assert len(archive.infolist()) == 921 == result["directory_entry_count"]
        for entry in result["entries"]:
            item = archive.getinfo(entry["name"])
            assert [item.file_size, item.compress_size, item.header_offset, f'{item.CRC:08x}'] == [entry[k] for k in ("size", "compressed_size", "local_header_offset", "crc32")]
    assert result["complete"] and len(result["entries"]) == 11 and result["received_body_bytes"] == 182765
    assert not any(row["boundaries"][k] for k in ("member_payloads_downloaded", "audio_downloaded", "eval_data_opened", "ETag_consistency_verified", "whole_archive_md5_verified", "VAD_targets_admitted", "native_audio_clock_admitted", "role_evidence"))


def test_locata_activity_metadata_replays_only_three_retained_members() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-locata-activity-metadata-v1-20261020")
    raw = (ROOT / row["raw_result"]).read_bytes()
    assert len(raw) == row["artifacts"][0]["size_bytes"] == 66657
    assert hashlib.sha256(raw).hexdigest() == row["raw_result_sha256"] == "fcd325820e4f2d47ba1a297d542416af04b95adeadc6299f751ece174cb37c3b"
    result = json.loads(raw)
    directory_raw = (ROOT / "outputs/p1r_spatial/locata_zip_metadata_v1.json").read_bytes()
    directory = json.loads(directory_raw)
    assert hashlib.sha256(directory_raw).hexdigest() == result["parent_sha256"] == "2446ce868d5df9a0c0bfc8947001a48c0eaf8476f163badb2509e375619880ff"
    assert result["complete"] and not result["clock_admitted"] and result["new_received_bytes"] == 36897
    names = ["VAD_dicit_talker1.txt", "VAD_dicit_talker2.txt", "required_time.txt"]
    prefix = "dev/task4/recording1/dicit/"
    assert [member["name"] for member in result["members"]] == [prefix + n for n in names]
    with _locata_cached_zip(directory, result["new_attempts"]) as archive:
        bodies = [archive.read(prefix + name) for name in names]
    for member, body in zip(result["members"], bodies):
        assert len(body) == member["bytes"] and hashlib.sha256(body).hexdigest() == member["sha256"]
        assert f"{binascii.crc32(body) & 0xffffffff:08x}" == member["crc32"] and member["crc_verified"]
    labels = []
    for body in bodies[:2]:
        header, payload = body.split(b"\n", 1)
        assert header.strip() == b"VAD"
        values = np.fromstring(payload.decode("ascii"), sep=" ", dtype=np.float64)
        assert len(values) == 2867119 and np.all((values == 0) | (values == 1))
        labels.append(values.astype(np.uint8))
    assert np.bincount(labels[0] + labels[1], minlength=3).tolist() == [231171, 1157074, 1478874]
    assert [int(np.count_nonzero(v[1:] != v[:-1])) for v in labels] == [45, 25]
    lines = bodies[2].decode("ascii").splitlines()
    assert lines[0].split() == ["year", "month", "day", "hour", "minute", "second", "valid_flag"]
    assert len(lines) - 1 == result["required_time"]["row_count"] == 7169
    assert all(len(fields) == 7 and fields[-1] == "1" for fields in (line.split() for line in lines[1:]))
    assert not result["clock_admitted"] and "no audio" in result["scope"].lower()


def test_locata_reference_clock_full_retained_byte_replay() -> None:
    import zlib
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    ids = ["autorole-p1r-locata-sample-clock-v1-20261020", "autorole-p1r-locata-sample-clock-recovery-v1-20261020",
           "autorole-p1r-locata-sample-clock-tail-v1-20261020", "autorole-p1r-locata-sample-clock-gap-v1-20261020",
           "autorole-p1r-locata-clock-reference-audit-v1-20261020"]
    selected = [next(r for r in records if r["id"] == name) for name in ids]
    artifacts = {Path(a["path"]).name: a for row in selected for a in row["artifacts"]}
    assert len(selected[-2]["artifacts"]) + len(selected[-1]["artifacts"]) == 3
    for row in selected[-2:]:
        for artifact in row["artifacts"]:
            raw = (ROOT / artifact["path"]).read_bytes()
            assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    def read(name):
        artifact = artifacts[name]; raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
        return json.loads(raw)

    prepare = read("prepare_v1.json")
    compressed = bytearray()
    for index in range(8):
        item = read(f"chunk_{index}.json" if index < 2 else f"recovery_chunk_{index}.json")
        attempt = item["attempts"][0] if index < 2 else item["attempt"]
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
        assert (attempt["start"], attempt["end"]) == tuple(prepare["ranges"][index])
        assert attempt["status"] == 206 and len(body) == attempt["bytes"]
        assert item["complete"] == (index != 7)
        assert len(body) == (131072 if index == 7 else 1048576)
        compressed.extend(body)
    for index in range(2):
        item = read(f"tail_chunk_{index}.json"); attempt = item["attempt"]
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert item["complete"] and attempt["status"] == 206 and len(body) == attempt["bytes"] == 131072
        assert attempt["start"] == 3215301945 + index * 131072 and hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
        compressed.extend(body)
    gap = read("curl_gap_v1.json"); body = base64.b64decode(gap["body_base64"], validate=True)
    assert gap["complete"] and gap["status"] == 206 and len(body) == gap["body_bytes"] == 168100
    assert gap["headers"]["Content-Range"] == "bytes 3215564089-3215732188/6207354195" and hashlib.sha256(body).hexdigest() == gap["body_sha256"]
    compressed.extend(body)
    assert len(compressed) == 7901348 and hashlib.sha256(compressed).hexdigest() == "4c10b7b2e885c09bdac3cd940ce6a70704bbaa312d5b2ab854faaf46d37c0d4a"
    decoder = zlib.decompressobj(-15); text = decoder.decompress(bytes(compressed), 100 * 1024 * 1024 + 1)
    assert decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
    assert len(text) == 88278680 and zlib.crc32(text) == 0x91adefa8
    assert hashlib.sha256(text).hexdigest() == "8c9cc84c779291587e20d30d18a41c1d654cf7d16f46a93940650df82e8b2e66"
    failed = read("finalize_gap_v1.json")
    assert not failed["complete"] and failed["full_member_CRC_verified"] and failed["terminal_error"] == "ValueError: invalid required frame sequence"
    header, payload = text.split(b"\n", 1)
    assert header.split() == [b"year", b"month", b"day", b"hour", b"minute", b"second"]
    values = np.fromstring(payload.decode("ascii"), sep=" ").reshape(-1, 6)
    assert values.shape == (2867119, 6) and np.isfinite(values).all()
    assert np.all(values[:, :4] == [2017, 8, 19, 15]) and np.all(np.isin(values[:, 4], [4, 5]))
    sample_ns = (values[:, 4].astype(np.int64)-4)*60_000_000_000 + np.rint(values[:, 5]*1e9).astype(np.int64)
    assert np.array_equal(sample_ns, sample_ns[0] + (np.arange(len(sample_ns), dtype=np.int64)*62500+1)//3)
    del text, payload, values, compressed
    directory = json.loads((ROOT / "outputs/p1r_spatial/locata_zip_metadata_v1.json").read_bytes())
    activity = json.loads((ROOT / "outputs/p1r_spatial/locata_activity_metadata_v1.json").read_bytes())
    with _locata_cached_zip(directory, activity["new_attempts"]) as archive:
        base = "dev/task4/recording1/dicit/"
        payloads = [archive.read(base + name) for name in ("VAD_dicit_talker1.txt", "VAD_dicit_talker2.txt", "required_time.txt")]
    vad = []
    for payload in payloads[:2]:
        label_header, numeric = payload.split(b"\n", 1); assert label_header.strip() == b"VAD"
        v = np.fromstring(numeric.decode("ascii"), sep=" ")
        assert len(v) == len(sample_ns) and np.all((v == 0) | (v == 1)); vad.append(v.astype(np.uint8))
    required = payloads[2].decode("ascii").splitlines()
    assert required[0].split() == ["year", "month", "day", "hour", "minute", "second", "valid_flag"]
    refs = np.fromstring(' '.join(required[1:]), sep=" ").reshape(-1, 7)
    assert refs.shape == (7169, 7) and np.isfinite(refs).all() and np.all(refs[:, :4] == [2017, 8, 19, 15]) and np.all(refs[:, 6] == 1)
    ref_ns = (refs[:, 4].astype(np.int64)-4)*60_000_000_000 + np.rint(refs[:, 5]*1e9).astype(np.int64)
    diff = np.diff(ref_ns); assert np.all(diff >= 0) and np.count_nonzero(diff == 0) == 420
    unique, first = np.unique(ref_ns, return_index=True); assert len(unique) == 6749
    positions = np.searchsorted(sample_ns, ref_ns, side="left")
    low = np.maximum(positions-1, 0); high = np.minimum(positions, len(sample_ns)-1)
    near = np.where(np.abs(sample_ns[low]-ref_ns) <= np.abs(sample_ns[high]-ref_ns), low, high)
    floor = np.searchsorted(sample_ns, ref_ns, side="right")-1
    available = (ref_ns >= sample_ns[0]) & (ref_ns <= sample_ns[-1]) & (floor >= 0)
    assert not available[0] and np.count_nonzero(available) == 7168 and sample_ns[0]-ref_ns[0] == 1000000
    assert np.max(ref_ns[available]-sample_ns[floor[available]]) == 0
    audit = read("clock_reference_audit_v1.json"); saved = audit["required_rows"]
    assert audit["complete"] and audit["full_metadata_grid_verified"] and not audit["clock_admitted"] and not audit["all_valid_frames_causal_coverage"]
    assert len(saved) == len(refs) and audit["full_member_CRC_verified"]
    for i, r in enumerate(saved):
        assert r["reference_row_index"] == i and r["valid"] and r["within_sample_interval"] == bool(available[i])
        assert r["nearest_index"] == near[i] and r["nearest_error_ns"] == abs(int(sample_ns[near[i]])-int(ref_ns[i]))
        assert r["causal_floor_index"] == floor[i]
        assert r["causal_floor_lag_ns"] == (None if floor[i] < 0 else int(ref_ns[i]-sample_ns[floor[i]]))
        assert r["nearest_vad_active_count"] == int(vad[0][near[i]] + vad[1][near[i]])
        assert r["causal_vad_active_count"] == (None if floor[i] < 0 else int(vad[0][floor[i]] + vad[1][floor[i]]))
    def counts(idx): return np.bincount(vad[0][idx] + vad[1][idx], minlength=3).tolist()
    assert counts(near) == audit["nearest_valid_row_counts"] == [577, 2894, 3698] and audit["nearest_valid_row_denominator"] == 7169
    assert counts(floor[available]) == audit["floor_available_valid_row_counts"] == [576, 2894, 3698] and audit["floor_available_valid_row_denominator"] == 7168
    assert counts(near[first]) == audit["unique_first_valid_nearest_counts"] == [545, 2720, 3484] and audit["unique_first_valid_nearest_denominator"] == 6749
    assert counts(floor[first[available[first]]]) == audit["unique_first_valid_floor_counts"] == [544, 2720, 3484] and audit["unique_first_valid_floor_denominator"] == 6748


def test_locata_pose_partial_transfer_is_retained_without_admission() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-geometry-metadata-v1-20261020")
    assert row["status"] == "FIRST_RANGE_RECEIVED__SECOND_PARTIAL_TIMEOUT__GEOMETRY_NOT_EVALUATED"
    attempts = []
    for artifact in row["artifacts"]:
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"]
        assert MODULE._sha256(path) == artifact["sha256"]
        raw = json.loads(path.read_bytes())
        body = base64.b64decode(raw["body_base64"], validate=True)
        assert len(body) == raw["body_bytes"]
        assert hashlib.sha256(body).hexdigest() == raw["body_sha256"]
        assert raw["status"] == 206
        assert raw["headers"]["Content-Range"] == f'bytes {raw["start"]}-{raw["end"]}/6207354195'
        assert raw["bindings"]["clock_audit_sha256"] == "f0547b7d66688cbf4d7ff72b1abbd33cd06da1acd11ba68a083ba281bec72aa8"
        attempts.append(raw)
    first, partial = attempts
    assert first["index"] == 0 and first["complete"] and first["returncode"] == 0
    assert first["body_bytes"] == first["end"] - first["start"] + 1 == 1048576
    assert partial["index"] == 1 and not partial["complete"] and partial["returncode"] == 28
    assert partial["body_bytes"] == 462976 < partial["end"] - partial["start"] + 1
    assert first["start"] == 3195504918 and first["end"] + 1 == partial["start"]
    assert partial["start"] + partial["body_bytes"] == 3197016470
    assert row["boundaries"]["partial_response_not_complete_range"]
    for key in ("pose_member_crc_verified", "geometry_admitted", "audio_downloaded",
                "eval_data_opened", "model_training", "task_quality_or_role_evidence"):
        assert row["boundaries"][key] is False
    directory = (ROOT / row["raw_result"]).parent
    assert {p.name for p in directory.iterdir()} == {"chunk_0.json", "chunk_1.json"}


def test_locata_audio_completion_preserves_connection_timeout() -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-audio-materialization-completion-v1-20261021')
    assert len(row['artifacts']) == 18
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    for artifact in artifacts.values():
        path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    summary = json.loads((ROOT / row['raw_result']).read_bytes())
    reports = [json.loads((ROOT / artifacts[f'request_{i:03}.json']['path']).read_bytes()) for i in range(17)]
    assert summary['request_count'] == 17 and summary['full_ranges'] == 16 and summary['new_bytes'] == 33554432
    offset = 56850460
    for report in reports[:16]:
        assert report['complete'] and report['range_complete'] and report['status'] == 206 and report['returncode'] == 0 and report['metrics']['ssl_verify_result'] == 0
        assert report['cache_before'] == offset and report['start'] == 3229292665 + offset
        assert report['body_bytes'] == 2097152 and report['end'] == report['start']+2097151
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195' and report['headers']['Content-Length'] == '2097152'
        offset += report['body_bytes']; assert report['cache_after'] == offset
        assert not report['whole_member_crc_verified'] and not report['pcm_samples_decoded']
    failure = reports[16]
    assert not failure['complete'] and failure['returncode'] == 28 and failure['status'] is None and failure['metrics']['http_code'] == 0 and failure['body_bytes'] == 0
    assert failure['cache_before'] == offset == 90404892 and failure['start'] == 3319697557
    assert not summary['whole_member_crc_verified'] and not summary['pcm_samples_decoded']
    cache = Path(reports[0]['cache_path'])
    if not cache.exists(): pytest.skip('external source cache is not present')
    assert cache.stat().st_size >= offset
    with cache.open('rb') as stream:
        cumulative = hashlib.sha256(); remaining = 56850460
        while remaining:
            chunk = stream.read(min(65536, remaining)); assert chunk
            cumulative.update(chunk); remaining -= len(chunk)
        assert cumulative.hexdigest() == '1010fbfa6f1656820503b8d341e7d99d238789d2ea90811ecb712b9bb0bd1c0b'
        for report in reports[:16]:
            body = hashlib.sha256(); remaining = report['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                cumulative.update(chunk); body.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == report['body_sha256'] and cumulative.hexdigest() == report['cache_after_sha256']
    assert cumulative.hexdigest() == summary['cache_after_sha256'] == 'c816f876b295b75343d94add547c67a6e16e463b3e8929fd0e8828bccf2f4b3e'


def test_locata_audio_transport_recovery_historical_prefix() -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-audio-transport-recovery-v1-20261021')
    assert len(row['artifacts']) == 1
    artifact = row['artifacts'][0]; path = ROOT / artifact['path']
    assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256'] == row['raw_result_sha256']
    report = json.loads(path.read_bytes())
    assert report['complete'] and report['range_complete'] and report['status'] == 206 and report['returncode'] == 0 and report['metrics']['ssl_verify_result'] == 0
    assert (report['start'], report['end'], report['body_bytes']) == (3284045973, 3286143124, 2097152)
    assert report['headers']['Content-Range'] == 'bytes 3284045973-3286143124/6207354195' and report['headers']['Content-Length'] == '2097152'
    assert (report['cache_before'], report['cache_after']) == (54753308, 56850460)
    assert not report['whole_member_crc_verified'] and not report['pcm_samples_decoded'] and not report['cache_payload_complete']
    cache = Path(report['cache_path'])
    if not cache.exists(): pytest.skip('external source cache is not present')
    assert cache.stat().st_size >= 56850460
    with cache.open('rb') as stream:
        digest = hashlib.sha256(); remaining = 54753308
        while remaining:
            chunk = stream.read(min(65536, remaining)); assert chunk
            digest.update(chunk); remaining -= len(chunk)
        assert digest.hexdigest() == '68a637485e4cc65a54d06785fc222a4a2e039ecc0d58a8f2bc039e10afc63a51'
        body = hashlib.sha256(); remaining = 2097152
        while remaining:
            chunk = stream.read(min(65536, remaining)); assert chunk
            body.update(chunk); digest.update(chunk); remaining -= len(chunk)
    assert body.hexdigest() == report['body_sha256'] and digest.hexdigest() == report['cache_after_sha256'] == '1010fbfa6f1656820503b8d341e7d99d238789d2ea90811ecb712b9bb0bd1c0b'


def test_locata_recording2_complete_source_and_selection_replay() -> None:
    import numpy as np
    import pytest
    import zlib
    import struct
    from autorole.data import locata_activity_features as front
    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    def row(name): return next(r for r in rows if r['id'] == f'autorole-p1r-locata-recording2-{name}-20261021')
    old = row('audio-continuation-failure-v1'); recovered = row('audio-materialization-recovery-v2')
    qualified = row('native-qualification-v1'); selected = row('selection-v1')
    assert [len(r['artifacts']) for r in (recovered, qualified, selected)] == [48, 2, 2]
    for r in (recovered, qualified, selected):
        for a in r['artifacts']:
            path = ROOT / a['path']; assert path.stat().st_size == a['size_bytes'] and MODULE._sha256(path) == a['sha256']
    reports = [json.loads((ROOT / a['path']).read_bytes()) for a in old['artifacts'] if Path(a['path']).name.startswith('chunk_')][:118]
    reports += [json.loads((ROOT / a['path']).read_bytes()) for a in recovered['artifacts'] if Path(a['path']).name.startswith('chunk_')]
    assert len(reports) == 165
    verify = json.loads((ROOT / recovered['raw_result']).read_bytes()); offset = 65460
    assert verify['complete'] and verify['whole_member_crc_verified'] and verify['crc32'] == '4e30412c' and not verify['pcm_samples_decoded']
    for r in reports:
        assert r['complete'] and r['range_complete'] and r['status'] == 206 and r['returncode'] == 0 and r['metrics']['ssl_verify_result'] == 0
        assert r['cache_before'] == offset and r['start'] == 3912648383 + offset
        assert r['headers']['Content-Range'] == f'bytes {r["start"]}-{r["end"]}/6207354195' and r['headers']['Content-Length'] == str(r['body_bytes'])
        offset += r['body_bytes']; assert r['cache_after'] == offset
    assert offset == verify['compressed_bytes'] == 344312956 and verify['expanded_bytes'] == 360775872
    result = json.loads((ROOT / selected['raw_result']).read_bytes())
    with np.load(ROOT / selected['artifacts'][1]['path'], allow_pickle=False) as saved:
        x = saved['features'].reshape(-1, 724).astype(np.float64); labels = saved['labels'].copy(); cuts = saved['cuts'].copy(); ids = saved['endpoint_indices'].copy()
        predictions = {m: saved[f'{m}_predictions'].copy() for m in ('energy', 'mlp')}
    endpoints = np.arange(12000, 3006464, 960); np.testing.assert_array_equal(cuts, endpoints[ids])
    np.testing.assert_array_equal(ids, np.linspace(0, len(endpoints)-1, 256, dtype=np.int64))
    assert np.bincount(labels, minlength=3).tolist() == [55, 112, 89]
    y = np.repeat(labels, 15)
    def check(pred, metric, truth=y):
        c = np.bincount(truth.astype(np.int64)*3 + pred.reshape(-1).astype(np.int64), minlength=9).reshape(3, 3)
        d = c.sum(0)+c.sum(1); f = np.divide(2*c.diagonal(), d, out=np.zeros(3), where=d != 0)
        assert c.tolist() == metric['confusion']; np.testing.assert_allclose([np.trace(c)/len(truth), f.mean()], [metric['accuracy'], metric['macro_f1']], atol=1e-12, rtol=0)
        np.testing.assert_allclose(f, metric['per_class_f1'], atol=1e-12, rtol=0)
    for method in ('energy', 'mlp'):
        binding = result['model_bindings'][method]; model_path = Path(binding['npz_path']); report_path = Path(binding['report_path'])
        assert MODULE._sha256(model_path) == binding['npz_sha256'] and MODULE._sha256(report_path) == binding['report_sha256']
        with np.load(model_path, allow_pickle=False) as model:
            z = (x-model['mean'])/model['std']; logits = (z[:, :4] if method == 'energy' else z) @ model['parameter_0'] + model['parameter_1']
            if method == 'mlp': logits = np.maximum(logits, 0) @ model['parameter_2'] + model['parameter_3']
        np.testing.assert_array_equal(np.argmax(logits, axis=1).reshape(256, 15), predictions[method]); check(predictions[method], result['models'][method]['pooled'])
        for block in result['models'][method]['chronological_blocks']:
            ix = slice(block['first_index'], block['last_index']+1); yy = np.repeat(labels[ix], 15); pp = predictions[method][ix].reshape(-1)
            check(pp, block, yy)
        for channel, metric in enumerate(result['models'][method]['per_channel']): check(predictions[method][:, channel], metric, labels)
    for k in range(3):
        control = result['controls'][str(k)]; check(np.full((256, 15), k), control['pooled'])
        for block in control['chronological_blocks']:
            count = block['last_index'] - block['first_index'] + 1; truth = np.repeat(labels[block['first_index']:block['last_index']+1], 15)
            check(np.full(count*15, k), block, truth)
    assert result['controls']['train_prior']['class'] == 2 and result['controls']['train_prior']['pooled'] == result['controls']['2']['pooled']
    assert result['complete'] and not result['model_training'] and result['model_evaluation'] and not result['recording3_opened']
    qual = json.loads((ROOT / qualified['raw_result']).read_bytes()); assert qual['endpoint_count'] == 3120 and qual['endpoint_target_counts'] == [683, 1393, 1044]
    vad = []
    meta_dir = ROOT / 'outputs/p1r_spatial/locata_recording2_metadata_v1'
    for index in (0, 2):
        first = json.loads((meta_dir / f'request_{index:03}.json').read_bytes()); second = json.loads((meta_dir / f'request_{index+1:03}.json').read_bytes())
        local = base64.b64decode(first['body_base64'], validate=True); suffix = base64.b64decode(second['body_base64'], validate=True)
        for report, body in ((first, local), (second, suffix)):
            assert report['complete'] and report['status'] == 206 and hashlib.sha256(body).hexdigest() == report['body_sha256']
        _, _, _, _, _, _, crc, compressed, size, namelen, extralen = struct.unpack('<IHHHHHIIIHH', local)
        payload = suffix[namelen+extralen:]; assert len(payload) == compressed
        decoder = zlib.decompressobj(-15); body = decoder.decompress(payload, size+1)
        assert decoder.eof and not decoder.unused_data and len(body) == size and binascii.crc32(body) == crc
        head, body = body.split(b'\n', 1); assert head.strip() == b'VAD'
        v = np.fromstring(body.decode('ascii'), sep=' ', dtype=np.uint8); assert len(v) == 3006464 and np.all(v <= 1); vad.append(v)
    target = vad[0] + vad[1]
    assert np.bincount(target, minlength=3).tolist() == [669272, 1334331, 1002861]
    assert np.bincount(target[endpoints], minlength=3).tolist() == qual['endpoint_target_counts']
    np.testing.assert_array_equal(target[cuts], labels)
    with np.load(ROOT / qualified['artifacts'][1]['path'], allow_pickle=False) as saved:
        qc = saved['cuts'].copy(); qf = saved['features'].copy()
    assert qc.tolist() == [12000, 759840, 1508640, 2257440, 3006240] and qf.shape == (5, 15, 724)
    cache = Path(verify['compressed_path']); wave = Path(verify['wave_path'])
    if not cache.exists() or not wave.exists(): pytest.skip('external verified source is absent')
    header = json.loads((ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_1.json').read_bytes())
    prefix = base64.b64decode(header['body_base64'], validate=True)[76:]
    with cache.open('rb') as stream:
        first = stream.read(65460); assert first == prefix; cumulative = hashlib.sha256(first)
        for r in reports:
            body = hashlib.sha256(); remaining = r['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                body.update(chunk); cumulative.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == r['body_sha256'] and cumulative.hexdigest() == r['cache_after_sha256']
    assert cumulative.hexdigest() == verify['compressed_sha256'] and wave.stat().st_size == verify['expanded_bytes'] and MODULE._sha256(wave) == verify['sha256']
    with front.VerifiedLocataWave(wave, qual['verification_report_path'], expected_verification_sha256=qual['verification_report_sha256'], recording=2) as reader:
        for i, cut in enumerate(qc):
            block = reader.history(int(cut), range(15))
            for channel in range(15): np.testing.assert_array_equal(front.activity_features(block[:, channel]), qf[i, channel])


def test_locata_recording2_metadata_independent_replay() -> None:
    import struct
    import zlib
    from datetime import date
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-recording2-metadata-qualification-v1-20261021')
    assert len(row['artifacts']) == 12
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    for artifact in artifacts.values():
        path = ROOT / artifact['path']; assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    assert row['raw_result_sha256'] == 'b009e91878c3d42fd0b2c19cd082883f23fcb6f8393ea43c7a4845230e46ec5e'
    result = json.loads((ROOT / row['raw_result']).read_bytes())
    assert result['complete'] and result['selection_labels_accessed'] and result['selection_labels_parsed']
    assert not result['pcm_samples_decoded'] and not result['model_training'] and not result['model_evaluation'] and not result['recording3_opened']
    attempts = []
    for i in range(11):
        report = json.loads((ROOT / artifacts[f'request_{i:03}.json']['path']).read_bytes())
        body = base64.b64decode(report['body_base64'], validate=True)
        assert report['complete'] and report['status'] == 206 and report['returncode'] == 0 and report['metrics']['ssl_verify_result'] == 0
        assert len(body) == report['body_bytes'] == report['end'] - report['start'] + 1 and hashlib.sha256(body).hexdigest() == report['body_sha256']
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195' and report['headers']['Content-Length'] == str(len(body))
        attempts.append((report, body))
    assert sum(len(body) for _, body in attempts) == 8249313
    directory_path = ROOT / 'outputs/p1r_spatial/locata_zip_metadata_v1.json'
    assert MODULE._sha256(directory_path) == '2446ce868d5df9a0c0bfc8947001a48c0eaf8476f163badb2509e375619880ff'
    decoded = {}
    with _locata_cached_zip(json.loads(directory_path.read_bytes())) as archive:
        for member in result['selected_members']:
            info = archive.getinfo(member['name']); parts = [(r, b) for r, b in attempts if r['member'] == member['name']]
            assert len(parts) >= 2 and len(parts[0][1]) == 30 and parts[0][0]['start'] == info.header_offset
            sig, _, flags, method, _, _, crc, compressed, size, namelen, extralen = struct.unpack('<IHHHHHIIIHH', parts[0][1])
            assert (sig, flags, method, crc, compressed, size) == (0x04034b50, 0, 8, info.CRC, info.compress_size, info.file_size)
            assert all(parts[i][0]['start'] == parts[i-1][0]['end'] + 1 for i in range(1, len(parts)))
            suffix = b''.join(b for _, b in parts[1:]); assert suffix[:namelen].decode() == member['name']
            payload = suffix[namelen+extralen:]; assert len(payload) == compressed and hashlib.sha256(payload).hexdigest() == member['compressed_sha256']
            decoder = zlib.decompressobj(-15); body = decoder.decompress(payload, size+1)
            assert decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail and len(body) == size
            assert f'{binascii.crc32(body):08x}' == member['crc32'] and hashlib.sha256(body).hexdigest() == member['expanded_sha256']
            decoded[Path(member['name']).name] = body
    labels = []
    for name in ('VAD_dicit_talker2.txt', 'VAD_dicit_talker5.txt'):
        header, body = decoded.pop(name).split(b'\n', 1); assert header.strip() == b'VAD'
        v = np.fromstring(body.decode('ascii'), sep=' ', dtype=np.uint8)
        assert len(v) == 3006464 and np.all(v <= 1); labels.append(v)
    assert [int(x.sum()) for x in labels] == [1687853, 1652200]
    assert [int(np.count_nonzero(x[1:] != x[:-1])) for x in labels] == [41, 41]
    assert np.bincount(labels[0] + labels[1], minlength=3).tolist() == [669272, 1334331, 1002861]
    text = decoded.pop('audio_array_timestamps_dicit.txt'); header, body = text.split(b'\n', 1)
    assert header.split() == [b'year', b'month', b'day', b'hour', b'minute', b'second']
    values = np.fromstring(body.decode('ascii'), sep=' ').reshape(-1, 6)
    assert values.shape == (3006464, 6) and np.isfinite(values).all() and np.all(values[:, :3] == values[0, :3])
    origin = date(*(int(x) for x in values[0, :3])).toordinal()
    sample = ((values[:, 3].astype(np.int64)*60 + values[:, 4].astype(np.int64))*60)*1000000000 + np.rint(values[:, 5]*1e9).astype(np.int64)
    assert np.array_equal(sample, sample[0] + (np.arange(len(sample), dtype=np.int64)*62500+1)//3)
    del text, body, values
    header, body = decoded.pop('required_time.txt').split(b'\n', 1)
    assert header.split() == [b'year', b'month', b'day', b'hour', b'minute', b'second', b'valid_flag']
    refs = np.fromstring(body.decode('ascii'), sep=' ').reshape(-1, 7)
    assert refs.shape == (7518, 7) and np.isfinite(refs).all() and np.all(refs[:, 6] == 1)
    days = np.array([date(*(int(x) for x in r[:3])).toordinal()-origin for r in refs], dtype=np.int64)
    ns = ((days*24 + refs[:, 3].astype(np.int64))*60 + refs[:, 4].astype(np.int64))*60000000000 + np.rint(refs[:, 5]*1e9).astype(np.int64)
    diffs = np.diff(ns); assert np.all(diffs >= 0) and np.count_nonzero(diffs == 0) == 339 and diffs.max() == 27000000
    assert (np.count_nonzero(ns < sample[0]), np.count_nonzero(ns > sample[-1]), np.count_nonzero((ns >= sample[0]) & (ns <= sample[-1]))) == (1, 1, 7516)
    assert not result['clock_admitted_as_physical_sync'] and row['boundaries']['selection_labels_inspected'] and not row['boundaries']['whole_wav_crc_verified']


def test_locata_train_signal_saved_predictions_replay() -> None:
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-train-signal-pilot-v1-20261021')
    assert len(row['artifacts']) == 6
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    for artifact in artifacts.values():
        path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    prepare = json.loads((ROOT / artifacts['prepare_v1.json']['path']).read_bytes())
    with np.load(ROOT / artifacts['prepared_v1.npz']['path'], allow_pickle=False) as saved:
        features = saved['features'].copy(); labels = saved['labels'].copy(); cuts = saved['cuts'].copy()
    assert features.shape == (256, 15, 724) and features.dtype == np.float32
    assert labels.shape == cuts.shape == (256,) and np.bincount(labels, minlength=3).tolist() == [20, 104, 132]
    assert len(np.unique(cuts)) == 256 and np.isfinite(features).all()
    np.testing.assert_array_equal(cuts, np.arange(12000, 2867119, 960)[np.linspace(0, 2974, 256, dtype=np.int64)])
    assert prepare['complete'] and not prepare['model_training'] and not prepare['eval_data_opened']
    assert row['config_sha256'] == '9554bc439b530b226d0b49ff7f0b7db514514249add498de2be7cfc1ba60a2ed'
    assert prepare['npz_artifact']['sha256'] == artifacts['prepared_v1.npz']['sha256']
    flat = features.reshape(-1, 724).astype(np.float64); y = np.repeat(labels, 15)
    mean = flat.mean(axis=0); std = np.maximum(flat.std(axis=0), 1e-6)
    def check_metrics(prediction, expected):
        confusion = np.bincount(y.astype(np.int64) * 3 + prediction.astype(np.int64), minlength=9).reshape(3, 3)
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        f1 = np.divide(2 * confusion.diagonal(), denominator, out=np.zeros(3), where=denominator != 0)
        assert confusion.tolist() == expected['confusion']
        np.testing.assert_allclose([np.trace(confusion) / len(y), f1.mean()], [expected['accuracy'], expected['macro_f1']], rtol=0, atol=1e-12)
    for method, parameter_count in [('energy', 15), ('mlp', 23299)]:
        report = json.loads((ROOT / artifacts[f'{method}_v1.json']['path']).read_bytes())
        assert report['complete'] and report['prepare_report_sha256'] == artifacts['prepare_v1.json']['sha256']
        assert report['model_training'] and not report['eval_data_opened'] and report['provenance_unchanged']
        assert report['provenance'] == report['provenance_after']
        assert report['npz_artifact']['sha256'] == artifacts[f'{method}_v1.npz']['sha256']
        assert report['provenance']['pilot_sha256'] == '83e034a7f4409af3de2e0cf72ca2179bf9dc40b5e3718cf7d0cc40d84a376709'
        assert report['parameters'] == parameter_count and report['shared_normalizer'] and report['shared_weights']
        with np.load(ROOT / artifacts[f'{method}_v1.npz']['path'], allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['mean'], mean); np.testing.assert_array_equal(saved['std'], std)
            parameters = [saved[f'parameter_{i}'] for i in range(2 if method == 'energy' else 4)]
            assert sum(p.size for p in parameters) == parameter_count
            x = ((flat - mean) / std)[:, :4 if method == 'energy' else 724]
            logits = x @ parameters[0] + parameters[1]
            if method == 'mlp': logits = np.maximum(logits, 0) @ parameters[2] + parameters[3]
            prediction = np.argmax(logits, axis=1)
            np.testing.assert_array_equal(prediction.reshape(256, 15), saved['predictions'])
            assert np.isfinite(saved['loss_trace']).all() and saved['loss_trace'][-1] < saved['loss_trace'][0]
        check_metrics(prediction, report['fit_only'])
        for cls in range(3): check_metrics(np.full(len(y), cls), report['controls'][str(cls)])
        check_metrics(np.full(len(y), 2), report['controls']['train_prior'])
    assert row['boundaries']['training_only'] and not row['boundaries']['generalization_established'] and not row['boundaries']['role_gain_established']


def test_locata_native_qualification_saved_windows_and_labels() -> None:
    import numpy as np
    import pytest
    from autorole.data import locata_activity_features as front

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-native-qualification-v1-20261021')
    assert len(row['artifacts']) == 2
    for artifact in row['artifacts']:
        path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    result = json.loads((ROOT / row['raw_result']).read_bytes())
    assert result['complete'] and result['pcm_samples_decoded'] and result['features_computed']
    assert not result['model_training'] and not result['eval_data_opened']
    assert (result['frames'], result['channels'], result['sample_rate_hz']) == (2867119, 15, 48000)
    assert result['endpoint_count'] == 2975 and result['endpoint_target_counts'] == [227, 1207, 1541]
    assert result['full_interval_target_counts'] == [231171, 1157074, 1478874]
    assert row['boundaries']['whole_member_crc_verified'] and not row['boundaries']['task_quality_or_role_evidence']
    with np.load(ROOT / row['artifacts'][1]['path'], allow_pickle=False) as saved:
        cuts = saved['cuts'].copy(); features = saved['features'].copy()
    assert cuts.tolist() == [12000, 725280, 1439520, 2152800, 2867040]
    assert features.shape == (5, 15, 724) and features.dtype == np.float32 and np.isfinite(features).all()
    directory = json.loads((ROOT / 'outputs/p1r_spatial/locata_zip_metadata_v1.json').read_bytes())
    activity = json.loads((ROOT / 'outputs/p1r_spatial/locata_activity_metadata_v1.json').read_bytes())
    base = 'dev/task4/recording1/dicit/'
    with _locata_cached_zip(directory, activity['new_attempts']) as archive:
        labels = [np.fromstring(archive.read(base + name).decode().split('\n', 1)[1], sep=' ', dtype=np.uint8)
                  for name in ('VAD_dicit_talker1.txt', 'VAD_dicit_talker2.txt')]
    assert all(len(label) == 2867119 and np.all(label <= 1) for label in labels)
    target = labels[0] + labels[1]; endpoints = np.arange(12000, 2867119, 960)
    assert np.bincount(target, minlength=3).tolist() == result['full_interval_target_counts']
    assert np.bincount(target[endpoints], minlength=3).tolist() == result['endpoint_target_counts']
    wave = Path(result['wave_path'])
    if not wave.exists(): pytest.skip('external verified WAV is absent')
    with front.VerifiedLocataWave(wave, Path(result['verification_report_path']), expected_verification_sha256=result['verification_report_sha256']) as reader:
        for i, cut in enumerate(cuts):
            block = reader.history(int(cut), range(15))
            for channel in range(15):
                np.testing.assert_array_equal(front.activity_features(block[:, channel]), features[i, channel])


def test_locata_audio_completion_v2_full_member_replay() -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-audio-materialization-completion-v2-20261021')
    assert len(row['artifacts']) == 116
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    for artifact in artifacts.values():
        path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    summary = json.loads((ROOT / row['raw_result']).read_bytes())
    verify_path = ROOT / artifacts['member_verify_v1.json']['path']
    assert MODULE._sha256(verify_path) == 'be5edfc1229478cd169a283e3a37111d706269b4fd82b8edbd5fa317da6082ee'
    verify = json.loads(verify_path.read_bytes())
    reports = [json.loads((ROOT / artifacts[f'request_{i:03}.json']['path']).read_bytes()) for i in range(114)]
    assert summary['request_count'] == summary['full_ranges'] == 114 and summary['new_bytes'] == 237727584
    assert summary['transport_failures'] == summary['accepted_transport_partials'] == 0
    offset = 90404892
    for report in reports:
        assert report['complete'] and report['range_complete'] and report['returncode'] == 0 and report['status'] == 206
        assert report['metrics']['ssl_verify_result'] == 0 and report['provenance']['instrument_sha256'] == 'fff656f8260f22b4972ad06f3afdb227fdcb6d0f3e51c8b50c1cb12b18605742'
        assert report['cache_before'] == offset and report['start'] == 3229292665 + offset
        assert 0 < report['body_bytes'] <= 2097152 and report['end'] == report['start'] + report['body_bytes'] - 1
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195'
        assert report['headers']['Content-Length'] == str(report['body_bytes'])
        offset += report['body_bytes']; assert report['cache_after'] == offset
        assert not report['whole_member_crc_verified'] and not report['pcm_samples_decoded']
    assert reports[-1]['body_bytes'] < 2097152 and offset == 328132476
    assert verify['complete'] and verify['whole_member_crc_verified'] and verify['crc32'] == '613d42c5'
    assert verify['compressed_bytes'] == offset and verify['expanded_bytes'] == 344054472
    assert verify['compressed_sha256'] == summary['cache_after_sha256'] == '48ea7f11879f6ecdfb4aa84f584bc973fb9c7560d2349dc563093af3606d1722'
    assert verify['sha256'] == 'c6524f99af3d3a17244e3eb15d975d88ca8cc2a7dc9405e6a82a93e1beead167'
    assert row['boundaries']['whole_member_crc_verified'] and all(not row['boundaries'][k] for k in ('pcm_samples_decoded', 'features_computed', 'model_training', 'eval_data_opened', 'task_quality_or_role_evidence'))
    cache = Path(verify['compressed_path']); wave = Path(verify['wave_path'])
    if not cache.exists() or not wave.exists(): pytest.skip('external compressed cache or WAV is absent')
    assert cache.stat().st_size >= offset and wave.stat().st_size == verify['expanded_bytes']
    with cache.open('rb') as stream:
        cumulative = hashlib.sha256(); remaining = 90404892
        while remaining:
            chunk = stream.read(min(65536, remaining)); assert chunk
            cumulative.update(chunk); remaining -= len(chunk)
        assert cumulative.hexdigest() == 'c816f876b295b75343d94add547c67a6e16e463b3e8929fd0e8828bccf2f4b3e'
        for report in reports:
            body = hashlib.sha256(); remaining = report['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                body.update(chunk); cumulative.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == report['body_sha256'] and cumulative.hexdigest() == report['cache_after_sha256']
    assert cumulative.hexdigest() == verify['compressed_sha256'] and MODULE._sha256(wave) == verify['sha256']


def test_locata_audio_materialization_scale_retains_partial_and_tls_failure() -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-audio-materialization-scale-v1-20261021')
    assert len(row['artifacts']) == 17
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    for artifact in artifacts.values():
        path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    summary = json.loads((ROOT / row['raw_result']).read_bytes())
    reports = [json.loads((ROOT / artifacts[f'request_{i:03}.json']['path']).read_bytes()) for i in range(16)]
    assert summary['request_count'] == 16 and summary['full_ranges'] == 14 and summary['accepted_transport_partials'] == 1
    assert summary['new_bytes'] == 29522024 and summary['cache_after_bytes'] == 54753308
    offset = 25231284
    for i, report in enumerate(reports[:15]):
        assert report['complete'] and report['status'] == 206 and report['metrics']['ssl_verify_result'] == 0
        assert report['cache_before'] == offset and report['start'] == 3229292665+offset
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195'
        assert report['headers']['Content-Length'] == str(report['end']-report['start']+1)
        assert (report['outcome'], report['returncode'], report['range_complete']) == (('complete', 0, True) if i < 14 else ('transport_partial', 28, False))
        assert 0 < report['body_bytes'] <= 2097152 and (report['body_bytes'] == 2097152 if i < 14 else report['body_bytes'] < 2097152)
        offset += report['body_bytes']; assert report['cache_after'] == offset
        assert not report['whole_member_crc_verified'] and not report['pcm_samples_decoded']
    failed = reports[15]
    assert not failed['complete'] and failed['returncode'] == 35 and failed['status'] is None and failed['body_bytes'] == 0
    assert failed['start'] == 3229292665+offset == 3284045973 and failed['cache_before'] == offset
    assert not summary['whole_member_crc_verified'] and not summary['pcm_samples_decoded']
    for key in ('whole_member_crc_verified', 'pcm_samples_decoded', 'features_computed', 'model_training', 'task_quality_or_role_evidence'):
        assert row['boundaries'][key] is False
    cache = Path(reports[0]['cache_path'])
    if not cache.exists(): pytest.skip('external source cache is not present')
    assert cache.stat().st_size >= offset == 54753308
    with cache.open('rb') as stream:
        cumulative = hashlib.sha256(); remaining = 25231284
        while remaining:
            chunk = stream.read(min(65536, remaining)); assert chunk
            cumulative.update(chunk); remaining -= len(chunk)
        assert cumulative.hexdigest() == '585d272a4efba682caf7b24a259589fc3962964fd6b347f642588c16f49c853b'
        for report in reports[:15]:
            body = hashlib.sha256(); remaining = report['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                cumulative.update(chunk); body.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == report['body_sha256'] and cumulative.hexdigest() == report['cache_after_sha256']
    assert cumulative.hexdigest() == summary['cache_after_sha256'] == '68a637485e4cc65a54d06785fc222a4a2e039ecc0d58a8f2bc039e10afc63a51'


def test_locata_audio_materialization_pilot_replays_historical_cache_prefix() -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-audio-materialization-pilot-v1-20261021")
    assert len(row["artifacts"]) == 13
    artifacts = {Path(a["path"]).name: a for a in row["artifacts"]}
    for artifact in artifacts.values():
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"] and MODULE._sha256(path) == artifact["sha256"]
    summary = json.loads((ROOT / row["raw_result"]).read_bytes())
    reports = [json.loads((ROOT / artifacts[f'request_{i:03}.json']["path"]).read_bytes()) for i in range(12)]
    assert summary["request_count"] == summary["full_ranges"] == 12 and summary["new_bytes"] == 12*2097152
    assert summary["accepted_transport_partials"] == 0 and summary["cache_after_bytes"] == 25231284
    for i, report in enumerate(reports):
        start = 3229358125 + i*2097152; end = start+2097151
        assert report["complete"] and report["range_complete"] and report["outcome"] == "complete"
        assert report["status"] == 206 and report["returncode"] == 0 and report["metrics"]["ssl_verify_result"] == 0
        assert (report["start"], report["end"], report["body_bytes"]) == (start, end, 2097152)
        assert report["headers"]["Content-Range"] == f'bytes {start}-{end}/6207354195' and report["headers"]["Content-Length"] == "2097152"
        assert report["cache_before"] == 65460+i*2097152 and report["cache_after"] == 65460+(i+1)*2097152
        assert not report["whole_member_crc_verified"] and not report["pcm_samples_decoded"] and not report["cache_payload_complete"]
    assert not summary["whole_member_crc_verified"] and not summary["pcm_samples_decoded"]
    for key in ("whole_member_crc_verified", "pcm_samples_decoded", "features_computed", "model_training", "task_quality_or_role_evidence"):
        assert row["boundaries"][key] is False
    path = Path(summary["cache_path"])
    if not path.exists(): pytest.skip("external source cache is not present")
    assert path.stat().st_size >= summary["cache_after_bytes"]
    retained = json.loads((ROOT / "outputs/p1r_spatial/locata_wav_header_v1/chunk_1.json").read_bytes())
    assert MODULE._sha256(ROOT / "outputs/p1r_spatial/locata_wav_header_v1/chunk_1.json") == "0ad81a6170745afe7dcc40bcf2ccdf971374315e2cb5e46df198bfc6dae8e546"
    prefix = base64.b64decode(retained["body_base64"], validate=True)[76:]
    with path.open('rb') as stream:
        first = stream.read(65460); assert first == prefix
        cumulative = hashlib.sha256(first)
        for report in reports:
            chunk = stream.read(2097152)
            assert len(chunk) == 2097152 and hashlib.sha256(chunk).hexdigest() == report["body_sha256"]
            cumulative.update(chunk)
            assert cumulative.hexdigest() == report["cache_after_sha256"]
    assert cumulative.hexdigest() == summary["cache_after_sha256"]


def test_locata_recording2_wav_header_replays_retained_prefix() -> None:
    import struct
    import zlib

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-recording2-wav-header-v1-20261021')
    assert len(row['artifacts']) == 2
    artifacts = {Path(a['path']).name: a for a in row['artifacts']}
    assert [artifacts[f'chunk_{i}.json']['sha256'] for i in range(2)] == ['e689054ff24c46d79836c1c7c67860ef36028527fc3632ce40fab9a7e207bc18', 'a6bd07f09a4500b036f6e24916a4eceb320c03b7efd89a1856b44ae15134b5ef']
    chunks = []
    for i, (start, end) in enumerate(((3912648277, 3912648306), (3912648307, 3912713842))):
        artifact = artifacts[f'chunk_{i}.json']; path = ROOT / artifact['path']
        assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
        report = json.loads(path.read_bytes()); body = base64.b64decode(report['body_base64'], validate=True)
        assert report['complete'] and report['returncode'] == 0 and report['status'] == 206 and report['metrics']['ssl_verify_result'] == 0
        assert report['provenance']['instrument_sha256'] == '5c65a49bff7a8362b75842bad44f8bb6707c6c6cd85153dffbff7727b686dcb5'
        assert (report['start'], report['end'], len(body)) == (start, end, end-start+1)
        assert report['headers']['Content-Range'] == f'bytes {start}-{end}/6207354195' and report['headers']['Content-Length'] == str(len(body))
        assert hashlib.sha256(body).hexdigest() == report['body_sha256'] and not report['pcm_samples_decoded'] and not report['whole_member_crc_verified']
        chunks.append((report, body))
    directory_path = ROOT / 'outputs/p1r_spatial/locata_zip_metadata_v1.json'
    assert MODULE._sha256(directory_path) == '2446ce868d5df9a0c0bfc8947001a48c0eaf8476f163badb2509e375619880ff'
    with _locata_cached_zip(json.loads(directory_path.read_bytes())) as archive:
        info = archive.getinfo('dev/task4/recording2/dicit/audio_array_dicit.wav')
    assert (info.header_offset, info.compress_size, info.file_size, info.CRC, info.compress_type) == (3912648277, 344312956, 360775872, 0x4e30412c, 8)
    sig, _, flags, method, _, _, crc, compressed, size, namelen, extralen = struct.unpack('<IHHHHHIIIHH', chunks[0][1])
    assert (sig, flags, method, crc, compressed, size, namelen, extralen) == (0x04034b50, 0, 8, info.CRC, info.compress_size, info.file_size, 48, 28)
    assert chunks[1][1][:namelen].decode() == info.filename and info.header_offset + 30 + namelen + extralen == 3912648383
    compressed_prefix = chunks[1][1][namelen+extralen:]; assert len(compressed_prefix) == 65460
    prefix = zlib.decompressobj(-15).decompress(compressed_prefix, 192)
    assert len(prefix) == 192 and prefix[:4] == b'RIFF' and prefix[8:12] == b'WAVE' and struct.unpack_from('<I', prefix, 4)[0] + 8 == info.file_size
    offset = 12; fmt = None
    while offset + 8 <= len(prefix):
        kind, length = struct.unpack_from('<4sI', prefix, offset); start = offset + 8
        if kind == b'fmt ': fmt = struct.unpack_from('<HHIIHH', prefix, start)
        if kind == b'data': break
        assert start + length <= len(prefix); offset = start + length + (length & 1)
    assert kind == b'data' and fmt == (3, 15, 48000, 5760000, 120, 64)
    assert (start, length, length // 120) == (192, 360775680, 3006464)
    wav = chunks[1][0]['wave_header']
    assert (wav['format'], wav['channels'], wav['sample_rate_hz'], wav['byte_rate'], wav['block_align'], wav['bits_per_sample'], wav['data_offset'], wav['data_bytes'], wav['frames'], wav['decoded_header_bytes']) == (*fmt, 192, 360775680, 3006464, 192)
    assert not row['boundaries']['whole_member_crc_verified'] and not row['boundaries']['pcm_samples_decoded'] and not row['boundaries']['vad_labels_opened']


def test_locata_wav_header_replays_retained_prefix() -> None:
    import struct
    import zlib

    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-wav-header-v1-20261020")
    assert len(row["artifacts"]) == 3
    artifacts = {Path(a["path"]).name: a for a in row["artifacts"]}
    for artifact in artifacts.values():
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"] and MODULE._sha256(path) == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    chunks = [json.loads((ROOT / artifacts[f"chunk_{i}.json"]["path"]).read_bytes()) for i in range(2)]
    bodies = []
    for i, (chunk, start, end) in enumerate(zip(chunks, (3229292559, 3229292589), (3229292588, 3229358124))):
        body = base64.b64decode(chunk["body_base64"], validate=True)
        assert chunk["index"] == i and chunk["complete"] and chunk["status"] == 206
        assert (chunk["start"], chunk["end"]) == (start, end)
        assert chunk["headers"]["Content-Range"] == f'bytes {start}-{end}/6207354195'
        assert len(body) == chunk["body_bytes"] == end-start+1 and hashlib.sha256(body).hexdigest() == chunk["body_sha256"]
        bodies.append(body)
    directory = json.loads((ROOT / "outputs/p1r_spatial/locata_zip_metadata_v1.json").read_bytes())
    name = "dev/task4/recording1/dicit/audio_array_dicit.wav"
    with _locata_cached_zip(directory) as archive:
        info = archive.getinfo(name)
    assert (info.header_offset, info.compress_size, info.file_size, info.CRC, info.compress_type) == (3229292559, 328132476, 344054472, 0x613d42c5, 8)
    sig, _, flags, method, _, _, crc, compressed, size, namelen, extralen = struct.unpack('<IHHHHHIIIHH', bodies[0])
    assert (sig, flags, method, crc, compressed, size) == (0x04034b50, 0, 8, info.CRC, info.compress_size, info.file_size)
    assert bodies[1][:namelen].decode('utf-8') == name
    prefix = zlib.decompressobj(-15).decompress(bodies[1][namelen+extralen:], 65536)
    assert prefix[:4] == b'RIFF' and prefix[8:12] == b'WAVE' and struct.unpack_from('<I', prefix, 4)[0] + 8 == info.file_size
    offset = 12; fmt = None
    while offset + 8 <= len(prefix):
        kind, length = struct.unpack_from('<4sI', prefix, offset); start = offset+8
        if kind == b'fmt ': fmt = struct.unpack_from('<HHIIHH', prefix, start)
        if kind == b'data': break
        assert start+length <= len(prefix)
        offset = start+length+(length & 1)
    assert kind == b'data' and fmt == (3, 15, 48000, 5760000, 120, 64)
    assert start == 192 and length == 344054280 and length//120 == 2867119
    assert result['complete'] and result['wav']['declared_frames'] == 2867119
    assert result['whole_member_crc_verified'] is False and result['pcm_samples_decoded'] is False and result['full_member_incomplete']


def test_locata_geometry_recovery_replays_retained_pose_bytes() -> None:
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    old = next(r for r in rows if r["id"] == "autorole-p1r-locata-geometry-metadata-v1-20261020")
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-geometry-recovery-v1-20261020")
    assert len(row["artifacts"]) == 13
    for artifact in [*old["artifacts"], *row["artifacts"]]:
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"] and MODULE._sha256(path) == artifact["sha256"]
    prior = [json.loads((ROOT / a["path"]).read_bytes()) for a in old["artifacts"]]
    assert prior[0]["complete"] and not prior[1]["complete"] and prior[1]["body_bytes"] == 462976
    attempts = prior + [json.loads((ROOT / a["path"]).read_bytes()) for a in row["artifacts"] if Path(a["path"]).name.startswith("chunk_")]
    attempts.sort(key=lambda x: x["start"])
    position = 3195504918
    parts = []
    for i, attempt in enumerate(attempts):
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert attempt["start"] == position and attempt["status"] == 206
        assert attempt["headers"]["Content-Range"] == f'bytes {attempt["start"]}-{attempt["end"]}/6207354195'
        assert len(body) == attempt["body_bytes"] and hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
        assert (i == 1 and not attempt["complete"]) or (i != 1 and attempt["complete"] and len(body) == attempt["end"] - attempt["start"] + 1)
        parts.append(body); position += len(body)
    assert len(attempts) == 14 and position == 3199912159
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    directory = json.loads((ROOT / "outputs/p1r_spatial/locata_zip_metadata_v1.json").read_bytes())
    activity = json.loads((ROOT / "outputs/p1r_spatial/locata_activity_metadata_v1.json").read_bytes())
    span = b"".join(parts)
    # This cache entry assembles previously verified bytes; it is not a network response.
    cache = {"start": 3195504918, "end": position - 1, "bytes": len(span), "body_base64": base64.b64encode(span).decode(), "body_sha256": hashlib.sha256(span).hexdigest(), "status": 206, "headers": {"Content-Range": f'bytes 3195504918-{position-1}/6207354195'}}
    with _locata_cached_zip(directory, [*activity["new_attempts"], cache]) as archive:
        bodies = [archive.read(member["name"]) for member in result["members"]]
        reference = archive.read("dev/task4/recording1/dicit/required_time.txt")
    for member, body in zip(result["members"], bodies):
        assert len(body) == member["bytes"] and hashlib.sha256(body).hexdigest() == member["sha256"]
        assert f'{binascii.crc32(body) & 0xffffffff:08x}' == member["crc32"] and member["crc_verified"]
    parsed = []
    for body in bodies:
        header, payload = body.split(b"\n", 1); names = header.decode("ascii").split()
        values = np.fromstring(payload.decode("ascii"), sep=" ").reshape(-1, len(names))
        assert values.shape[0] == 7169 and np.isfinite(values).all()
        parsed.append((names, values))
    reference = np.fromstring(reference.split(b"\n", 1)[1].decode("ascii"), sep=" ").reshape(-1, 7)
    clock = ["year", "month", "day", "hour", "minute", "second"]
    for names, values in parsed:
        assert np.array_equal(values[:, [names.index(k) for k in clock]], reference[:, :6])
    names, a = parsed[0]
    xyz = lambda names, v, prefix='': v[:, [names.index(prefix + axis) for axis in 'xyz']]
    pos = xyz(names, a); rot = a[:, [names.index(f'rotation_{i}{j}') for i in range(1, 4) for j in range(1, 4)]].reshape(-1, 3, 3)
    mics = np.stack([xyz(names, a, f'mic{i}_') for i in range(1, 16)], axis=1)
    nominal = np.array([(0.96,0,0),(0.64,0,0),(0.32,0,0),(0.16,0,0),(0.08,0,0),(0.04,0,0),(0,0,0),(0.96,0,0.32),(-0.04,0,0),(-0.08,0,0),(-0.16,0,0),(-0.32,0,0),(-0.64,0,0),(-0.96,0,0),(-0.96,0,0.32)])
    local = np.einsum('tji,tmj->tmi', rot, mics - pos[:, None, :])
    assert np.max(np.abs(rot.transpose(0, 2, 1) @ rot - np.eye(3))) <= 1e-6
    assert np.max(np.abs(np.linalg.det(rot) - 1)) <= 1e-6
    assert np.linalg.norm(local - nominal[None, :, :], axis=2).max() <= 0.02
    for n, v in parsed[1:]:
        delta = xyz(n, v) - pos; transformed = np.einsum('tji,tj->ti', rot, delta)
        assert np.max(np.abs(np.linalg.norm(transformed, axis=1) - np.linalg.norm(delta, axis=1))) <= 1e-6
    duplicate = np.all(reference[1:, :6] == reference[:-1, :6], axis=1)
    changed = np.any(np.diff(a, axis=0) != 0, axis=1)
    assert int(duplicate.sum()) == int((duplicate & changed).sum()) == 420
    assert result["complete"] and result["geometry_semantics_admitted"]


def test_locata_sample_clock_tail_preserves_terminal_partial() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-tail-v1-20261020")
    parent = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-recovery-v1-20261020")
    original = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-v1-20261020")
    assert len(row["artifacts"]) == 3
    prior = {Path(a["path"]).name: a for r in (parent, original) for a in r["artifacts"]}
    prefix = prior["prefix_diagnostic_recovery_v1.json"]
    prefix_raw = (ROOT / prefix["path"]).read_bytes()
    assert len(prefix_raw) == prefix["size_bytes"] and hashlib.sha256(prefix_raw).hexdigest() == prefix["sha256"]
    prefix_record = json.loads(prefix_raw)
    assert prefix_record["complete"] and not prefix_record["clock_admitted"] and not prefix_record["full_member_CRC_verified"]
    records = []
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
        records.append(json.loads(raw))
    records.sort(key=lambda r: r["index"])
    assert [r["index"] for r in records] == [0, 1, 2]
    assert len({r["instrument_source"] for r in records}) == 1
    assert all(r["prior_bindings"] == records[0]["prior_bindings"] for r in records)
    assert all("no audio or eval" in r["scope"] for r in records)
    assert all(r["prepare_sha256"] == prior["prepare_v1.json"]["sha256"] for r in records)
    assert all(r["recovery_source_sha256"] == hashlib.sha256(prefix_record["instrument_source"].encode()).hexdigest() for r in records)
    for binding in records[0]["prior_bindings"]:
        artifact = prior[binding["name"]]
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"] == binding["sha256"]
    expected = [(3215301945, 3215433016), (3215433017, 3215564088), (3215564089, 3215695160)]
    for record, (start, end) in zip(records, expected):
        attempt = record["attempt"]
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert (attempt["start"], attempt["end"]) == (start, end)
        assert len(body) == attempt["bytes"] and hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
        if record["index"] < 2:
            assert record["complete"] and attempt["status"] == 206 and len(body) == 131072
            assert attempt["headers"]["Content-Range"] == f"bytes {start}-{end}/6207354195"
            assert int(attempt["headers"]["Content-Length"]) == 131072
        else:
            assert not record["complete"] and attempt["status"] is None and not body
            assert attempt["body_sha256"] == hashlib.sha256(b"").hexdigest()
            assert attempt["deadline_seconds"] == 18 and "URLError" in attempt["error"] and "18 seconds" in attempt["error"]
    assert 3215732188 - expected[2][0] + 1 == 168100
    assert not any("finalize" in a["path"] or "tail_chunk_3" in a["path"] for a in row["artifacts"])


def test_locata_sample_clock_preserves_partial_ranges_without_admission() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-v1-20261020")
    artifacts = {a["path"]: a for a in row["artifacts"]}
    for path, artifact in artifacts.items():
        raw = (ROOT / path).read_bytes()
        assert len(raw) == artifact["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    prepare_path = next(p for p in artifacts if p.endswith("/prepare_v1.json"))
    prepare_raw = (ROOT / prepare_path).read_bytes()
    prepare = json.loads(prepare_raw)
    assert len(prepare_raw) == artifacts[prepare_path]["size_bytes"]
    assert hashlib.sha256(prepare_raw).hexdigest() == artifacts[prepare_path]["sha256"]
    assert hashlib.sha256(prepare["instrument_source"].encode()).hexdigest() == prepare["source_sha256"]
    assert prepare["activity_sha256"] == "fcd325820e4f2d47ba1a297d542416af04b95adeadc6299f751ece174cb37c3b"
    assert prepare["complete"] and prepare["no_audio"] and prepare["no_eval"]
    ranges = [tuple(x) for x in prepare["ranges"]]
    assert ranges[0][0] == 3207830841 and ranges[-1][1] == 3215732188
    assert len(ranges) == 8 and all(end >= start and end - start + 1 <= 1048576 for start, end in ranges)
    assert all(ranges[i][1] + 1 == ranges[i + 1][0] for i in range(7))
    assert sum(end - start + 1 for start, end in ranges) == 7901348
    assert len(prepare["attempts"]) == 2
    for attempt in prepare["attempts"]:
        assert attempt["status"] == 206
        assert attempt["headers"]["Content-Range"] == f'bytes {attempt["start"]}-{attempt["end"]}/6207354195'
        assert int(attempt["headers"]["Content-Length"]) == attempt["bytes"]
        assert "Content-Encoding" not in attempt["headers"]
    chunks = sorted(p for p in artifacts if "/chunk_" in p and p.endswith(".json"))
    assert len(chunks) == 3 and not any(p.endswith("finalize_v1.json") for p in artifacts)
    received = []
    for path in chunks:
        raw = (ROOT / path).read_bytes()
        record = json.loads(raw)
        assert len(raw) == artifacts[path]["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == artifacts[path]["sha256"]
        assert record["activity_sha256"] == prepare["activity_sha256"]
        assert record["source_sha256"] == prepare["source_sha256"]
        assert record["instrument_source"] == prepare["instrument_source"]
        assert hashlib.sha256(record["instrument_source"].encode()).hexdigest() == record["source_sha256"]
        assert record["no_audio"] and record["no_eval"]
        if record["complete"]:
            assert len(record["attempts"]) == 1
            attempt = next(a for a in record["attempts"] if a.get("body_base64"))
            body = base64.b64decode(attempt["body_base64"], validate=True)
            assert len(body) == attempt["bytes"] == record["end"] - record["start"] + 1
            assert hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
            assert attempt["status"] == 206
            assert attempt["headers"]["Content-Range"] == f'bytes {record["start"]}-{record["end"]}/6207354195'
            assert int(attempt["headers"]["Content-Length"]) == len(body)
            assert "Content-Encoding" not in attempt["headers"]
            received.append((record["start"], record["end"]))
        else:
            assert record["action"] == 2 and "TimeoutError" in record["terminal_error"]
            assert len(record["attempts"]) == 1 and record["attempts"][0]["status"] is None
            assert not record["attempts"][0].get("body_base64") and record["attempts"][0].get("bytes", 0) == 0
    assert received == [tuple(prepare["ranges"][0]), tuple(prepare["ranges"][1])]
    assert not prepare["clock_admitted"]


def test_locata_sample_clock_recovery_preserves_partial_ranges() -> None:
    import zlib
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-recovery-v1-20261020")
    parent = next(r for r in rows if r["id"] == "autorole-p1r-locata-sample-clock-v1-20261020")
    artifacts = {a["path"]: a for a in row["artifacts"]}
    parent_artifacts = {a["path"]: a for a in parent["artifacts"]}
    assert len(artifacts) == 7 and len(parent_artifacts) == 5
    for path, artifact in {**parent_artifacts, **artifacts}.items():
        raw = (ROOT / path).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    assert not any(p.endswith("finalize_recovery_v1.json") for p in artifacts)
    prefix_path = next(p for p in artifacts if p.endswith("prefix_diagnostic_recovery_v1.json"))
    prefix = json.loads((ROOT / prefix_path).read_bytes())
    assert prefix["complete"] and not prefix["full_member_CRC_verified"] and not prefix["clock_admitted"]
    assert prefix["compressed_bytes"] == 2097152 and prefix["grid"]["rows"] == 777127
    prepare_path = next(p for p in parent_artifacts if p.endswith("/prepare_v1.json"))
    prepare_raw = (ROOT / prepare_path).read_bytes()
    prepare = json.loads(prepare_raw)
    chunk_paths = [p for p in artifacts if "/recovery_chunk_" in p and not p.endswith("/recovery_chunk_7.json")]
    chunk_paths += [p for p in parent_artifacts if p.endswith("/chunk_0.json") or p.endswith("/chunk_1.json")]
    assert len(chunk_paths) == 7
    bodies = {}
    for path in chunk_paths:
        record = json.loads((ROOT / path).read_bytes())
        index = int(record.get("index", Path(path).stem.rsplit("_", 1)[-1]))
        attempt = record.get("attempt") or next(a for a in record["attempts"] if a.get("body_base64"))
        body = base64.b64decode(attempt["body_base64"], validate=True)
        assert record["complete"] and attempt["status"] == 206 and len(body) == attempt["bytes"] == 1048576
        assert (attempt["start"], attempt["end"]) == tuple(prepare["ranges"][index])
        assert attempt["headers"]["Content-Range"] == f'bytes {attempt["start"]}-{attempt["end"]}/6207354195'
        assert int(attempt["headers"]["Content-Length"]) == len(body)
        assert hashlib.sha256(body).hexdigest() == attempt["body_sha256"]
        assert record["prepare_sha256"] == hashlib.sha256(prepare_raw).hexdigest()
        bodies[index] = body
    assert sorted(bodies) == list(range(7))
    assert sum(map(len, bodies.values())) == 7340032
    failed = json.loads((ROOT / next(p for p in artifacts if p.endswith("/recovery_chunk_7.json"))).read_bytes())
    attempt = failed["attempt"]
    assert failed["complete"] is False and attempt["status"] == 206
    assert (attempt["start"], attempt["end"]) == tuple(prepare["ranges"][7])
    assert attempt["headers"]["Content-Range"] == f'bytes {attempt["start"]}-{attempt["end"]}/6207354195'
    assert attempt["bytes"] == 131072 and int(attempt["headers"]["Content-Length"]) == 561316
    assert "TimeoutError" in attempt["error"] and attempt["deadline_seconds"] == 18
    partial = base64.b64decode(attempt["body_base64"], validate=True)
    assert len(partial) == attempt["bytes"] and hashlib.sha256(partial).hexdigest() == attempt["body_sha256"]
    assert sum(map(len, bodies.values())) + len(partial) == 7471104
    assert failed["instrument_source"] == prefix["instrument_source"]
    decompressor = zlib.decompressobj(-15)
    inflated = decompressor.decompress(bodies[0] + bodies[1], 100 * 1024 * 1024 + 1)
    assert not decompressor.eof and not decompressor.unconsumed_tail
    assert len(inflated) == prefix["timestamp_bytes"] == 23846270
    assert hashlib.sha256(inflated).hexdigest() == prefix["timestamp_sha256"]
    last = inflated.rfind(b"\n")
    assert len(inflated) - last - 1 == prefix["trailing_partial_line_bytes"] == 20
    header, numeric = inflated[:last+1].split(b"\n", 1)
    assert header.split() == [b"year", b"month", b"day", b"hour", b"minute", b"second"]
    values = np.fromstring(numeric.decode("ascii"), sep=" ").reshape(-1, 6)
    assert values.shape == (777127, 6) and np.isfinite(values).all()
    assert np.all(values[:, :5] == [2017, 8, 19, 15, 4])
    nanoseconds = np.rint(values[:, 5] * 1e9).astype(np.int64)
    expected = nanoseconds[0] + (np.arange(len(nanoseconds), dtype=np.int64) * 62500 + 1) // 3
    assert np.array_equal(nanoseconds, expected) and prefix["grid"]["grid_max_absolute_residual_ns"] == 0
    assert not prepare["clock_admitted"]


def test_locata_public_metadata_does_not_admit_unread_corpus() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-locata-native-metadata-v1-20261020")
    assert len(row["artifacts"]) == 1
    raw = (ROOT / row["raw_result"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["raw_result_sha256"]
    assert len(raw) == row["artifacts"][0]["size_bytes"]
    record = json.loads(raw)
    body = record["original_utf8_response"].encode()
    assert len(body) == record["response_bytes"] == 8867
    assert hashlib.sha256(body).hexdigest() == record["response_sha256"]
    value = json.loads(body)
    assert record["complete"] and record["status"] == 200 and value["id"] == 3630471
    assert value["metadata"]["license"] == record["metadata"]["license"] == {"id": "odc-by"}
    assert record["metadata"]["files"] == [{k: f[k] for k in ("key", "size", "checksum", "links")} for f in value["files"]]
    assert row["boundaries"]["public_metadata_only"] and row["boundaries"]["provider_archive_checksum_declaration_only"]
    assert not any(row["boundaries"][k] for k in ("whole_archive_checksum_verified", "audio_or_VAD_downloaded", "native_clock_admitted", "native_distributed_nodes_admitted", "model_training", "role_evidence"))


def test_subset_ceiling_preserves_exact_oracle_and_illegal_static_decomposition() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-subset-accuracy-ceiling-v1-20261020")
    assert len(row["artifacts"]) == 2
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert len(result["results"]) == 16 and result["posterior_packets_verified"] == 23040
    primary = result["primary"]
    assert [primary[k] for k in ("exact_oracle_correct", "posthoc_fixed_correct", "posthoc_source_fixed_correct", "remaining_instancewise_gap_correct")] == [43, 39, 40, 3]
    assert primary["decision"] == "inconclusive" and row["boundaries"]["prior_oracle_exact_accuracy_confirmed"]
    assert row["boundaries"]["hindsight_controls_illegal"] and not row["boundaries"]["causal_headroom_verified"]
    with np.load(ROOT / result["arrays_artifact"]["path"], allow_pickle=False) as data:
        dev = data["dev_mask"]
        for item in result["results"]:
            key = f'{item["view"]}:{item["model"]}:K{item["budget"]}'
            correct = data[key + ":correct"]
            assert item["candidate_count"] == {1: 10, 2: 45, 3: 120, 10: 1}[item["budget"]]
            assert correct.shape == (item["candidate_count"], 2, 288)
            assert int(correct[:, :, dev].any(axis=0).sum()) == item["exact_accuracy_oracle_dev_correct"] == item["parent_correct_first_trueprob_oracle_dev_correct"]
            assert int(correct[:, :, dev].sum(axis=(1, 2)).max()) == item["posthoc_dev_best_fixed_correct"]
            assert int(correct[:, :, dev].sum(axis=2).max(axis=0).sum()) == item["posthoc_dev_source_fixed_correct"]
            choice = data[key + ":exact_oracle_indices"]
            assert np.array_equal(np.take_along_axis(correct, choice[None], axis=0)[0], correct.any(axis=0))
            assert item["hindsight_controls_illegal_not_teacher"] and item["oracle_all10_adc_samples"] == 160000


def test_paid_prefix_retains_matched_cost_and_saved_wire_replay() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-paid-prefix-v1-20261020")
    assert len(row["artifacts"]) == 11
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    folder = ROOT / "outputs/p1r_spatial/mini_paid_prefix_v1"
    audit = json.loads((folder / "audit_v1.json").read_bytes())
    assert len(result["results"]) == audit["rows_verified"] == 40
    assert (audit["score_packets_verified"], audit["posterior_packets_verified"], audit["grant_packets_verified"]) == (10368, 23040, 6912)
    assert len(audit["paired_intervals"]) == 14 and audit["max_independent_ridge_weight_delta"] < 1e-8
    assert not result["primary"]["interest_not_novelty"] and not row["boundaries"]["interest_gate_passed"]
    for key in ("static_cost_matched_ADC", "current_full_posteriors_not_adaptive_inputs", "saved_wire_replay_not_full_independent"):
        assert row["boundaries"][key]
    assert not row["boundaries"]["measured_energy"] and not row["boundaries"]["persistent_role_necessary"]
    with np.load(folder / "arrays_v1.npz", allow_pickle=False) as data:
        labels, groups, fit, dev = data["labels"], data["groups"], data["fit_mask"], data["dev_mask"]
        assert (fit.sum(), dev.sum(), len(set(groups[dev]))) == (256, 32, 10)
        assert not np.any(fit & dev) and not set(groups[fit]).intersection(groups[dev])
        for rec in result["results"]:
            key = f'{rec["view"]}:{rec["model"]}:{rec["policy"]}'
            p, costs = data["prob:" + key], data["cost:" + key]
            assert p.shape == (2, 288, 8) and costs.shape == (2, 288, 13)
            for phase, mask in (("fit", fit), ("dev", dev)):
                assert np.mean(p[:, mask].argmax(axis=-1) == labels[mask][None, :]) == rec[phase]["accuracy"]
            privileged = rec["policy"].startswith(("true_source_", "illegal_oracle"))
            assert rec["causal_under_assumed_protocol"] is not privileged
        for policy, correct, tx in (("pair_ridge_K2", 37, 294.625), ("static_K3", 38, 120.0)):
            key = "stored_scale:AB_mlp:" + policy
            p, cost, choices = data["prob:" + key], data["cost:" + key], data["choice:" + key]
            assert np.sum(p[:, dev].argmax(axis=-1) == labels[dev][None, :]) == correct
            assert np.all(cost[:, dev, 0] == 48000) and cost[:, dev, 1].mean() == tx
            assert choices.shape == (2, 288, 2 if policy == "pair_ridge_K2" else 3)


def test_measured_mean_alignment_is_shared_fit_only_and_retained() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-measured-mean-alignment-v1-20261020")
    assert len(row["artifacts"]) == 3
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    folder = ROOT / "outputs/p1r_spatial/mini_measured_mean_alignment_v1"
    transfer = ROOT / "outputs/p1r_spatial/mini_measured_transfer_v1"
    audit = json.loads((folder / "audit_v1.json").read_bytes())
    assert (len(result["results"]), len(result["individual_nodes"])) == (84, 240)
    assert (audit["policy_rows_verified"], audit["individual_rows_verified"]) == (84, 240)
    assert audit["max_probability_delta"] == audit["max_offset_delta"] == 0
    assert result["primary"]["interest_not_novelty"] and not row["boundaries"]["persistent_role_necessary"]
    with np.load(folder / "arrays_v1.npz", allow_pickle=False) as data, np.load(ROOT / "outputs/p1r_spatial/mini_semantic_curve_v1/models_features_v1.npz", allow_pickle=False) as curve:
        fit, dev, labels = data["fit_mask"], data["dev_mask"], data["labels"]
        assert (fit.sum(), dev.sum()) == (256, 32) and not np.any(fit & dev)
        assert data["probabilities"].shape == (2, 2, 2, 10, 288, 3, 8)
        means = []
        for j in range(4):
            with np.load(transfer / f"stage{j}_v1.npz", allow_pickle=False) as stage:
                assert np.array_equal(stage["fit_mask"], fit)
                means.append(stage["spectral_features"][:, :, fit].reshape(2, 5, 256, 7, 40).mean(axis=(1, 2, 3)))
        band = np.mean(means, axis=0) - curve["256_spectral_mean"].reshape(7, 40).mean(axis=0)
        np.testing.assert_allclose(data["offsets"][:, 1], band, rtol=0, atol=1e-12)
        np.testing.assert_allclose(data["offsets"][:, 0], np.broadcast_to(band.mean(axis=1)[:, None], (2, 40)), rtol=0, atol=1e-12)
        for policy, correct in (("global_K2", 40), ("mean_K10", 39)):
            p = data["unit_filter_l2:band40:AB_mlp:" + policy][:, dev]
            assert np.sum(p.argmax(axis=-1) == labels[dev][None, :]) == correct
        p = data["unit_filter_l2:scalar:AB_mlp:global_K2"][:, dev]
        assert np.sum(p.argmax(axis=-1) == labels[dev][None, :]) == 32
    assert row["boundaries"]["known_alignment_not_novelty"] and row["boundaries"]["saved_replay_not_full_independent_experiment"]


def test_measured_transfer_retains_frozen_controls_and_opportunity_boundary() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-measured-transfer-v1-20261020")
    assert len(row["artifacts"]) == 13
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    folder = ROOT / "outputs/p1r_spatial/mini_measured_transfer_v1"
    prepare = json.loads((folder / "prepare_v1.json").read_bytes())
    audit = json.loads((folder / "audit_v1.json").read_bytes())
    assert prepare["delay_16k_samples"] == 32 and prepare["h16_shape"] == [2, 10, 16064]
    with np.load(folder / "filters_v1.npz", allow_pickle=False) as filters:
        assert filters["h48"].shape == (2, 10, 48000) and filters["h16"].shape == (2, 10, 16064)
        assert filters["g"].shape == (193,) and np.argmax(abs(filters["reference_h16"])) == 32
    assert len(result["results"]) == audit["policy_rows_verified"] == 56
    assert result["static_selections"]["unit_filter_l2:AB_mlp:K2"]["global"] == [2, 3]
    assert not result["primary"]["interest_not_novelty"] and not row["boundaries"]["interest_gate_passed"]
    assert audit["sentinel_count"] == 32 and audit["filter_max_abs_delta"] == audit["max_probability_delta"] == audit["max_sentinel_feature_delta"] == 0
    assert audit["max_sentinel_probability_delta"] < 1e-12
    assert "not full independent reproduction" in audit["scope"] and "native joint" in result["scope"]
    with np.load(folder / "final_arrays_v1.npz", allow_pickle=False) as data:
        labels, groups, fit, dev = data["labels"], data["groups"], data["fit_mask"], data["dev_mask"]
        assert data["probabilities"].shape == (2, 2, 10, 288, 4, 8)
        assert (fit.sum(), dev.sum(), len(set(groups[dev]))) == (256, 32, 10)
        assert not np.any(fit & dev) and not set(groups[fit]).intersection(groups[dev])
        for policy, correct in (("mean_K10", 27), ("global_K2", 29), ("illegal_oracle_K2", 34), ("source_aware_K2", 30)):
            p = data["unit_filter_l2:AB_mlp:" + policy][:, dev]
            assert np.sum(p.argmax(axis=-1) == labels[dev][None, :]) == correct
        assert np.sum(data["stored_scale:AB_mlp:global_K2"][:, dev].argmax(axis=-1) == labels[dev][None, :]) == 35
    assert result["reference_metrics"]["dry"]["AB_mlp"]["pilot_dev"]["accuracy"] == 22 / 32
    assert result["reference_metrics"]["reference"]["AB_mlp"]["pilot_dev"]["accuracy"] == 23 / 32
    assert row["boundaries"]["illegal_oracle_not_deployable"] and not row["boundaries"]["persistent_role_necessary"]


def test_fresh_validation_source_preserves_preselected_speaker_cohort() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-fresh-validation-source-v1-20261020")
    final_raw = (ROOT / row["raw_result"]).read_bytes()
    assert hashlib.sha256(final_raw).hexdigest() == row["raw_result_sha256"]
    final = json.loads(final_raw)
    plan_raw = (ROOT / "outputs/p1r_spatial/speech_commands_validation_v1/plan_v1.json").read_bytes()
    plan = json.loads(plan_raw)
    assert final["complete"] and not final["errors"] and not final["missing_indices"]
    assert final["plan_sha256"] == hashlib.sha256(plan_raw).hexdigest()
    assert len(plan["cohort"]) == len(final["clips"]) == 64
    assert [x["index"] for x in final["clips"]] == list(range(64))
    assert {x["source_split"] for x in plan["cohort"]} == {"validation"}
    assert sorted(sum(x["label"] == label for x in plan["cohort"]) for label in {x["label"] for x in plan["cohort"]}) == [8] * 8
    for label in {x["label"] for x in plan["cohort"]}:
        assert len({x["group"] for x in plan["cohort"] if x["label"] == label}) == 8
    for item in plan["cohort"]:
        assert Path(item["name"]).name.split("_nohash_")[0] == item["group"]
        bucket = (int(hashlib.sha1(item["group"].encode()).hexdigest(), 16) % 2**27) * 100 / (2**27 - 1)
        assert bucket < 10
    for item, clip in zip(plan["cohort"], final["clips"]):
        raw = (ROOT / clip["path"]).read_bytes()
        assert len(raw) == clip["size_bytes"] == item["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == clip["sha256"]
        assert f"{binascii.crc32(raw) & 0xffffffff:08x}" == item["crc32"]
    groups = {x["group"] for x in plan["cohort"]}
    with np.load(ROOT / "outputs/p1r_spatial/mini_semantic_curve_v1/models_features_v1.npz", allow_pickle=False) as old:
        assert len(groups) == 25 and len(set(old["groups"])) == 98 and not groups.intersection(old["groups"])


def test_fresh_validation_replays_all_frozen_models_and_preselected_primary() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-semantic-fresh-speaker-validation-v1-20261020")
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    plan = json.loads((ROOT / "outputs/p1r_spatial/speech_commands_validation_v1/plan_v1.json").read_bytes())
    assert result["primary"]["preselected_model"] == "AB_mlp" and result["primary"]["passes_both"]
    assert plan["model_summary_sha256"] == result["model_summary_sha256"]
    assert plan["model_arrays_sha256"] == result["model_arrays_sha256"]
    model_path = ROOT / "outputs/p1r_spatial/mini_semantic_invariance_v1/arrays_v1.npz"
    curve_path = ROOT / "outputs/p1r_spatial/mini_semantic_curve_v1/models_features_v1.npz"
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == result["model_arrays_sha256"]
    assert hashlib.sha256(curve_path.read_bytes()).hexdigest() == result["curve_arrays_sha256"]
    with np.load(ROOT / result["arrays"]["path"], allow_pickle=False) as fresh, np.load(model_path, allow_pickle=False) as model, np.load(curve_path, allow_pickle=False) as curve:
        labels = fresh["labels"]
        cheap = (fresh["cheap_features"] - curve["256_cheap_mean"]) / curve["256_cheap_std"]
        spectral = (fresh["spectral_features"] - curve["256_spectral_mean"]) / curve["256_spectral_std"]
        specs = [("cheap_linear", cheap, curve, "256_cheap_linear", 2)]
        specs += [("baseline_" + n, spectral, curve, "256_spectral_" + n, 2 if n == "linear" else 4) for n in ("linear", "mlp")]
        specs += [(n, spectral, model, n, 2 if n.endswith("linear") else 4) for n in ("A_linear", "A_mlp", "B_linear", "B_mlp", "AB_linear", "AB_mlp", "AB_shuffle")]
        assert len(specs) == len(result["models"]) == 10
        for name, x, parent, prefix, count in specs:
            weights = [parent[f"{prefix}_weight_{i}"] for i in range(count)]
            logits = x @ weights[0] + weights[1] if count == 2 else np.maximum(x @ weights[0] + weights[1], 0) @ weights[2] + weights[3]
            p = np.exp(logits - logits.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(p, fresh[name + "_probabilities"], rtol=0, atol=1e-12)
            assert np.mean(p.argmax(axis=1) == labels) == result["models"][name]["accuracy"]
    assert result["models"]["AB_mlp"]["accuracy"] == 42 / 64
    assert not row["boundaries"]["persistent_role_necessary"] and not row["boundaries"]["augmentation_novelty_claim"]


def test_matched_invariance_replays_same_capacity_and_all_mechanisms() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-semantic-matched-invariance-v1-20261020")
    assert len(row["artifacts"]) == 3
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    expected = {"A_linear": .375, "A_mlp": .53125, "B_linear": .40625, "B_mlp": .46875, "AB_linear": .375, "AB_mlp": .6875, "AB_shuffle": .15625}
    assert {k: v[0]["dev"]["accuracy"] for k, v in result["results"].items()} == expected
    assert result["optimizer_budget"]["linear_example_presentations"] == 51200
    assert result["optimizer_budget"]["mlp_example_presentations"] == 76800
    assert len(result["eval_views"]) == 8
    parent = json.loads((ROOT / "outputs/p1r_spatial/mini_semantic_curve_v1/summary_v1.json").read_bytes())
    with np.load(ROOT / result["arrays"]["path"], allow_pickle=False) as data, np.load(ROOT / parent["array_artifact"]["path"], allow_pickle=False) as old:
        x = (data["eval_spectral_features"] - old["256_spectral_mean"]) / old["256_spectral_std"]
        dev, labels = data["dev_mask"], data["labels"]
        assert (data["fit_mask"].sum(), dev.sum()) == (256, 32)
        for name in expected:
            weights = [data[f"{name}_weight_{i}"] for i in range(2 if name.endswith("linear") else 4)]
            assert sum(w.size for w in weights) == (2248 if len(weights) == 2 else 9256)
            logits = x @ weights[0] + weights[1] if len(weights) == 2 else np.maximum(x @ weights[0] + weights[1], 0) @ weights[2] + weights[3]
            p = np.exp(logits - logits.max(axis=-1, keepdims=True)); p /= p.sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(p, data[name + "_probabilities"], rtol=0, atol=1e-12)
            for k in range(8):
                assert np.mean(p[k, dev].argmax(axis=1) == labels[dev]) == result["results"][name][k]["dev"]["accuracy"]
    plan = json.loads((ROOT / "outputs/p1r_spatial/speech_commands_validation_v1/plan_v1.json").read_bytes())
    assert plan["model_summary_sha256"] == row["raw_result_sha256"] and plan["validation_unique_groups"] == 25
    assert len(plan["cohort"]) == 64 and {x["source_split"] for x in plan["cohort"]} == {"validation"}
    assert not row["boundaries"]["fresh_confirmation"] and not row["boundaries"]["persistent_role_necessary"]


def test_frozen_nuisance_keeps_all_cases_and_paired_crop_strata() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-semantic-frozen-nuisance-v1-20261020")
    assert len(row["artifacts"]) == 2
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert result["identity_feature_max_abs_delta"] == 0
    assert set(result["identity_probability_max_abs_delta"].values()) == {0.0}
    with np.load(ROOT / result["array_artifact"]["path"], allow_pickle=False) as data:
        p, labels, fit, dev = data["probabilities"], data["labels"], data["fit_mask"], data["dev_mask"]
        assert p.shape == (5, 3, 288, 8) and (fit.sum(), dev.sum()) == (256, 32)
        for k, case in enumerate(result["cases"]):
            for j, model in enumerate(result["models"]):
                record = result["results"][model + ":" + case]
                for phase, mask in (("fit", fit), ("dev", dev)):
                    before, after = p[0, j].argmax(axis=1), p[k, j].argmax(axis=1)
                    assert np.mean(after[mask] == labels[mask]) == record[phase]["accuracy"]
                    assert np.sum(before[mask] != after[mask]) == record[phase]["class_flips"]
                    stratum = mask & (data["crop_energy_fraction"][k] <= 0.01)
                    assert stratum.sum() == record[phase]["crop_le_1_percent_stratum"]["n"]
                    if stratum.any():
                        paired = record[phase]["crop_le_1_percent_stratum"]
                        assert np.mean(before[stratum] == labels[stratum]) == paired["identity_metrics"]["accuracy"]
                        assert np.mean(after[stratum] == labels[stratum]) == paired["modified_metrics"]["accuracy"]
    gain = result["results"]["spectral_mlp:gain_0.25"]["dev"]
    assert gain["accuracy"] == 0.40625 and gain["class_flips"] == 16
    assert gain["correct_to_wrong"] == gain["wrong_to_correct"] == 5
    assert row["boundaries"]["no_retraining"] and not row["boundaries"]["explains_all_generalization_failure"]


def test_semantic_coverage_curve_preserves_fixed_models_and_failed_gate() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-semantic-coverage-curve-v1-20261020")
    assert len(row["artifacts"]) == 3
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert result["original_96_feature_max_abs_difference"] == 0
    assert set(result["original_96_probability_max_abs_difference"].values()) == {0.0}
    expected = {"cheap_linear": [0.28125, 0.3125, 0.28125], "spectral_linear": [0.28125, 0.34375, 0.40625], "spectral_mlp": [0.375, 0.375, 0.40625]}
    with np.load(ROOT / result["array_artifact"]["path"], allow_pickle=False) as data:
        labels, dev = data["labels"], data["phases"] == "pilot_dev"
        assert dev.sum() == 32 and len(set(data["groups"][dev])) == 10
        for position, size in enumerate((64, 128, 256)):
            fit = data[f"{size}_fit_mask"]
            assert fit.sum() == size and not np.any(fit & dev)
            assert [np.sum(fit & (labels == k)) for k in range(8)] == [size // 8] * 8
            for name, values in expected.items():
                feature = "cheap" if name == "cheap_linear" else "spectral"
                matrix = data[feature + "_features"]
                np.testing.assert_allclose(data[f"{size}_{feature}_mean"], matrix[fit].mean(axis=0), rtol=0, atol=1e-12)
                p = data[f"{size}_{name}_probabilities"]
                assert np.mean(p[dev].argmax(axis=1) == labels[dev]) == values[position]
                assert result["results"][f"{size}_{name}"]["dev"]["accuracy"] == values[position]
    assert result["results"]["256_shuffle"]["dev"]["accuracy"] == 0.125
    assert result["results"]["256_shuffle"]["fit_permuted_labels"]["accuracy"] == 1.0
    assert not row["boundaries"]["feasibility_gate_passed"] and not row["boundaries"]["fresh_confirmation"]


def test_exact_speech_recovery_completes_original_cohort_without_reselection() -> None:
    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-exact-recovery-v1-20261020")
    assert len(row["artifacts"]) == 426
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert result["complete"] and not result["missing_indices"] and not result["errors"]
    assert [c["index"] for c in result["clips"]] == list(range(288))
    assert len(result["attempts"]) == 68 and result["body_bytes"] == 4456448 <= 5 * 1024**2
    assert all(a["complete_verified"] and a["returncode"] == 0 for a in result["attempts"])
    old = json.loads((ROOT / "outputs/p1r_spatial/speech_commands_expansion_v1/finalize_v1.json").read_bytes())
    recovered = {c["index"]: c for c in result["clips"]}
    assert all(recovered[c["index"]] == c for c in old["clips"])
    assert sum("speech_commands_recovery_v1/clip_" in c["path"] for c in result["clips"]) == 70
    assert row["boundaries"]["old_failure_preserved"] and row["boundaries"]["same_consumed_dev"]
    assert not any(row["boundaries"][k] for k in ("reserved_audio_opened", "reselection", "model_training", "task_performance_gain"))


def test_partial_speech_expansion_retains_tls_failure_and_exact_cohort_recovery_plan() -> None:
    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-expansion-partial-v1-20261020")
    assert len(row["artifacts"]) == 462
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert not result["complete"] and len(result["clips"]) == 218
    assert len(result["missing_indices"]) == 70 and not result["errors"]
    assert result["body_bytes"] == 7864320 and len(result["attempts"]) == 121
    assert all(a["complete_verified"] for a in result["attempts"][:-1])
    failed = result["attempts"][-1]
    assert (failed["returncode"], failed["body_bytes"], failed["response"]) == (35, 0, {})
    assert "TLS" in failed["stderr"] and not failed["complete_verified"]
    old = json.loads((ROOT / "outputs/p1r_spatial/speech_commands_expansion_v1/plan_v1.json").read_bytes())
    recovery_raw = (ROOT / "outputs/p1r_spatial/speech_commands_recovery_v1/plan_v1.json").read_bytes()
    recovery = json.loads(recovery_raw)
    assert hashlib.sha256(recovery_raw).hexdigest() == "8fd9c1695c4bd150ea8eda7db37ce248cdd1964483948c08e0525fe1ca032438"
    assert recovery["cohort"] == old["cohort"]
    assert recovery["missing_indices"] == result["missing_indices"]
    assert all(old["cohort"][i]["phase"] == "pilot_fit" for i in recovery["missing_indices"])
    assert recovery["old_final_sha256"] == row["raw_result_sha256"]
    assert recovery["old_terminal_failure"] == failed
    assert row["boundaries"]["access_failure_not_scientific_negative"]
    assert not any(row["boundaries"][k] for k in ("old_run_retried", "curve_executed", "reserved_audio_opened", "model_training"))


def test_speech_commands_access_failure_is_retained_not_a_task_negative() -> None:
    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-metadata-access-v1-20261020")
    assert len(row["artifacts"]) == 3
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    attempt = result["metadata_attempt"]
    assert (attempt["http_status"], attempt["body_bytes"], attempt["retry_count"]) == ("404", 22, 0)
    assert attempt["returncode"] == 0 and not attempt["complete"]
    assert result["audio_attempt"] is None and result["decision"] == "ACCESS_UNRESOLVED_NOT_DATA_NEGATIVE"
    assert row["boundaries"]["access_failure_not_scientific_negative"]
    assert not row["boundaries"]["task_performance_gain"] and not row["boundaries"]["reserved_audio_opened"]


def test_mini_speech_admission_binds_ranges_groups_and_only_first_train_audio() -> None:
    import io
    import wave

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-mini-admission-v1-20261020")
    assert len(row["artifacts"]) == 11
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert len(result["attempts"]) == 4 <= result["max_requests"]
    assert result["body_bytes"] == sum(a["body_bytes"] for a in result["attempts"]) <= result["body_cap_bytes"]
    for attempt in result["attempts"]:
        assert attempt["complete_verified"] and attempt["returncode"] == 0
        first, last = attempt["range"]
        assert attempt["body_bytes"] == last - first + 1
        assert attempt["response"]["content-range"] == f"bytes {first}-{last}/{result['frozen_total_bytes']}"
        assert attempt["response"]["etag"] == result["frozen_etag"] and attempt["response"]["status"] == "206"
    assert len(result["members"]) == 16020
    assert {sum(c.values()) for c in result["class_split_counts"].values()} == {1000}
    selected = result["selected"]
    assert selected["speaker_group"] == "004ae714" and selected["split"] == "training" and selected["label"] == "down"
    bucket = (int(hashlib.sha1(selected["speaker_group"].encode()).hexdigest(), 16) % 2**27) * 100 / (2**27 - 1)
    assert bucket >= 20
    clip = (ROOT / result["wav"]["path"]).read_bytes()
    member = next(m for m in result["members"] if m["name"] == selected["member"])
    assert f"{binascii.crc32(clip):08x}" == member["crc32"]
    with wave.open(io.BytesIO(clip), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getnframes()) == (1, 16000, 2, 16000)
        assert len(wav.readframes(wav.getnframes())) == 32000
    assert row["boundaries"]["actual_first_training_WAV_verified"]
    assert not any(row["boundaries"][k] for k in ("reserved_audio_opened", "model_training", "task_performance_gain", "persistent_role_necessary"))


def test_grouped_mini_batch_preserves_all_fixed_clips_and_speaker_boundaries() -> None:
    import collections

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-speech-commands-grouped-batch-v1-20261020")
    assert len(row["artifacts"]) == 288
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    plan_raw = (ROOT / "outputs/p1r_spatial/speech_commands_batch_v1/plan_v1.json").read_bytes()
    assert hashlib.sha256(plan_raw).hexdigest() == result["plan_sha256"]
    plan = json.loads(plan_raw)
    assert result["complete"] and not result["missing_indices"] and not result["errors"]
    assert len(result["clips"]) == len(plan["cohort"]) == 96
    counts = collections.Counter((x["label"], x["phase"]) for x in plan["cohort"])
    assert len(counts) == 16 and set(counts.values()) == {8, 4}
    groups = {phase: {x["group"] for x in plan["cohort"] if x["phase"] == phase} for phase in ("pilot_fit", "pilot_dev")}
    assert len(groups["pilot_fit"]) == 21 and len(groups["pilot_dev"]) == 10
    assert not groups["pilot_fit"] & groups["pilot_dev"]
    for entry, clip in zip(plan["cohort"], result["clips"], strict=True):
        assert entry["index"] == clip["index"]
        bucket = (int(hashlib.sha1(entry["group"].encode()).hexdigest(), 16) % 2**27) * 100 / (2**27 - 1)
        assert bucket >= 20
        phase = "pilot_dev" if int(hashlib.sha256(("autorole-mini-pilot-v1/" + entry["group"]).encode()).hexdigest(), 16) % 5 == 0 else "pilot_fit"
        assert entry["phase"] == phase
        raw = (ROOT / clip["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == clip["sha256"] and f"{binascii.crc32(raw):08x}" == entry["crc32"]
    assert len(result["attempts"]) == 95 and result["body_bytes"] == 6225920 <= 8388608
    assert all(a["complete_verified"] for a in result["attempts"])
    assert row["boundaries"]["official_training_only"] and not row["boundaries"]["model_training"]
    assert not row["boundaries"]["official_reserved_audio_opened"]


def test_semantic_pilot_retains_failed_gate_and_replayable_models() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in records if r["id"] == "autorole-p1r-mini-semantic-content-pilot-v1-20261020")
    assert len(row["artifacts"]) == 3
    for artifact in row["artifacts"]:
        raw = (ROOT / artifact["path"]).read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    result = json.loads((ROOT / row["raw_result"]).read_bytes())
    arrays = result["array_artifact"]
    with np.load(ROOT / arrays["path"], allow_pickle=False) as data:
        labels, phases = data["labels"], data["phases"]
        fit, dev = phases == "pilot_fit", phases == "pilot_dev"
        assert (fit.sum(), dev.sum()) == (64, 32)
        assert not set(data["groups"][fit]) & set(data["groups"][dev])
        for key in ("cheap", "spectral"):
            matrix = data[key + "_features"]
            np.testing.assert_array_equal(data[key + "_mean"], matrix[fit].mean(axis=0))
            np.testing.assert_array_equal(data[key + "_std"], np.maximum(matrix[fit].std(axis=0), 1e-6))
        for name in result["models"]:
            key = "cheap" if name == "cheap_linear" else "spectral"
            x = (data[key + "_features"] - data[key + "_mean"]) / data[key + "_std"]
            w = [data[f"{name}_weight_{i}"] for i in range(2 if name.endswith("linear") else 4)]
            logits = x @ w[0] + w[1] if len(w) == 2 else np.maximum(x @ w[0] + w[1], 0) @ w[2] + w[3]
            p = np.exp(logits - logits.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(p, data[name + "_probabilities"], rtol=0, atol=1e-12)
            for phase, mask in (("fit", fit), ("dev", dev)):
                assert np.mean(p[mask].argmax(axis=1) == labels[mask]) == result["models"][name][phase]["accuracy"]
    accuracies = {name: model["dev"]["accuracy"] for name, model in result["models"].items()}
    assert accuracies == {"cheap_linear": 0.28125, "spectral_linear": 0.28125, "spectral_mlp": 0.375, "spectral_mlp_permuted_labels": 0.125}
    assert not any(accuracies[k] >= 0.5 and accuracies[k] - accuracies["cheap_linear"] >= 0.125 for k in ("spectral_linear", "spectral_mlp"))
    assert result["prefix_check"] == {"cut_sample": 8000, "frames_ending_before_or_at_cut": 24, "max_abs_difference": 0.0}
    assert not row["boundaries"]["feasibility_gate_passed"] and not row["boundaries"]["whole_goal_complete"]


def test_measured_filter_gaussian_bridge_is_not_native_or_role_evidence() -> None:
    import numpy as np

    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    matches = [r for r in records if r["id"] == "autorole-p1r-dechorate-gaussian-bridge-v1-20261020"]
    assert len(matches) == 1
    row = matches[0]
    artifact, = row["artifacts"]
    raw = (ROOT / artifact["path"]).read_bytes()
    assert len(raw) == artifact["size_bytes"]
    assert hashlib.sha256(raw).hexdigest() == artifact["sha256"] == row["raw_result_sha256"]
    result = json.loads(raw)
    assert (result["seed"], result["output_samples"], result["filter_samples"], result["burn_samples"], result["fft_length"]) == (81701, 196608, 48000, 47999, 524288)
    assert result["input_shape"] == [2, 244607]
    for item in result["inputs"]:
        path = ROOT / item["path"]
        assert path.stat().st_size == item["size_bytes"] and MODULE._sha256(path) == item["sha256"]
    for case in result["cases"].values():
        theory = np.asarray(case["theoretical_covariance"])
        observed = np.asarray(case["sample_uncentered_second_moment"])
        assert theory.shape == observed.shape == (10, 10)
        np.testing.assert_allclose(theory, theory.T, rtol=0, atol=1e-15)
        assert np.linalg.eigvalsh(theory).min() >= case["psd_lower_bound"]
        assert math.isclose(np.linalg.norm(observed-theory) / np.linalg.norm(theory), case["relative_frobenius_error"])
        assert case["relative_frobenius_error"] <= 0.15 and case["mc_gate_pass"] and case["psd_gate_pass"]
        assert [p["output_cut"] for p in case["prefix_checks"]] == [0, 65536, 131072]
        assert all(p["prefix_pass"] and p["future_changed"] and p["prefix_max_abs_difference"] <= p["tolerance"] for p in case["prefix_checks"])
    independent = np.asarray(result["cases"]["independent"]["theoretical_covariance"])
    coherent = np.asarray(result["cases"]["coherent"]["theoretical_covariance"])
    np.testing.assert_allclose(coherent-independent, result["coherent_minus_independent"], rtol=0, atol=1e-15)
    energy_only = np.asarray(result["energy_only_approximation"])
    assert math.isclose(np.linalg.norm(energy_only-independent) / np.linalg.norm(independent), result["energy_only_relative_error_vs_independent"])
    assert row["boundaries"]["synthetic_linear_gaussian_self_consistency"]
    assert not any(v for k, v in row["boundaries"].items() if k != "synthetic_linear_gaussian_self_consistency")


def test_measured_rir_panel_retains_raws_and_bounds_energy_claims() -> None:
    records = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    matches = [r for r in records if r["id"] == "autorole-p1r-dechorate-measured-panel-v1-20261020"]
    assert len(matches) == 1
    row = matches[0]
    assert len(row["artifacts"]) == 22
    for artifact in row["artifacts"]:
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"]
        assert MODULE._sha256(path) == artifact["sha256"]
    panel = json.loads((ROOT / row["raw_result"]).read_bytes())
    assert panel["schema"] == "autorole.dechorate_paired_panel.v1"
    assert panel["versions"] == {"h5py": "3.14.0", "numpy": "2.5.1", "hdf5": "1.14.6"}
    assert panel["scope"]["filter_energy_is_not_snr_accuracy_or_role_gain"]
    assert all(panel["scope"][key] for key in ("no_training", "no_native_joint", "no_radio", "no_role_gain"))
    assert not panel["scope"]["wall_conditions_known"] and not panel["scope"]["shared_capture_verified"]
    rows = panel["rows"]
    assert len(rows) == 20
    assert {(r["source_index_zero_based"], r["microphone_index_zero_based"]) for r in rows} == {
        (source, mic) for source in range(2) for mic in range(10)
    }
    for item in rows:
        assert 0 < item["speechband_300_3400hz_energy"] <= item["full_energy"]
        assert math.isclose(item["full_energy"], item["parseval_full_energy"], rel_tol=1e-12)
        assert item["global_abs_peak_seconds"] == item["global_abs_peak_sample"] / 48000
    for metric, groups in panel["summary"].items():
        for source in range(2):
            subset = [r for r in rows if r["source_index_zero_based"] == source]
            assert math.isclose(groups[str(source)]["across_ten_mean"], sum(r[metric] for r in subset) / 10)
            for array in range(2):
                values = [r[metric] for r in subset if r["array_index_zero_based"] == array]
                assert len(values) == 5
                assert math.isclose(groups[str(source)]["array_means"][str(array)], sum(values) / 5)
            best = max(subset, key=lambda r: r[metric])["microphone_index_zero_based"]
            assert groups[str(source)]["mic_rank_zero_based"][0] == best
        assert groups["0"]["array_rank"] == [0, 1] and groups["1"]["array_rank"] == [1, 0]
    base = ROOT / "outputs/p1r_spatial/dechorate_small_v1"
    failure = json.loads((base / "failed_reader_v1.json").read_bytes())
    assert failure["error_type"] == "TypeError" and "Reference" in failure["error"]
    assert json.loads((base / "record_metadata.json").read_bytes())["status"] == 410
    assert json.loads((base / "record_hdf5_metadata.json").read_bytes())["metadata"]["license"]["id"] == "cc-by-4.0"
    geometry = json.loads((base / "geometry_timing_v1.json").read_bytes())
    assert geometry["interpretations"]["receiver_as_global"]["inside_room_count"] == 5
    assert geometry["interpretations"]["receiver_as_listener_local"]["inside_room_count"] == 0
    assert all("room000000" in f["root_attrs"]["Title"] and "room_code:020002" in f["root_attrs"]["RoomDescription"] for f in panel["files"])
    assert row["boundaries"]["measured_static_filter_panel_verified"]
    assert not any(value for key, value in row["boundaries"].items() if key != "measured_static_filter_panel_verified")


def test_native_geometry_retains_document_roster_and_physical_points_only() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-native-geometry-v1-20261020")
    artifacts = {Path(a["path"]).name: a for a in row["artifacts"]}
    names = ("libriwasn_native_geometry_document_v1.json", "libriwasn_native_geometry_document_v2.json",
             "libriwasn_native_geometry_v1.json", "libriwasn_native_device_positions_v1.csv",
             "libriwasn_native_source_positions_v1.csv")
    for name in names:
        artifact = artifacts[name]
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["size_bytes"]
        assert MODULE._sha256(path) == artifact["sha256"]
    def load(name):
        return json.loads((ROOT / artifacts[name]["path"]).read_bytes())
    failed, document, geometry = (load(name) for name in names[:3])
    assert failed["document"]["size_bytes"] == 0
    assert not failed["document"]["complete_pdf_received"]
    pdf = base64.b64decode(document["document"]["original_body_base64"], validate=True)
    assert len(pdf) == document["document"]["size_bytes"] == 490615
    assert hashlib.md5(pdf).hexdigest() == document["expected_provider_md5"] == "3d8453c9b38284f3cb880764f406655b"
    assert hashlib.sha256(pdf).hexdigest() == document["document"]["sha256"] == geometry["pdf"]["sha256"]
    assert "Position on Table [cm]" in document["document"]["layout_text"]
    assert "Global Position [m]" in document["document"]["layout_text"]
    for source in geometry["sources"]:
        source_path = ROOT / source["path"]
        assert source_path.stat().st_size == source["size_bytes"]
        assert MODULE._sha256(source_path) == source["sha256"]
    devices, speakers = geometry["devices"], geometry["speakers"]
    assert len(devices) == len({d["native_device_id"] for d in devices}) == 9
    assert len(speakers) == len({s["speaker_number"] for s in speakers}) == 8
    assert geometry["table_corner_m"] == [1.23, 3.12]
    roster = json.loads((ROOT / "outputs/p1r_spatial/libriwasn_v2_bounded_access_v1.json").read_bytes())["archive"]["member_catalog"]
    for d in devices:
        for axis, corner in zip("xy", geometry["table_corner_m"]):
            assert math.isclose(d[f"table_{axis}_cm"] / 100 + corner, d[f"global_{axis}_m"], rel_tol=0, abs_tol=1e-9)
        assert any(d["session0_wav"] == (m if isinstance(m, str) else m.get("name", m.get("path"))) for m in roster)
    for name, expected in zip(names[3:], (devices, speakers)):
        with (ROOT / artifacts[name]["path"]).open(newline="") as stream:
            actual = list(csv.DictReader(stream))
        assert [{k: str(v) for k, v in item.items()} for item in expected] == actual
    assert geometry["device_bbox_m"] == {"min": [1.33, 3.32], "max": [1.89, 4.4]}
    assert math.isclose(geometry["device_pair_separation_m"]["max"], 1.098362417419679)
    assert geometry["device_order"] == [d["native_device_id"] for d in devices]
    assert geometry["source_order"] == [s["speaker_number"] for s in speakers]
    assert len(geometry["device_distances_m"]) == len(geometry["device_source_distances_m"]) == 9
    assert all(len(values) == 9 for values in geometry["device_distances_m"])
    assert all(len(values) == 8 for values in geometry["device_source_distances_m"])
    for i, d in enumerate(devices):
        for j, other in enumerate(devices):
            assert math.isclose(geometry["device_distances_m"][i][j], math.hypot(d["global_x_m"]-other["global_x_m"], d["global_y_m"]-other["global_y_m"]), abs_tol=1e-9)
        for j, other in enumerate(speakers):
            assert math.isclose(geometry["device_source_distances_m"][i][j], math.hypot(d["global_x_m"]-other["global_x_m"], d["global_y_m"]-other["global_y_m"]), abs_tol=1e-9)
    assert geometry["G_phys"] == "published device points only"
    assert geometry["G_radio"] is None and geometry["G_interact"] is None
    assert {"no_clock_proof", "no_audio", "no_training", "no_role_gain",
            "no_channel_positions_inferred", "speaker_numbers_not_mapped_to_annotation_ids"} <= set(geometry["scope"])
    assert geometry["validation"]["failure_injection_cases_rejected"] == 4
    assert row["boundaries"]["native_geometry_verified"]
    assert not any(v for k, v in row["boundaries"].items() if k != "native_geometry_verified")


def test_segment_reference_retains_author_blob_without_alignment_claim() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libricss-segment-reference-v1-20261020")
    path = ROOT / row["raw_result"]
    artifact = next(a for a in row["artifacts"] if a["path"] == row["raw_result"])
    assert path.stat().st_size == artifact["size_bytes"]
    assert MODULE._sha256(path) == artifact["sha256"] == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    reference = result["reference"]
    body = reference["original_utf8_body"].encode()
    assert len(body) == reference["size_bytes"] == 903
    assert hashlib.sha256(body).hexdigest() == reference["sha256"]
    assert hashlib.sha1(b"blob 903\0" + body).hexdigest() == reference["expected_git_blob"] == "8daf56be5bd7275bb225e76aa09fe8dc1c1d8fea"
    assert reference["matches_author_tree"] and not reference["parse_error_lines"]
    assert len(reference["parsed_rows"]) == 4
    original_rows = [line.split() for line in body.decode().splitlines()
                     if line.strip() and not line.startswith(";;")]
    assert [(r["recording"], r["channel"], r["speaker"], r["start_seconds"], r["end_seconds"],
             r["label"], r["transcript_word_count"]) for r in reference["parsed_rows"]] == [
        (r[0], r[1], r[2], float(r[3]), float(r[4]), r[5], len(r[6:])) for r in original_rows]
    assert all(r["speaker"] == "A" and r["start_seconds"] < r["end_seconds"] for r in reference["parsed_rows"])
    interpretation = result["interpretation"]
    assert not any(interpretation[k] for k in ("global_segment_offset_known", "labels_are_samplewise_VAD", "native_libriwasn_alignment_verified", "speaker_slot_to_native_csv_ID_map_known"))
    assert not any(result["measurement_boundary"][k] for k in ("native_clock_verified", "new_role_gain", "training_or_model_evaluation"))
    assert row["boundaries"]["author_reference_verified"]
    assert not any(v for k, v in row["boundaries"].items() if k != "author_reference_verified")
    probe_artifact = next(a for a in row["artifacts"] if a["kind"] == "original_release_head_only_access_probe")
    probe_path = ROOT / probe_artifact["path"]
    assert probe_path.stat().st_size == probe_artifact["size_bytes"]
    assert MODULE._sha256(probe_path) == probe_artifact["sha256"]
    probe = json.loads(probe_path.read_bytes())
    assert probe["method"] == "HEAD" and "--head" in probe["command"]
    assert probe["requested_bounds"] == {"max_header_bytes": 65536, "max_redirects": 2,
                                          "max_seconds": 8, "requests": 1, "retries": 0}
    assert not any(flag in probe["command"] for flag in ("--insecure", "-k", "--cookie", "--cookie-jar"))
    assert probe["returncode"] == 35 and probe["response"] == {} and not probe["sanitized_headers"]


def test_locata_recording2_audio_pilot_independent_replay(tmp_path) -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-recording2-audio-pilot-v1-20261021')
    index = tmp_path / 'index.jsonl'; index.write_text(json.dumps(row) + '\n')
    assert validate_index(index, expect_rows=1, require_local=True)['verified_local_artifacts'] == 12
    assert len(row['artifacts']) == 12 and row['raw_result'] == row['artifacts'][-1]['path']
    header_raw = (ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_1.json').read_bytes()
    assert hashlib.sha256(header_raw).hexdigest() == 'a6bd07f09a4500b036f6e24916a4eceb320c03b7efd89a1856b44ae15134b5ef'
    header = json.loads(header_raw)
    prefix = base64.b64decode(header['body_base64'], validate=True)[76:]
    assert len(prefix) == 65460
    offset = len(prefix); reports = []
    for i, artifact in enumerate(row['artifacts']):
        path = ROOT / artifact['path']; raw = path.read_bytes()
        assert path.name == f'chunk_{i:03}.json' and len(raw) == artifact['size_bytes']
        assert hashlib.sha256(raw).hexdigest() == artifact['sha256']
        report = json.loads(raw); reports.append(report)
        assert report['complete'] and report['range_complete'] and report['outcome'] == 'complete'
        assert report['status'] == 206 and report['returncode'] == 0 and report['metrics']['ssl_verify_result'] == 0
        assert report['cache_before'] == offset and report['start'] == 3912648383 + offset
        assert report['body_bytes'] == 2097152 and report['end'] == report['start'] + 2097151
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195'
        assert report['headers']['Content-Length'] == '2097152'
        assert report['source_recording'] == 'dev/task4/recording2/dicit'
        assert report['member'] == 'dev/task4/recording2/dicit/audio_array_dicit.wav'
        assert report['prefix_artifact_sha256'] == hashlib.sha256(header_raw).hexdigest()
        assert (report['declared_payload_offset'], report['declared_compressed_bytes'], report['declared_expanded_bytes'], report['declared_crc32'], report['declared_prefix_bytes']) == (3912648383, 344312956, 360775872, '4e30412c', 65460)
        assert not report['pcm_samples_decoded'] and not report['whole_member_crc_verified'] and not report['cache_payload_complete']
        offset += report['body_bytes']; assert report['cache_after'] == offset
    assert offset == 25231284 and reports[-1]['cache_after_sha256'] == '41773b8854c88ae4a850043f08b7b63f0c80727330640c019815047de59e2fb3'
    cache = Path(reports[0]['cache_path'])
    if not cache.exists(): pytest.skip('external compressed source cache absent; retained report checks passed')
    assert cache.stat().st_size >= offset
    with cache.open('rb') as stream:
        assert stream.read(len(prefix)) == prefix
        cumulative = hashlib.sha256(prefix)
        for report in reports:
            body = hashlib.sha256(); remaining = report['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                body.update(chunk); cumulative.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == report['body_sha256']
            assert cumulative.hexdigest() == report['cache_after_sha256']


def test_locata_recording2_audio_continuation_failure_replay(tmp_path) -> None:
    import pytest

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-recording2-audio-continuation-failure-v1-20261021')
    index = tmp_path / 'index.jsonl'; index.write_text(json.dumps(row) + '\n')
    assert validate_index(index, expect_rows=1, require_local=True)['verified_local_artifacts'] == 119
    assert len(row['artifacts']) == 119 and row['raw_result'] == row['artifacts'][-1]['path']
    header_raw = (ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_1.json').read_bytes()
    pin = 'a6bd07f09a4500b036f6e24916a4eceb320c03b7efd89a1856b44ae15134b5ef'
    assert hashlib.sha256(header_raw).hexdigest() == pin
    prefix = base64.b64decode(json.loads(header_raw)['body_base64'], validate=True)[76:]
    assert len(prefix) == 65460
    reports = []; offset = len(prefix)
    for i, artifact in enumerate(row['artifacts']):
        path = ROOT / artifact['path']; raw = path.read_bytes()
        assert path.name == f'chunk_{i:03}.json' and len(raw) == artifact['size_bytes']
        assert hashlib.sha256(raw).hexdigest() == artifact['sha256']
        report = json.loads(raw); reports.append(report)
        assert report['source_recording'] == 'dev/task4/recording2/dicit'
        assert report['member'] == 'dev/task4/recording2/dicit/audio_array_dicit.wav'
        assert report['prefix_artifact_sha256'] == pin
        assert (report['declared_payload_offset'], report['declared_compressed_bytes'], report['declared_expanded_bytes'], report['declared_crc32'], report['declared_prefix_bytes']) == (3912648383, 344312956, 360775872, '4e30412c', 65460)
        assert not report['pcm_samples_decoded'] and not report['whole_member_crc_verified'] and not report['cache_payload_complete']
        assert report['cache_before'] == offset and report['start'] == 3912648383 + offset
        assert report['end'] == report['start'] + 2097151
        if i == 118:
            assert not report['complete'] and not report['range_complete'] and report['returncode'] == 28
            assert report['status'] is None and report['headers'] == {} and report['body_bytes'] == 0
            assert report['body_sha256'] == hashlib.sha256(b'').hexdigest()
            assert report['metrics']['http_code'] == 0 and report['metrics']['ssl_verify_result'] == 1
            assert report['metrics']['time_total'] == 8.002683 and report['metrics']['size_download'] == 0
            continue
        assert report['complete'] and report['range_complete'] and report['outcome'] == 'complete'
        assert report['status'] == 206 and report['returncode'] == 0 and report['metrics']['ssl_verify_result'] == 0
        assert report['body_bytes'] == 2097152 and report['headers']['Content-Length'] == '2097152'
        assert report['headers']['Content-Range'] == f'bytes {report["start"]}-{report["end"]}/6207354195'
        offset += report['body_bytes']; assert report['cache_after'] == offset
    expected = 'e5b3d66da83681b35729c118e27983dd42333a5c0d7f02ca0021743db8924767'
    assert offset == 247529396 and reports[117]['cache_after_sha256'] == expected
    assert row['raw_result_sha256'] == '7894708168213487dce751139393d9236b723dfe47adb019a73cbad64eac8906'
    cache = Path(reports[0]['cache_path'])
    if not cache.exists(): pytest.skip('external compressed source cache absent; retained report checks passed')
    assert cache.stat().st_size >= offset
    with cache.open('rb') as stream:
        assert stream.read(len(prefix)) == prefix
        cumulative = hashlib.sha256(prefix)
        for report in reports[:118]:
            body = hashlib.sha256(); remaining = report['body_bytes']
            while remaining:
                chunk = stream.read(min(65536, remaining)); assert chunk
                body.update(chunk); cumulative.update(chunk); remaining -= len(chunk)
            assert body.hexdigest() == report['body_sha256']
            assert cumulative.hexdigest() == report['cache_after_sha256']
        assert cumulative.hexdigest() == expected and stream.tell() == reports[-1]['cache_before']


def test_locata_boundary_shift_independent_replay(tmp_path) -> None:
    import numpy as np
    import struct
    import zlib

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    def row(name): return next(r for r in rows if r['id'] == name)
    entry = row('autorole-p1r-locata-boundary-shift-v1-20261021')
    index = tmp_path / 'index.jsonl'; index.write_text(json.dumps(entry) + '\n')
    assert validate_index(index, expect_rows=1, require_local=True)['verified_local_artifacts'] == 3
    for artifact in entry['artifacts']:
        path = ROOT / artifact['path']; assert path.stat().st_size == artifact['size_bytes'] and MODULE._sha256(path) == artifact['sha256']
    report = json.loads((ROOT / entry['raw_result']).read_bytes())
    assert report['complete'] and report['csv_rows'] == 192 and report['provenance_before'] == report['provenance_after']
    assert not report['source_pcm_opened'] and not report['model_training'] and not report['recording3_opened']
    directory_row = row('autorole-p1r-locata-zip-metadata-v1-20261020')
    activity_row = row('autorole-p1r-locata-activity-metadata-v1-20261020')
    for item in (directory_row, activity_row): assert MODULE._sha256(ROOT / item['raw_result']) == item['raw_result_sha256']
    directory = json.loads((ROOT / directory_row['raw_result']).read_bytes())
    activity = json.loads((ROOT / activity_row['raw_result']).read_bytes())
    with _locata_cached_zip(directory, activity['new_attempts']) as archive:
        bodies1 = [archive.read('dev/task4/recording1/dicit/VAD_dicit_talker%d.txt' % n) for n in (1, 2)]
    meta = row('autorole-p1r-locata-recording2-metadata-qualification-v1-20261021')
    bodies2 = []
    for i in (0, 2):
        reports = []
        for artifact in meta['artifacts'][i:i+2]:
            raw = (ROOT / artifact['path']).read_bytes(); assert len(raw) == artifact['size_bytes'] and hashlib.sha256(raw).hexdigest() == artifact['sha256']
            item = json.loads(raw); body = base64.b64decode(item['body_base64'], validate=True)
            assert item['complete'] and hashlib.sha256(body).hexdigest() == item['body_sha256']; reports.append(body)
        _, _, _, _, _, _, crc, compressed, size, namelen, extra = struct.unpack('<IHHHHHIIIHH', reports[0])
        payload = reports[1][namelen+extra:]; assert len(payload) == compressed
        decoder = zlib.decompressobj(-15); body = decoder.decompress(payload, size+1)
        assert decoder.eof and not decoder.unused_data and len(body) == size and binascii.crc32(body) == crc
        bodies2.append(body)
    targets = []
    for bodies, frames in ((bodies1, 2867119), (bodies2, 3006464)):
        vad = []
        for body in bodies:
            header, numeric = body.split(b'\n', 1); assert header.strip() == b'VAD'
            values = np.fromstring(numeric.decode('ascii'), sep=' ', dtype=np.uint8)
            assert len(values) == frames and np.all(values <= 1); vad.append(values)
        targets.append(vad[0] + vad[1])
    ages = np.load(ROOT / entry['artifacts'][2]['path'], allow_pickle=False)
    fusion_path = Path(report['fusion_npz']['path']); assert MODULE._sha256(fusion_path) == report['fusion_npz']['sha256']
    fusion_report = json.loads((ROOT / 'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json').read_bytes())
    assert MODULE._sha256(ROOT / 'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json') == report['fusion_sha256']
    with np.load(fusion_path, allow_pickle=False) as fusion:
        inputs = []
        for split, target in enumerate(targets, 1):
            source = report['inputs'][split-1]; assert MODULE._sha256(Path(source['path'])) == source['sha256']
            with np.load(source['path'], allow_pickle=False) as saved:
                cuts = saved['cuts'].copy(); labels = saved['labels'].copy(); features = saved['features'].copy()
            np.testing.assert_array_equal(labels, target[cuts]); np.testing.assert_array_equal(cuts, fusion[f'r{split}_cuts'])
            transitions = np.flatnonzero(target[1:] != target[:-1]) + 1
            actual = np.array([int(cut - max((int(t) for t in transitions if t <= cut), default=cut+1)) for cut in cuts])
            bins = np.where(actual < 0, 0, np.where(actual < 1920, 1, np.where(actual < 9600, 2, 3)))
            np.testing.assert_array_equal(transitions, ages[f'r{split}_transitions']); np.testing.assert_array_equal(actual, ages[f'r{split}_ages']); np.testing.assert_array_equal(bins, ages[f'r{split}_bins'])
            inputs.append((labels, features, bins))
        with (ROOT / entry['artifacts'][1]['path']).open(newline='') as stream: table = list(csv.DictReader(stream))
        assert len(table) == 192 and len({(r['model'], r['recording'], r['control'], r['bin']) for r in table}) == 192
        masks = {'all': lambda b: b >= 0, 'initial_unknown': lambda b: b == 0, 'near40': lambda b: b == 1, 'mid200': lambda b: b == 2, 'near_under200': lambda b: (b == 1) | (b == 2), 'stable200plus': lambda b: b == 3}
        for item in table:
            method, split, control, name = item['model'], int(item['recording']), item['control'], item['bin']
            labels, _, bins = inputs[split-1]; probs = fusion[method+'_posterior'][split-1]; mask = masks[name](bins)
            if control == 'pooled_mono': pred = probs.argmax(axis=2)[mask].reshape(-1); truth = np.repeat(labels[mask], 15)
            else:
                if control == 'all15': subset = list(range(15))
                else:
                    k = int(control[-1]); group = fusion_report['summaries'][method][str(k)]
                    subset = group['r1_selected_subset' if control.startswith('r1_') else 'r2_in_sample_subset']
                pred = probs[mask][:, subset, :].mean(axis=1, dtype=np.float64).argmax(axis=1); truth = labels[mask]
            data = json.loads(item['metrics_json']); assert data == report['analyses'][method][f'r{split}'][control]['slices'][name]
            conf = np.bincount(truth.astype(np.int64)*3 + pred, minlength=9).reshape(3, 3)
            assert data['support'] == len(truth) and data['unique_timecuts'] == int(mask.sum()) and data['metrics']['confusion'] == conf.tolist()
            denominator = conf.sum(0) + conf.sum(1)
            f1 = np.divide(2*conf.diagonal(), denominator, out=np.zeros(3), where=denominator != 0)
            np.testing.assert_allclose(data['metrics']['per_class_f1'], f1, atol=1e-12)
            if len(truth): assert abs(data['metrics']['accuracy'] - np.trace(conf)/len(truth)) < 1e-12
            assert abs(data['metrics']['macro_f1'] - f1.mean()) < 1e-12
            counts = conf.sum(axis=1); errors = counts - conf.diagonal()
            assert data['class_counts'] == counts.tolist()
            for c in range(3):
                if counts[c]: assert abs(data['class_error'][c] - errors[c]/counts[c]) < 1e-12
                else: assert data['class_error'][c] is None
            if np.all(counts):
                std = np.dot(np.bincount(labels, minlength=3)/len(labels), errors/counts)
                assert abs(data['standardized_error']-std) < 1e-12
            else: assert data['standardized_error'] is None
            if control not in ('pooled_mono', 'all15'):
                oracle = fusion[method+'_oracle'][(1,2,4).index(k),split-1][mask].astype(bool)
                assert data['oracle_correct'] == int(oracle.sum()) and data['oracle_recoverable_errors'] == int((oracle & (pred != truth)).sum())
                assert data['oracle_class_correct'] == [int((oracle & (truth == c)).sum()) for c in range(3)]
                assert data['oracle_unavailable_errors'] == int((~oracle & (pred != truth)).sum())
        for method in ('energy', 'mlp'):
            for split, (labels, _, _) in enumerate(inputs, 1):
                for k in (1, 2, 4):
                    subset = fusion_report['summaries'][method][str(k)]['r1_selected_subset']
                    p = fusion[method+'_posterior'][split-1][:, subset, :].mean(axis=1, dtype=np.float64); pred = p.argmax(axis=1); confidence = p.max(axis=1)
                    detail = report['analyses'][method][f'r{split}'][f'r1_chosen_K{k}']['confidence']
                    for c in range(3):
                        for name, mask in (('correct', (labels == c) & (pred == labels)), ('wrong', (labels == c) & (pred != labels))):
                            part = confidence[mask]; rec = detail[str(c)][name]; assert rec['support'] == len(part)
                            if len(part): np.testing.assert_allclose([rec['mean'], rec['median']], [part.mean(), np.median(part)], atol=1e-12)
    with np.load(report['models']['mlp']['npz_path'], allow_pickle=False) as model: mean, std = model['mean'], model['std']
    vectors = {}
    for split, (labels, features, _) in enumerate(inputs):
        z = (features.astype(np.float64)-mean)/std
        for group, span in (('energy4', slice(0,4)), ('logmel720', slice(4,724))):
            for key in ('all', '0', '1', '2'):
                chosen = z if key == 'all' else z[labels == int(key)]; value = chosen[..., span]; rec = report['feature_shift'][split][group][key]
                assert rec['feature_values'] == value.size and rec['support_cuts'] == len(chosen)
                assert rec['abs_gt5'] == int((np.abs(value)>5).sum()) and rec['abs_gt10'] == int((np.abs(value)>10).sum())
                assert abs(rec['mean_z'] - value.mean()) < 1e-12
                assert abs(rec['rms_z'] - np.sqrt(np.mean(value*value))) < 1e-12
                vectors[split,group,key] = value.mean(axis=(0,1))
    for group in ('energy4','logmel720'):
        for key in ('all','0','1','2'):
            shift = np.sqrt(np.mean((vectors[1,group,key]-vectors[0,group,key])**2))
            assert abs(shift-report['mean_vector_difference_rms'][group][key]) < 1e-12
    result = report['analyses']['mlp']['r2']; near = result['r1_chosen_K1']['slices']['near_under200']; stable = result['r1_chosen_K1']['slices']['stable200plus']
    assert (near['support'], near['class_counts'], stable['support'], stable['class_counts']) == (64,[11,34,19],177,[29,78,70])
    assert (near['support']-np.trace(near['metrics']['confusion']), stable['support']-np.trace(stable['metrics']['confusion'])) == (25,38)
    assert near['standardized_error'] < 2*stable['standardized_error'] and result['priority_r1_chosen_K1'] == 'mixed'


def test_locata_direct_decoders_independent_exhaustive_replay(tmp_path) -> None:
    import itertools
    import numpy as np

    rows = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    entries = [next(r for r in rows if r['id'] == f'autorole-p1r-locata-{name}-v1-20261021') for name in ('confidence-gate','certainty-weighted')]
    index = tmp_path/'index.jsonl'; index.write_text(''.join(json.dumps(r)+'\n' for r in entries))
    assert validate_index(index, expect_rows=2, require_local=True)['verified_local_artifacts'] == 6
    mean_path = ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json'
    mean = json.loads(mean_path.read_bytes()); assert MODULE._sha256(mean_path) == '277a76b5fb177cd500a21893cd0cac06539f9a40ba48b7e438fac4bff58740a0'
    ppath = ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/posteriors_v1.npz'
    assert MODULE._sha256(ppath) == '8fcadd9dff897a649c34d457e20adea3e52a4fbfad6d59ef6c2ee3d2511597e8'
    posterior = np.load(ppath, allow_pickle=False)
    def predict(active, decoder):
        if decoder == 'confidence_gate':
            return active[np.arange(len(active)), active.max(axis=2).argmax(axis=1)].argmax(axis=1)
        values = active.astype(np.float64); total = values.sum(axis=2, keepdims=True)
        normalized = np.divide(values, total, out=np.full_like(values, 1/3), where=total>0)
        logp = np.zeros_like(normalized); np.log(normalized, out=logp, where=normalized>0)
        weight = np.clip(1 + (normalized*logp).sum(axis=2)/np.log(3), 0, 1)
        denom = weight.sum(axis=1, keepdims=True)
        weight = np.divide(weight, denom, out=np.full_like(weight, 1/active.shape[1]), where=denom>1e-12)
        return (values*weight[:,:,None]).sum(axis=1).argmax(axis=1)
    def scores(labels, pred):
        conf = np.bincount(labels.astype(np.int64)*3+pred, minlength=9).reshape(3,3)
        denominator = conf.sum(0)+conf.sum(1)
        f1 = np.divide(2*conf.diagonal(), denominator, out=np.zeros(3), where=denominator != 0)
        return conf, float(np.trace(conf)/len(labels)), float(f1.mean()), f1
    for entry in entries:
        for item in entry['artifacts']:
            path = ROOT/item['path']; assert path.stat().st_size == item['size_bytes'] and MODULE._sha256(path) == item['sha256']
        report = json.loads((ROOT/entry['raw_result']).read_bytes()); decoder = report['decoder']
        assert report['complete'] and report['csv_rows'] == 5940 and report['provenance_before'] == report['provenance_after']
        assert not report['source_pcm_opened'] and not report['model_training'] and not report['recording3_opened']
        assert report['exploratory_positive_flag'] == {'energy':False,'mlp':False}
        assert report['mean_fusion_sha256'] == MODULE._sha256(mean_path) and report['mean_posterior_artifact']['sha256'] == MODULE._sha256(ppath)
        saved = np.load(ROOT/entry['artifacts'][2]['path'], allow_pickle=False)
        assert not any('posterior' in name for name in saved.files)
        assert all(saved[name].ndim <= 3 and saved[name].shape != (2,256,15,3) for name in saved.files)
        with (ROOT/entry['artifacts'][1]['path']).open(newline='') as f: table = list(csv.DictReader(f))
        assert len(table) == 5940
        for method in ('energy','mlp'):
            positive = False
            for split in (1,2):
                labels = posterior[f'r{split}_labels']; probs = posterior[method+'_posterior'][split-1]
                np.testing.assert_array_equal(saved[f'r{split}_labels'], labels)
                for ki,k in enumerate((1,2,4)):
                    candidates = [r for r in table if r['model'] == method and int(r['recording']) == split and int(r['k']) == k]
                    subsets = list(itertools.combinations(range(15), k)); assert len(candidates) == len(subsets)
                    scored = []; oracle = np.zeros(256, dtype=bool)
                    for item, subset in zip(candidates, subsets):
                        assert tuple(map(int,item['subset'].split('|'))) == subset
                        pred = predict(probs[:,subset,:], decoder); conf, acc, macro, f1 = scores(labels,pred)
                        assert json.loads(item['confusion']) == conf.tolist()
                        np.testing.assert_allclose([float(item['accuracy']),float(item['macro_f1']),*[float(item[f'f1_class_{c}']) for c in range(3)]],[acc,macro,*f1],atol=1e-14)
                        if k == 1: np.testing.assert_array_equal(pred, probs[:,subset,:].mean(axis=1,dtype=np.float64).argmax(axis=1))
                        oracle |= pred == labels; scored.append((subset,macro,acc,pred,f1))
                    np.testing.assert_array_equal(saved[method+'_oracle'][ki,split-1],oracle)
                    detail = report['summaries'][method][str(k)]; current = detail[f'r{split}']
                    assert current['oracle_correct'] == int(oracle.sum())
                    assert current['oracle_class_correct'] == [int((oracle & (labels==c)).sum()) for c in range(3)]
                    best = min(scored,key=lambda x:(-x[1],-x[2],x[0])); accbest = min(scored,key=lambda x:(-x[2],-x[1],x[0]))
                    assert detail['r1_selected_subset' if split==1 else 'r2_in_sample_subset'] == list(best[0])
                    assert current['controls']['best_static_accuracy']['subset'] == list(accbest[0])
                    assert abs(current['oracle_minus_best_static_accuracy']-(oracle.mean()-accbest[2])) < 1e-14
                    for label, key in (('r1_selected','r1_selected_subset'),('r2_in_sample','r2_in_sample_subset')):
                        chosen = next(x for x in scored if list(x[0])==detail[key]); control = current['controls'][label]
                        np.testing.assert_allclose([control['accuracy'],control['macro_f1'],*control['per_class_f1']],[chosen[2],chosen[1],*chosen[4]],atol=1e-14)
                    for label, key in (('mean_r1_selected','r1_selected_subset'),('mean_r2_in_sample','r2_in_sample_subset')):
                        subset = mean['summaries'][method][str(k)][key]; chosen = next(x for x in scored if list(x[0])==subset)
                        oldpred = probs[:,subset,:].mean(axis=1,dtype=np.float64).argmax(axis=1); _,oldacc,oldf,oldclass = scores(labels,oldpred)
                        control = current['controls'][label]
                        np.testing.assert_array_equal(saved[f'{method}_r{split}_k{k}_{label}'],chosen[3])
                        np.testing.assert_allclose([control['accuracy'],control['macro_f1'],control['delta_accuracy'],control['delta_macro_f1'],control['delta_class1_f1']],[chosen[2],chosen[1],chosen[2]-oldacc,chosen[1]-oldf,chosen[4][1]-oldclass[1]],atol=1e-14)
                        if split==2 and label=='mean_r1_selected' and k in (2,4): positive |= chosen[1]-oldf>.01 and chosen[2]-oldacc>=0 and chosen[4][1]-oldclass[1]>=0
                    cost = detail['fixed_cost']; assert (cost['history_samples'],cost['frontend_calls'],cost['classifier_calls'],cost['float32_posterior_payload_bytes'],cost['classifier_macs']) == (9600*k,k,k,12*k,k*(12 if method=='energy' else 23264))
                pred = predict(probs,decoder); conf,acc,macro,f1 = scores(labels,pred)
                ref = report['summaries'][method][f'r{split}_all15']; assert ref['metrics']['confusion'] == conf.tolist()
                np.testing.assert_allclose([ref['metrics']['accuracy'],ref['metrics']['macro_f1'],*ref['metrics']['per_class_f1']],[acc,macro,*f1],atol=1e-14)
                assert ref['cost']['history_samples'] == 144000 and ref['cost']['float32_posterior_payload_bytes'] == 180
            assert positive == report['exploratory_positive_flag'][method] == False


def test_locata_crossfit_independent_forward_replay(tmp_path) -> None:
    import numpy as np

    rows = [json.loads(line) for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-crossfit-v1-20261021')
    index = tmp_path/'index.jsonl'; index.write_text(json.dumps(row)+'\n')
    assert validate_index(index,expect_rows=1,require_local=True)['verified_local_artifacts'] == 8
    assert len(row['artifacts']) == 8 and sum(a['size_bytes'] for a in row['artifacts']) == 844167
    for item in row['artifacts']:
        path = ROOT/item['path']; assert path.stat().st_size == item['size_bytes'] and MODULE._sha256(path) == item['sha256']
    prepare = ROOT/'outputs/p1r_spatial/locata_train_signal_v1/prepare_v1.json'
    assert MODULE._sha256(prepare) == 'ac14eca33ead8bda517c4af4da1ca9877f6430b7519ae6ee028cbcf5fd91a58f'
    report = json.loads(prepare.read_bytes()); source = Path(report['npz_artifact']['path'])
    assert MODULE._sha256(source) == report['npz_artifact']['sha256'] == '8c610d82a6391c1133afc86173d636c25839d116bd25bead7fe156e86bfdd5bd'
    with np.load(source,allow_pickle=False) as data: features,labels,cuts = data['features'],data['labels'],data['cuts']
    assert features.shape == (256,15,724) and features.dtype == np.float32 and np.isfinite(features).all()
    oof = np.empty((256,15,3),dtype=np.float32); coverage = np.zeros(256,dtype=np.uint8)
    def metric(y,p):
        confusion = np.bincount(y.astype(np.int64)*3+p.astype(np.int64),minlength=9).reshape(3,3)
        den = confusion.sum(0)+confusion.sum(1)
        f = np.divide(2*confusion.diagonal(),den,out=np.zeros(3),where=den!=0)
        return confusion, np.trace(confusion)/len(y), f.mean(), f
    for fold in range(4):
        j = ROOT/f'outputs/p1r_spatial/locata_crossfit_v1/fold{fold}.json'; n = ROOT/f'outputs/p1r_spatial/locata_crossfit_v1/fold{fold}.npz'
        r = json.loads(j.read_bytes()); a = r['npz_artifact']
        assert r['complete'] and r['stage'] == 'crossfit' and r['fold'] == fold and r['epochs'] == 32 and r['seed'] == 81731 and r['parameters'] == 23299 and r['shared_weights']
        assert not r['source_pcm_opened'] and not r['recording2_opened'] and not r['recording3_opened']
        assert r['input']['report_sha256'] == MODULE._sha256(prepare) and r['input']['sha256'] == MODULE._sha256(source)
        assert r['provenance_before'] == r['provenance_after'] and r['provenance_before']['head'] == 'f21d3bf85501c0e77841de160dade6116835f6a7'
        assert r['runner_sha256_before'] == r['runner_sha256_after'] == MODULE._sha256(ROOT/'scripts/data/run_locata_crossfit.py')
        assert r['fusion_sha256_before'] == r['fusion_sha256_after'] == MODULE._sha256(ROOT/'scripts/data/analyze_locata_fusion.py')
        assert r['provenance_before']['pilot_sha256'] == MODULE._sha256(ROOT/'scripts/data/run_locata_activity_pilot.py')
        assert a['path'] == str(n) and a['sha256'] == MODULE._sha256(n) and a['size_bytes'] == n.stat().st_size
        with zipfile.ZipFile(n) as archive:
            members = archive.infolist(); assert len(members) == 14 and len({v.filename for v in members}) == 14 and sum(v.file_size for v in members) < 2*1024*1024
        with np.load(n,allow_pickle=False) as z:
            expected = {'mean','std','loss_trace','parameter_0','parameter_1','parameter_2','parameter_3','train_indices','held_indices','train_cuts','held_cuts','held_labels','held_posterior','held_predictions'}
            assert set(z.files) == expected
            held = np.arange(fold*64,(fold+1)*64); train = np.concatenate((np.arange(fold*64),np.arange((fold+1)*64,256)))
            np.testing.assert_array_equal(z['train_indices'],train); np.testing.assert_array_equal(z['held_indices'],held)
            assert r['train_indices'] == train.tolist() and r['held_indices'] == held.tolist() and r['train_cut_count'] == 192 and r['held_cut_count'] == 64
            np.testing.assert_array_equal(z['train_cuts'],cuts[train]); np.testing.assert_array_equal(z['held_cuts'],cuts[held]); np.testing.assert_array_equal(z['held_labels'],labels[held])
            assert r['train_cuts'] == cuts[train].tolist() and r['held_cuts'] == cuts[held].tolist()
            assert r['train_class_counts'] == np.bincount(labels[train],minlength=3).tolist() and all(r['train_class_counts'])
            assert r['held_class_counts'] == np.bincount(labels[held],minlength=3).tolist()
            trainx = features[train].reshape(-1,724).astype(np.float64)
            np.testing.assert_allclose(z['mean'],trainx.mean(axis=0),rtol=0,atol=1e-12)
            np.testing.assert_allclose(z['std'],np.maximum(trainx.std(axis=0),1e-6),rtol=0,atol=1e-12)
            loss=z['loss_trace']; assert loss.shape == (33,) and np.isfinite(loss).all() and loss[-1] < loss[0]
            assert loss[0] == r['loss_first'] and loss[-1] == r['loss_last'] and r['normalizer_fit'] == 'training complement only'
            for name,shape in [('parameter_0',(724,32)),('parameter_1',(32,)),('parameter_2',(32,3)),('parameter_3',(3,))]: assert z[name].shape == shape and np.isfinite(z[name]).all()
            x=(features[held].astype(np.float64)-z['mean'])/z['std']; logits=np.maximum(x@z['parameter_0']+z['parameter_1'],0)@z['parameter_2']+z['parameter_3']
            exp=np.exp(logits-logits.max(axis=-1,keepdims=True)); probs=(exp/exp.sum(axis=-1,keepdims=True)).astype(np.float32)
            assert z['held_posterior'].dtype == np.float32 and z['held_posterior'].shape == (64,15,3)
            np.testing.assert_array_equal(probs,z['held_posterior']); pred=probs.argmax(axis=-1); np.testing.assert_array_equal(pred,z['held_predictions'])
            conf,acc,f1,per=metric(np.repeat(labels[held],15),pred.reshape(-1)); m=r['held_metrics']
            assert m['confusion'] == conf.tolist(); np.testing.assert_allclose([m['accuracy'],m['macro_f1'],*m['per_class_f1']],[acc,f1,*per],atol=1e-14)
            assert np.all(coverage[held] == 0); coverage[held]+=1; oof[held]=probs
            print(f'fold{fold} held_accuracy={acc:.9f} held_macro_f1={f1:.9f} loss={loss[0]:.9f}->{loss[-1]:.9f}')
    assert np.all(coverage==1) and np.isfinite(oof).all()
    pooled=metric(np.repeat(labels,15),oof.argmax(axis=-1).reshape(-1)); all15=metric(labels,oof.mean(axis=1,dtype=np.float64).argmax(axis=-1))
    print(f'OOF pooled_accuracy={pooled[1]:.9f} pooled_macro_f1={pooled[2]:.9f} all15_accuracy={all15[1]:.9f} all15_macro_f1={all15[2]:.9f}')


def test_locata_learned_fusion_independent_replay(tmp_path) -> None:
    import itertools
    import numpy as np

    rows = [json.loads(line) for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row = next(r for r in rows if r['id'] == 'autorole-p1r-locata-learned-fusion-v1-20261021')
    index=tmp_path/'index.jsonl'; index.write_text(json.dumps(row)+'\n')
    assert validate_index(index,expect_rows=1,require_local=True)['verified_local_artifacts'] == 9
    for a in row['artifacts']:
        p=ROOT/a['path']; assert p.stat().st_size == a['size_bytes'] and MODULE._sha256(p) == a['sha256']
    assert len(row['artifacts']) == 9 and sum(a['size_bytes'] for a in row['artifacts']) == 1838334
    report=json.loads((ROOT/row['raw_result']).read_bytes()); assert report['complete'] and report['csv_rows'] == 11888 and report['exploratory_moment_information_flag'] is False
    assert report['provenance_before'] == report['provenance_after'] and not report['source_pcm_opened'] and not report['recording3_opened']
    meanpath=ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json'; mean=json.loads(meanpath.read_bytes())
    assert MODULE._sha256(meanpath) == report['fusion_report_sha256'] == '277a76b5fb177cd500a21893cd0cac06539f9a40ba48b7e438fac4bff58740a0'
    ppath=ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/posteriors_v1.npz'
    assert MODULE._sha256(ppath) == '8fcadd9dff897a649c34d457e20adea3e52a4fbfad6d59ef6c2ee3d2511597e8'
    saved=np.load(ppath,allow_pickle=False); labels=[saved['r1_labels'],saved['r2_labels']]; probs=[np.empty((256,15,3),np.float32),saved['mlp_posterior'][1]]
    covered=np.zeros(256,dtype=np.uint8)
    for fold,b in enumerate(report['fold_bindings']):
        assert MODULE._sha256(Path(b['report'])) == b['sha256'] and MODULE._sha256(Path(b['npz']['path'])) == b['npz']['sha256']
        with np.load(b['npz']['path'],allow_pickle=False) as z:
            held=z['held_indices']; np.testing.assert_array_equal(held,np.arange(64*fold,64*(fold+1)))
            assert not covered[held].any(); covered[held]+=1; probs[0][held]=z['held_posterior']; np.testing.assert_array_equal(z['held_labels'],labels[0][held])
    assert covered.tolist() == [1]*256
    def feats(p,head):
        v=p.astype(np.float64); m=v.mean(axis=1); k=np.full((len(v),1),np.log(v.shape[1])/np.log(15))
        return np.concatenate((m,v.max(axis=1),v.var(axis=1),k),axis=1) if head == 'moment_mlp' else np.concatenate((m,k),axis=1)
    def predict(p,head,params):
        if head=='mean': return p.mean(axis=1,dtype=np.float64).argmax(axis=1)
        x=(feats(p,head)-params['mean'])/params['std']; y=x@params['parameter_0']+params['parameter_1']
        if head!='linear': y=np.maximum(y,0)@params['parameter_2']+params['parameter_3']
        return y.argmax(axis=1)
    def score(y,p):
        c=np.bincount(y.astype(np.int64)*3+p.astype(np.int64),minlength=9).reshape(3,3); d=c.sum(0)+c.sum(1)
        f=np.divide(2*c.diagonal(),d,out=np.zeros(3),where=d!=0)
        return c,float(np.trace(c)/len(y)),float(f.mean()),f
    rng=np.random.default_rng(81732); subsets=np.full((256,4,15),-1,dtype=np.int8); choices=[]
    for cut in range(256):
        for j,k in enumerate((1,2,4,15)):
            nodes=np.sort(rng.choice(15,size=k,replace=False)); subsets[cut,j,:k]=nodes; choices.append((cut,nodes))
    heads={}
    for head, count, mac in [('linear',15,12),('mean_mlp',227,196),('moment_mlp',227,208)]:
        binding=report['head_bindings'][head]; assert MODULE._sha256(Path(binding['report']))==binding['sha256'] and MODULE._sha256(Path(binding['npz']['path']))==binding['npz']['sha256']
        r=json.loads(Path(binding['report']).read_bytes()); assert r['complete'] and r['epochs']==32 and r['seed']==81733 and r['subset_seed']==81732 and r['parameters']==count and r['classifier_macs']==mac and r['examples']==1024
        assert r['provenance_before']==r['provenance_after'] and r['fold_bindings']==report['fold_bindings'] and not r['recording2_opened']
        with np.load(binding['npz']['path'],allow_pickle=False) as z: heads[head]={name:z[name] for name in z.files}
        m=heads[head]; np.testing.assert_array_equal(m['sampled_subsets'],subsets)
        x=np.concatenate([feats(probs[0][cut:cut+1,nodes,:],head) for cut,nodes in choices]); y=np.repeat(labels[0],4)
        np.testing.assert_allclose(m['mean'],x.mean(axis=0),atol=1e-12,rtol=0); np.testing.assert_allclose(m['std'],np.maximum(x.std(axis=0),1e-6),atol=1e-12,rtol=0)
        z=(x-m['mean'])/m['std']; logits=z@m['parameter_0']+m['parameter_1']
        if head!='linear': logits=np.maximum(logits,0)@m['parameter_2']+m['parameter_3']
        pred=logits.argmax(axis=1); np.testing.assert_array_equal(pred,m['train_predictions']); c,acc,f1,per=score(y,pred)
        assert r['train_metrics']['confusion']==c.tolist(); np.testing.assert_allclose([r['train_metrics']['accuracy'],r['train_metrics']['macro_f1'],*r['train_metrics']['per_class_f1']],[acc,f1,*per],atol=1e-14)
        assert len(m['loss_trace'])==33 and np.isfinite(m['loss_trace']).all() and m['loss_trace'][-1]<m['loss_trace'][0] and r['loss_first']==m['loss_trace'][0] and r['loss_last']==m['loss_trace'][-1]
    with (ROOT/'outputs/p1r_spatial/locata_learned_fusion_v1/subsets.csv').open(newline='') as f: table=list(csv.DictReader(f))
    assert len(table)==11888
    prednpz=np.load(ROOT/'outputs/p1r_spatial/locata_learned_fusion_v1/predictions.npz',allow_pickle=False)
    for head in ('linear','mean_mlp','moment_mlp','mean'):
        for k in (1,2,4,15):
            groups=[]; subsets_list=list(itertools.combinations(range(15),k))
            for split in (1,2):
                candidates=[r for r in table if r['model']==head and int(r['recording'])==split and int(r['k'])==k]; assert len(candidates)==len(subsets_list)
                scores=[]
                for item,subset in zip(candidates,subsets_list):
                    assert tuple(map(int,item['subset'].split('|')))==subset
                    p=predict(probs[split-1][:,subset,:],head,heads.get(head)); conf,acc,f1,per=score(labels[split-1],p)
                    assert json.loads(item['confusion'])==conf.tolist(); np.testing.assert_allclose([float(item['accuracy']),float(item['macro_f1']),*[float(item[f'f1_class_{i}']) for i in range(3)]],[acc,f1,*per],atol=1e-14)
                    scores.append((subset,f1,acc,p,per))
                groups.append(scores)
            own=min(groups[0],key=lambda x:(-x[1],-x[2],x[0]))[0]; best=min(groups[1],key=lambda x:(-x[1],-x[2],x[0]))[0]
            group=report['summaries'][head][str(k)]; assert group['own_r1_subset']==list(own) and group['r2_in_sample_subset']==list(best)
            frozen=tuple(range(15)) if k==15 else tuple(mean['summaries']['mlp'][str(k)]['r1_selected_subset'])
            assert group['frozen_mean_r1_subset']==list(frozen) and group['receiver_classifier_macs']=={'linear':12,'mean_mlp':196,'moment_mlp':208,'mean':0}[head]
            cost=group['cost']; assert (cost['history_samples'],cost['classifier_calls'],cost['float32_posterior_payload_bytes'])==(9600*k,k,12*k)
            for split,values in enumerate(groups,1):
                for name,subset in [('own_r1',own),('r2_in_sample',best),('frozen_mean_r1',frozen)]:
                    v=next(x for x in values if x[0]==subset); control=group[f'r{split}'][name]
                    assert control['subset']==list(subset); np.testing.assert_allclose([control['accuracy'],control['macro_f1'],*control['per_class_f1']],[v[2],v[1],*v[4]],atol=1e-14)
                    np.testing.assert_array_equal(prednpz[f'{head}_r{split}_k{k}_{name}'],v[3])
                if head=='mean' and split==2 and k!=15:
                    np.testing.assert_allclose(group['r2']['frozen_mean_r1']['macro_f1'],mean['summaries']['mlp'][str(k)]['r2']['controls']['r1_selected']['macro_f1'],atol=1e-14)
    flag=False
    for k in ('2','4'):
        m=report['summaries']['moment_mlp'][k]['r2']['frozen_mean_r1']
        controls=[report['summaries'][name][k]['r2']['frozen_mean_r1'] for name in ('linear','mean_mlp','mean')]
        flag |= all(m['macro_f1']-c['macro_f1']>.01 and m['accuracy']>=c['accuracy'] and m['per_class_f1'][1]>=c['per_class_f1'][1] for c in controls)
    assert flag is False and flag == report['exploratory_moment_information_flag']
    for head in ('linear','mean_mlp','moment_mlp','mean'):
        g=report['summaries'][head]['4']; print(head,'ownK4',g['own_r1_subset'],'R2F1',g['r2']['own_r1']['macro_f1'],'frozenF1',g['r2']['frozen_mean_r1']['macro_f1'],'all15F1',report['summaries'][head]['15']['r2']['own_r1']['macro_f1'])


def test_locata_linear_convergence_independent_replay(tmp_path) -> None:
    import itertools
    import subprocess
    import numpy as np

    rows=[json.loads(line) for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    row=next(r for r in rows if r['id']=='autorole-p1r-locata-linear-convergence-v1-20261021')
    index=tmp_path/'index.jsonl'; index.write_text(json.dumps(row)+'\n')
    assert validate_index(index,expect_rows=1,require_local=True)['verified_local_artifacts']==5
    assert len(row['artifacts'])==5 and sum(a['size_bytes'] for a in row['artifacts'])==566056
    for a in row['artifacts']:
        p=ROOT/a['path']; assert p.stat().st_size==a['size_bytes'] and MODULE._sha256(p)==a['sha256']
    directory=ROOT/'outputs/p1r_spatial/locata_linear_convergence_v1'
    fit=json.loads((directory/'fit.json').read_bytes()); report=json.loads((directory/'evaluation.json').read_bytes())
    assert fit['complete'] and report['complete'] and fit['model_training'] and not fit['recording2_opened'] and not fit['recording3_opened']
    assert not report['model_training'] and report['recording2_opened'] and not report['recording3_opened'] and not report['source_pcm_opened']
    assert fit['provenance_before']==fit['provenance_after']==report['provenance_before']==report['provenance_after']
    head = fit['provenance_before']['head']; assert head == '812ce385826eab623016e1c325ccce5a6beaef93'
    historical = subprocess.check_output(['git', 'show', f'{head}:scripts/data/run_locata_linear_convergence.py'], cwd=ROOT)
    assert fit['runner_sha256_before'] == fit['runner_sha256_after'] == report['runner_sha256_before'] == report['runner_sha256_after'] == hashlib.sha256(historical).hexdigest()
    opt=fit['optimizer']; assert (opt['method'],opt['scipy_version'],opt['success'],opt['status'],opt['iterations'],opt['evaluations'])==('L-BFGS-B','1.16.2',True,0,40,44)
    assert opt['options']=={'maxiter':256,'maxfun':512,'maxls':20,'ftol':1e-12,'gtol':1e-7}
    oldpath=ROOT/'outputs/p1r_spatial/locata_learned_fusion_v1/evaluation.json'; old=json.loads(oldpath.read_bytes()); assert MODULE._sha256(oldpath)==report['old_evaluation_sha256']
    meanpath=ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json'; mean=json.loads(meanpath.read_bytes()); assert MODULE._sha256(meanpath)==report['fusion_report_sha256']
    ppath=ROOT/'outputs/p1r_spatial/locata_fusion_opportunity_v1/posteriors_v1.npz'; assert MODULE._sha256(ppath)=='8fcadd9dff897a649c34d457e20adea3e52a4fbfad6d59ef6c2ee3d2511597e8'
    base=np.load(ppath,allow_pickle=False); labels=[base['r1_labels'],base['r2_labels']]; probs=[np.empty((256,15,3),np.float32),base['mlp_posterior'][1]]; coverage=np.zeros(256,np.uint8)
    for fold,b in enumerate(fit['fold_bindings']):
        assert MODULE._sha256(Path(b['report']))==b['sha256'] and MODULE._sha256(Path(b['npz']['path']))==b['npz']['sha256']
        with np.load(b['npz']['path'],allow_pickle=False) as z:
            held=z['held_indices']; np.testing.assert_array_equal(held,np.arange(fold*64,(fold+1)*64)); assert not coverage[held].any(); coverage[held]+=1; probs[0][held]=z['held_posterior']
    assert (coverage==1).all()
    binding=fit['parent_binding']; assert MODULE._sha256(Path(binding['report']))==binding['sha256'] and MODULE._sha256(Path(binding['npz']['path']))==binding['npz']['sha256']
    with np.load(binding['npz']['path'],allow_pickle=False) as z: parent={name:z[name] for name in z.files}
    with np.load(directory/'model.npz',allow_pickle=False) as z: model={name:z[name] for name in z.files}
    np.testing.assert_array_equal(parent['mean'],model['mean']); np.testing.assert_array_equal(parent['std'],model['std'])
    rng=np.random.default_rng(81732); subset=np.full((256,4,15),-1,np.int8); x=[]
    for cut in range(256):
        for j,k in enumerate((1,2,4,15)):
            nodes=np.sort(rng.choice(15,size=k,replace=False)); subset[cut,j,:k]=nodes
            x.append(np.r_[probs[0][cut,nodes,:].astype(np.float64).mean(axis=0),np.log(k)/np.log(15)])
    np.testing.assert_array_equal(subset,parent['sampled_subsets']); x=np.asarray(x); y=np.repeat(labels[0],4)
    np.testing.assert_allclose(parent['mean'],x.mean(axis=0),atol=1e-12,rtol=0); np.testing.assert_allclose(parent['std'],np.maximum(x.std(axis=0),1e-6),atol=1e-12,rtol=0)
    x=(x-model['mean'])/model['std']; weights=len(y)/(3*np.bincount(y,minlength=3))
    def objective(w,b):
        logits=x@w+b; shifted=logits-logits.max(axis=1,keepdims=True); logp=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
        loss=-np.mean(weights[y]*logp[np.arange(len(y)),y])+.5e-4*np.sum(w*w)
        d=np.exp(logp); d[np.arange(len(y)),y]-=1; d*=weights[y,None]/len(y)
        return loss,np.r_[(x.T@d+1e-4*w).ravel(),d.sum(axis=0)]
    first,_=objective(parent['parameter_0'],parent['parameter_1']); final,gradient=objective(model['parameter_0'],model['parameter_1'])
    assert abs(first-opt['loss_first'])<1e-12 and abs(final-opt['loss_last'])<1e-12
    np.testing.assert_allclose(gradient,model['gradient'],atol=1e-14,rtol=0); assert abs(np.max(np.abs(gradient))-opt['gradient_infinity'])<1e-14
    assert len(model['loss_trace'])==44 and np.isfinite(model['loss_trace']).all() and final<first
    def probability(active,m):
        v=active.astype(np.float64); x=np.concatenate((v.mean(axis=1),np.full((len(v),1),np.log(v.shape[1])/np.log(15))),axis=1)
        logits=((x-m['mean'])/m['std'])@m['parameter_0']+m['parameter_1']; exp=np.exp(logits-logits.max(axis=1,keepdims=True)); return exp/exp.sum(axis=1,keepdims=True)
    def score(y,p):
        pred=p.argmax(axis=1); c=np.bincount(y.astype(np.int64)*3+pred,minlength=9).reshape(3,3); den=c.sum(0)+c.sum(1)
        f=np.divide(2*c.diagonal(),den,out=np.zeros(3),where=den!=0)
        return c,float(np.trace(c)/len(y)),float(f.mean()),f,float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1)))
    with (directory/'subsets.csv').open(newline='') as f: table=list(csv.DictReader(f))
    assert len(table)==report['csv_rows']==2972
    saved=np.load(directory/'predictions.npz',allow_pickle=False); reconstructed={}
    for k in (1,2,4,15):
        subsets=list(itertools.combinations(range(15),k)); groups=[]
        for split in (1,2):
            candidates=[r for r in table if int(r['recording'])==split and int(r['k'])==k]; assert len(candidates)==len(subsets); scored=[]
            for item,nodes in zip(candidates,subsets):
                assert tuple(map(int,item['subset'].split('|')))==nodes
                p=probability(probs[split-1][:,nodes,:],model); c,acc,f1,per,nll,brier=score(labels[split-1],p)
                assert json.loads(item['confusion'])==c.tolist(); np.testing.assert_allclose([float(item['accuracy']),float(item['macro_f1']),*[float(item[f'f1_{i}']) for i in range(3)],float(item['nll']),float(item['brier'])],[acc,f1,*per,nll,brier],atol=1e-14)
                scored.append((nodes,f1,acc,p,per,nll,brier))
            groups.append(scored)
        own=min(groups[0],key=lambda q:(-q[1],-q[2],q[0]))[0]; best=min(groups[1],key=lambda q:(-q[1],-q[2],q[0]))[0]
        oldnodes=tuple(old['summaries']['linear'][str(k)]['own_r1_subset']); frozen=tuple(range(15)) if k==15 else tuple(mean['summaries']['mlp'][str(k)]['r1_selected_subset'])
        group=report['summaries'][str(k)]; assert (group['own_r1_subset'],group['r2_in_sample_subset'],group['old_linear_r1_subset'],group['frozen_mean_r1_subset'])==tuple(map(list,(own,best,oldnodes,frozen)))
        assert group['receiver_classifier_macs']==12 and group['cost']['history_samples']==9600*k and group['cost']['float32_posterior_payload_bytes']==12*k
        for split,values in enumerate(groups,1):
            for name,nodes in [('own_r1',own),('r2_in_sample',best),('old_linear_r1',oldnodes),('frozen_mean_r1',frozen)]:
                v=next(a for a in values if a[0]==nodes); result=group[f'r{split}'][name]
                np.testing.assert_allclose([result['accuracy'],result['macro_f1'],*result['per_class_f1'],result['nll'],result['brier']],[v[2],v[1],*v[4],v[5],v[6]],atol=1e-14)
                np.testing.assert_array_equal(saved[f'r{split}_k{k}_{name}'],v[3].argmax(axis=1))
            for name,p in [('old_linear_on_old_r1',probability(probs[split-1][:,oldnodes,:],parent)),('mean_on_old_r1',probs[split-1][:,oldnodes,:].mean(axis=1,dtype=np.float64))]:
                c,acc,f1,per,nll,brier=score(labels[split-1],p); result=group[f'r{split}'][name]
                assert result['confusion']==c.tolist(); np.testing.assert_allclose([result['accuracy'],result['macro_f1'],*result['per_class_f1'],result['nll'],result['brier']],[acc,f1,*per,nll,brier],atol=1e-14)
        reconstructed[k]=group['r2']
    flag=any(all(reconstructed[k]['old_linear_r1']['macro_f1']-reconstructed[k][n]['macro_f1']>.01 and reconstructed[k]['old_linear_r1']['accuracy']>=reconstructed[k][n]['accuracy'] and reconstructed[k]['old_linear_r1']['per_class_f1'][1]>=reconstructed[k][n]['per_class_f1'][1] for n in ('old_linear_on_old_r1','mean_on_old_r1')) for k in (2,4))
    assert flag is True and flag==report['exploratory_transfer_flag']
    for k in (1,2,4): print('K',k,*(f'{n}={reconstructed[k][n]["macro_f1"]:.9f}' for n in ('old_linear_r1','own_r1','frozen_mean_r1','old_linear_on_old_r1','mean_on_old_r1')))
    assert reconstructed[1]['old_linear_r1']['macro_f1']>reconstructed[2]['old_linear_r1']['macro_f1']>reconstructed[4]['old_linear_r1']['macro_f1']


def test_locata_nonlinear_convergence_independent_replay() -> None:
    """Replay both capped nonlinear successors without importing their runner."""
    import itertools
    import subprocess
    import numpy as np
    import pytest

    cases = {
        'mean_mlp': ('locata_mean_mlp_convergence_v1', 'evaluation_recovery_v1.json', (4, 28), 196,
                     '190119dd490e3fa83bd3d12a8f51cdb3d9e880a17d9643cb3b5f8cad6b4705b4',
                     'autorole-p1r-locata-mean-mlp-convergence-v1-20261025'),
        'moment_mlp': ('locata_moment_mlp_convergence_v1', 'evaluation.json', (10, 16), 208,
                       '5ace76e2988874f99183d34db8bc6206ef8614d7b1f6ec36d16c8baecd9db934',
                       'autorole-p1r-locata-moment-mlp-convergence-v1-20261025'),
    }
    directories = {head: ROOT / 'outputs/p1r_spatial' / item[0] for head, item in cases.items()}
    reports = {head: directory / cases[head][1] for head, directory in directories.items()}
    missing = [str(path) for head, directory in directories.items()
               for path in (reports[head], directory / 'predictions.npz', directory / 'subsets.csv') if not path.is_file()]
    if missing:
        pytest.skip('nonlinear convergence evaluation artifacts not retained yet: ' + ', '.join(missing))

    ledger = [json.loads(line) for line in (ROOT / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()]
    ledger_rows = {item[-1]: next(row for row in ledger if row['id'] == item[-1]) for item in cases.values()}
    for row in ledger_rows.values():
        raw = (ROOT / row['raw_result']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['raw_result_sha256']
        for artifact in row['artifacts']:
            raw = (ROOT / artifact['path']).read_bytes()
            assert len(raw) == artifact['size_bytes'] and hashlib.sha256(raw).hexdigest() == artifact['sha256']

    prepare = ROOT / 'outputs/p1r_spatial/locata_train_signal_v1/prepare_v1.json'
    fusion_report = ROOT / 'outputs/p1r_spatial/locata_fusion_opportunity_v1/analysis_v1.json'
    learned_report = ROOT / 'outputs/p1r_spatial/locata_learned_fusion_v1/evaluation.json'
    folds = []
    for fold in range(4):
        report_path = ROOT / f'outputs/p1r_spatial/locata_crossfit_v1/fold{fold}.json'
        report = json.loads(report_path.read_bytes())
        assert report['complete'] and report['fold'] == fold
        folds.append((report_path, report))
    with np.load(ROOT / 'outputs/p1r_spatial/locata_fusion_opportunity_v1/posteriors_v1.npz', allow_pickle=False) as z:
        frozen = {key: z[key] for key in z.files}
    labels = [None, frozen['r2_labels']]
    oof = np.empty((256, 15, 3), dtype=np.float32)
    coverage = np.zeros(256, dtype=bool)
    for fold, (_report_path, report) in enumerate(folds):
        artifact = report['npz_artifact']
        raw = Path(artifact['path']).read_bytes()
        assert len(raw) == artifact['size_bytes'] and hashlib.sha256(raw).hexdigest() == artifact['sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            held = z['held_indices']; assert np.array_equal(held, np.arange(fold * 64, (fold + 1) * 64))
            assert not coverage[held].any(); coverage[held] = True; oof[held] = z['held_posterior']
    assert coverage.all()
    prepared_report = json.loads(prepare.read_bytes())
    assert hashlib.sha256(prepare.read_bytes()).hexdigest() == 'ac14eca33ead8bda517c4af4da1ca9877f6430b7519ae6ee028cbcf5fd91a58f'
    with np.load(prepared_report['npz_artifact']['path'], allow_pickle=False) as z:
        labels[0], r1_cuts = z['labels'], z['cuts']
    learned = json.loads(learned_report.read_bytes())
    mean = json.loads(fusion_report.read_bytes())

    def features(active, head):
        value = active.astype(np.float64); average = value.mean(axis=1)
        k = np.full((len(value), 1), np.log(value.shape[1]) / np.log(15))
        return np.concatenate((average, value.max(axis=1), value.var(axis=1), k), axis=1) if head == 'moment_mlp' else np.concatenate((average, k), axis=1)

    def probability(active, model, head):
        x = (features(active, head) - model['mean']) / model['std']
        logits = np.maximum(x @ model['parameter_0'] + model['parameter_1'], 0) @ model['parameter_2'] + model['parameter_3']
        value = np.exp(logits - logits.max(axis=1, keepdims=True)); return value / value.sum(axis=1, keepdims=True)

    def score(y, p):
        prediction = p.argmax(axis=1); confusion = np.bincount(y.astype(np.int64) * 3 + prediction, minlength=9).reshape(3, 3)
        denom = confusion.sum(axis=0) + confusion.sum(axis=1)
        per = np.divide(2 * confusion.diagonal(), denom, out=np.zeros(3), where=denom != 0)
        return {'accuracy': float(np.trace(confusion) / len(y)), 'macro_f1': float(per.mean()),
                'per_class_f1': per, 'nll': float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
                'brier': float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1))), 'confusion': confusion.tolist()}

    def assert_artifact(binding):
        raw = Path(binding['path']).read_bytes()
        assert len(raw) == binding['size_bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256']

    for head, (dirname, evaluation_name, shape, macs, parent_sha, ledger_id) in cases.items():
        directory = directories[head]; fit_path = directory / 'fit.json'; evaluation_path = reports[head]
        fit, evaluation = json.loads(fit_path.read_bytes()), json.loads(evaluation_path.read_bytes())
        assert Path(ledger_rows[ledger_id]['raw_result']) == evaluation_path.relative_to(ROOT)
        if head == 'mean_mlp':
            failed = json.loads((directory / 'evaluation.json').read_bytes())
            assert not failed['complete'] and failed['stage'] == 'evaluate' and failed['terminal_error'].startswith('ValueError: memory resource gate failed')
            assert 'input' not in failed and 'provenance_before' not in failed and not failed['source_pcm_opened'] and not failed['recording3_opened']
        assert fit['complete'] and evaluation['complete'] and fit['stage'] == 'fit' and evaluation['stage'] == 'evaluate'
        assert fit['schema'] == evaluation['schema'] == 'autorole.locata_head_convergence.v2' and fit['head'] == evaluation['head'] == head
        assert fit['parent_sha256'] == evaluation['parent_sha256'] == parent_sha
        assert fit['recording2_opened'] is False and evaluation['recording2_opened'] is True
        assert not any(fit[key] for key in ('source_pcm_opened', 'recording3_opened'))
        assert not any(evaluation[key] for key in ('source_pcm_opened', 'recording3_opened'))
        assert fit['provenance_before'] == fit['provenance_after'] and evaluation['provenance_before'] == evaluation['provenance_after']
        for key in ('head', 'task_config_sha256', 'frontend_sha256', 'pilot_sha256', 'qualifier_sha256', 'instrument_sha256'):
            assert fit['provenance_before'][key] == evaluation['provenance_before'][key]
        assert fit['runner_sha256_before'] == fit['runner_sha256_after'] == evaluation['runner_sha256_before'] == evaluation['runner_sha256_after']
        historical = subprocess.check_output(['git', 'show', f"{fit['provenance_before']['head']}:scripts/data/run_locata_linear_convergence.py"], cwd=ROOT)
        assert hashlib.sha256(historical).hexdigest() == fit['runner_sha256_before']
        assert evaluation['fit_report_sha256'] == hashlib.sha256(fit_path.read_bytes()).hexdigest()
        assert evaluation['fusion_report_sha256'] == hashlib.sha256(fusion_report.read_bytes()).hexdigest()
        assert evaluation['old_evaluation_sha256'] == hashlib.sha256(learned_report.read_bytes()).hexdigest()
        assert fit['parameters'] == 227 and fit['classifier_macs'] == macs
        opt = fit['optimizer']; assert opt['method'] == 'L-BFGS-B' and opt['scipy_version'] == '1.16.2'
        assert opt['options'] == {'maxiter': 256, 'maxfun': 512, 'maxls': 20, 'ftol': 1e-12, 'gtol': 1e-7}
        assert not opt['success'] and opt['status'] == 1 and opt['iterations'] == 256 and opt['capped_candidate']
        assert not opt['optimization_stationary'] and np.isfinite(opt['gradient_infinity']) and opt['loss_last'] < opt['loss_first']
        parent_path = ROOT / f'outputs/p1r_spatial/locata_learned_fusion_v1/{head}.json'
        parent = json.loads(parent_path.read_bytes()); assert hashlib.sha256(parent_path.read_bytes()).hexdigest() == parent_sha
        assert_artifact(evaluation['input']); assert hashlib.sha256(Path(evaluation['input']['report']).read_bytes()).hexdigest() == evaluation['input']['report_sha256']; assert_artifact(evaluation['parent_binding']['npz'])
        assert hashlib.sha256(Path(evaluation['parent_binding']['report']).read_bytes()).hexdigest() == evaluation['parent_binding']['sha256']
        assert evaluation['parent_binding']['sha256'] == parent_sha
        for binding in evaluation['fold_bindings']:
            assert hashlib.sha256(Path(binding['report']).read_bytes()).hexdigest() == binding['sha256']; assert_artifact(binding['npz'])
        assert_artifact(fit['npz_artifact']); assert_artifact(evaluation['npz_artifact']); assert_artifact(evaluation['csv_artifact'])
        assert hashlib.sha256(fusion_report.read_bytes()).hexdigest() == evaluation['fusion_report_sha256']
        frozen_artifact = next(item for item in mean['artifacts'] if item['path'].endswith('.npz')); assert_artifact(frozen_artifact)
        with np.load(parent['npz_artifact']['path'], allow_pickle=False) as z: old_model = {key: z[key] for key in z.files}
        with np.load(fit['npz_artifact']['path'], allow_pickle=False) as z: model = {key: z[key] for key in z.files}
        assert model['parameter_0'].shape == shape and model['parameter_2'].shape == (shape[1], 3)
        assert model['gradient'].shape == (227,) and np.array_equal(model['mean'], old_model['mean']) and np.array_equal(model['std'], old_model['std'])
        rng = np.random.default_rng(81732); sampled = np.full((256, 4, 15), -1, np.int8); rows = []
        for cut in range(256):
            for j, k in enumerate((1, 2, 4, 15)):
                nodes = np.sort(rng.choice(15, size=k, replace=False)); sampled[cut, j, :k] = nodes
                rows.append(features(oof[cut:cut+1, nodes, :], head)[0])
        assert np.array_equal(sampled, old_model['sampled_subsets'])
        x = np.asarray(rows); y = np.repeat(labels[0], 4); assert np.array_equal(model['mean'], x.mean(axis=0))
        assert np.array_equal(model['std'], np.maximum(x.std(axis=0), 1e-6)); x = (x-model['mean']) / model['std']; weights = len(y)/(3*np.bincount(y, minlength=3))
        def objective(params):
            hidden_pre = x @ params['parameter_0'] + params['parameter_1']; hidden = np.maximum(hidden_pre, 0)
            logits = hidden @ params['parameter_2'] + params['parameter_3']; shifted = logits-logits.max(axis=1, keepdims=True)
            logp = shifted-np.log(np.exp(shifted).sum(axis=1, keepdims=True)); loss = -np.mean(weights[y]*logp[np.arange(len(y)), y])
            loss += .5e-4*(np.sum(params['parameter_0']**2)+np.sum(params['parameter_2']**2)); d = np.exp(logp); d[np.arange(len(y)),y] -= 1; d *= weights[y,None]/len(y)
            dh = (d @ params['parameter_2'].T)*(hidden_pre > 0)
            return loss, np.concatenate(((x.T@dh+1e-4*params['parameter_0']).ravel(), dh.sum(0), (hidden.T@d+1e-4*params['parameter_2']).ravel(), d.sum(0)))
        first, _ = objective(old_model); final, gradient = objective(model)
        assert abs(first-opt['loss_first']) < 1e-12 and abs(final-opt['loss_last']) < 1e-12
        np.testing.assert_allclose(gradient, model['gradient'], atol=1e-14, rtol=0); assert abs(np.max(np.abs(gradient))-opt['gradient_infinity']) < 1e-14
        with (directory / 'subsets.csv').open(newline='') as stream: table = list(csv.DictReader(stream))
        assert len(table) == evaluation['csv_rows'] == 2972 and evaluation['exploratory_transfer_flag'] is None
        with np.load(directory / 'predictions.npz', allow_pickle=False) as z: saved = {key: z[key] for key in z.files}
        assert np.array_equal(saved['r1_labels'], labels[0]) and np.array_equal(saved['r2_labels'], labels[1]) and np.array_equal(saved['r1_cuts'], r1_cuts) and np.array_equal(saved['r2_cuts'], frozen['r2_cuts'])
        for k in (1, 2, 4, 15):
            subsets = list(itertools.combinations(range(15), k)); groups = []
            for split, probabilities in enumerate((oof, frozen['mlp_posterior'][1]), 1):
                candidates = [row for row in table if int(row['recording']) == split and int(row['k']) == k]
                assert len(candidates) == len(subsets); values = []
                for row, nodes in zip(candidates, subsets):
                    assert tuple(map(int, row['subset'].split('|'))) == nodes
                    p = probability(probabilities[:, nodes, :], model, head); metric = score(labels[split-1], p)
                    assert json.loads(row['confusion']) == metric['confusion']
                    np.testing.assert_allclose([float(row[name]) for name in ('accuracy','macro_f1','f1_0','f1_1','f1_2','nll','brier')], [metric['accuracy'],metric['macro_f1'],*metric['per_class_f1'],metric['nll'],metric['brier']], atol=1e-14, rtol=0)
                    values.append((nodes, metric, p))
                groups.append(values)
            own = min(groups[0], key=lambda item: (-item[1]['macro_f1'], -item[1]['accuracy'], item[0]))[0]
            best = min(groups[1], key=lambda item: (-item[1]['macro_f1'], -item[1]['accuracy'], item[0]))[0]
            old = tuple(learned['summaries'][head][str(k)]['own_r1_subset']); frozen_subset = tuple(range(15)) if k == 15 else tuple(mean['summaries']['mlp'][str(k)]['r1_selected_subset'])
            summary = evaluation['summaries'][str(k)]; assert summary['own_r1_subset'] == list(own) and summary['r2_in_sample_subset'] == list(best)
            assert summary['old_parent_r1_subset'] == list(old) and summary['frozen_mean_r1_subset'] == list(frozen_subset)
            assert summary['receiver_classifier_macs'] == macs and summary['cost'] == {'history_samples': 9600*k, 'frontend_calls': k, 'classifier_calls': k, 'classifier_macs': 23264*k, 'float32_posterior_payload_bytes': 12*k}
            for split, values in enumerate(groups, 1):
                by_subset = {nodes: (metric, p) for nodes, metric, p in values}
                for name, nodes in (('own_r1', own), ('old_parent_r1', old), ('frozen_mean_r1', frozen_subset), ('r2_in_sample', best)):
                    metric, p = by_subset[nodes]; observed = summary[f'r{split}'][name]
                    np.testing.assert_allclose([observed['accuracy'], observed['macro_f1'], *observed['per_class_f1'], observed['nll'], observed['brier']], [metric['accuracy'],metric['macro_f1'],*metric['per_class_f1'],metric['nll'],metric['brier']], atol=1e-14, rtol=0)
                    np.testing.assert_array_equal(saved[f'r{split}_k{k}_{"old_linear_r1" if name == "old_parent_r1" else name}'], p.argmax(axis=1))
                for name, p in (('old_parent_on_old_r1', probability((oof, frozen['mlp_posterior'][1])[split-1][:, old, :], old_model, head)), ('mean_on_old_r1', (oof, frozen['mlp_posterior'][1])[split-1][:, old, :].mean(axis=1, dtype=np.float64))):
                    metric = score(labels[split-1], p); observed = summary[f'r{split}'][name]
                    np.testing.assert_allclose([observed['accuracy'], observed['macro_f1'], *observed['per_class_f1'], observed['nll'], observed['brier']], [metric['accuracy'],metric['macro_f1'],*metric['per_class_f1'],metric['nll'],metric['brier']], atol=1e-14, rtol=0)


def test_experiment_index_is_the_single_compact_hash_bound_ledger() -> None:
    index = ROOT / "EXPERIMENT_INDEX.jsonl"
    # Freeze the established prefix while validating every appended artifact.
    # A growing evidence index must not require discarding newer experiments.
    prefix = b"".join(index.read_bytes().splitlines(keepends=True)[:576])
    assert hashlib.sha256(prefix).hexdigest() == "efb810e34e615365d3eb8b2770e94fe19a9214c9f214f611a35685513a9c1ee9"
    summary = validate_index(index, require_local=True)
    assert summary["unique_ids"] >= 576
    assert summary["unique_contract_ids"] >= 442
    assert summary["unique_artifacts"] >= 2636
    assert summary["verified_local_artifacts"] == summary["unique_artifacts"]
    assert summary["missing_local_artifacts"] == 0


def test_sensor_affine_host_boundary_is_not_physical_role_or_export_evidence() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-sensor-affine-q7-host-boundary-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.sensor_affine_q7_host_boundary.v1"
    assert result["validation"]["returncode"] == 0
    assert result["numeric_goldens"]["total_compared_int8_values"] == 15516
    assert result["numeric_goldens"]["mismatch_count"] == 0
    assert result["numeric_goldens"]["discovered_pre_fix_failure"]["mismatches"] == 4
    assert result["driver_cases"]["affine_temp_without_channel_unit_mapping"] == "compile_rejected"
    boundary = result["measurement_boundary"]
    assert boundary["host_cpp_and_numpy_only"]
    assert not any(value for key, value in boundary.items() if key != "host_cpp_and_numpy_only")


def test_spatial_metadata_audit_does_not_certify_native_clock_or_invalidate_paper() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-spatial-audio-reference-metadata-audit-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.spatial_audio_reference_metadata_audit.v1"
    assert not any(result["measurement_boundary"].values())
    assert not result["observations"]["native_three_integer_csv_mapping_verified"]
    assert len(result["retained_author_material"]) == 2
    for source in result["retained_author_material"]:
        raw = source["original_utf8_body"].encode()
        assert source["returncode"] == 0 and source["http_status"] == "200"
        assert len(raw) == source["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == source["expected_git_blob"]


def test_spatial_audio_readiness_is_not_native_performance_or_license_acceptance() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-spatial-audio-source-readiness-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.spatial_audio_source_readiness.v1"
    boundary = result["measurement_boundary"]
    assert boundary["audio_body_bytes_downloaded"] == 0
    assert not any(boundary[key] for key in (
        "annotations_downloaded", "training_or_evaluation_run", "license_accepted",
        "new_role_performance_claim", "whole_goal_blocked", "reported_paper_results_are_our_reproduction",
    ))
    sins = result["source_decisions"]["original_SINS"]["rights_conflict"]
    assert sins["metadata_license"] == "cc-by-4.0"
    assert sins["decision"] == "DEFER_DATA_USE_FOR_OWNER_TERMS_DECISION_NOT_AUTOMATIC_ACCEPTANCE"
    probe = next(p for p in result["observed_access_probes"] if "requested_range" in p)
    assert probe["body_bytes_read"] == 0
    assert probe["decision"] == "ACCESS_UNRESOLVED_NOT_DATA_OR_SCIENTIFIC_FAILURE"
    table = result["published_libriwasn_table2_not_our_results"]
    assert table["columns"] == ["0L", "0S", "OV10", "OV20", "OV30", "OV40", "Avg"]
    for room in ("T60_200ms", "T60_800ms"):
        assert len(table[room]) == 3
        assert all(len(values) == 7 for values in table[room].values())
    assert table["T60_800ms"]["Sys3_one_array_masks_all_devices_beamforming"][-1] == 4.47
    assert not row["boundaries"]["native_experiment"]
    assert not row["boundaries"]["all_critical_paths_hard_blocked"]


def test_libriwasn_bounded_access_retains_annotation_not_role_or_clock_proof() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-v2-bounded-access-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.libriwasn_v2_bounded_access.v1"
    boundary = result["measurement_boundary"]
    assert boundary["audio_body_bytes_downloaded"] == 0
    assert boundary["annotations_downloaded"]
    assert not any(boundary[key] for key in (
        "whole_archive_downloaded", "training_or_evaluation_run",
        "cross_device_clock_alignment_verified", "new_role_performance_claim",
    ))
    archive = result["archive"]
    assert (archive["archive_total_bytes"], archive["members"], archive["wav_files"]) == (4375877496, 131, 90)
    annotation = result["annotation"]
    original = base64.b64decode(annotation["original_body_base64"], validate=True)
    assert len(original) == annotation["size_bytes"] == 976
    assert hashlib.sha256(original).hexdigest() == annotation["sha256"]
    assert f"{binascii.crc32(original):08x}" == annotation["crc32"] == "fa3f23f4"
    assert "_session0_" in annotation["path"]
    assert result["task_review"]["binary_vad_is_control"]
    assert not result["task_review"]["zero_overlap_proves_overlap_headroom"]


def test_libriwasn_short_prefix_is_retained_but_not_scored_as_clock_evidence() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-dev-reference-clock-probe-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    prefix_path = ROOT / result["prefix_artifact"]["path"]
    assert MODULE._sha256(prefix_path) == result["prefix_artifact"]["sha256"]
    prefix = json.loads(prefix_path.read_bytes())
    assert len(base64.b64decode(prefix["body_base64"], validate=True)) == 133040
    assert prefix["curl_returncode"] == 28
    assert result["fixed_protocol"]["seconds"] == 10
    assert result["observed_WAV_header"]["available_seconds"] == 1.0223125
    assert not result["hypothesis_assessed"] and not result["clock_or_quality_verified"]
    assert result["overall_decision"] == "NOT_ASSESSED_INCOMPLETE_TRANSFER_NOT_A_SCIENTIFIC_NEGATIVE"
    assert result["analysis"]["decision"] == "INCONCLUSIVE_INSUFFICIENT_COMPLETE_AUDIO"
    assert "controls" not in result["analysis"] and "log_rms" not in result["analysis"]


def test_libriwasn_resume_preserves_contiguous_bytes_and_frozen_clock_boundary() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-dev-reference-clock-resume-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    parent = json.loads((ROOT / "outputs/p1r_spatial/libriwasn_dev_reference_clock_probe_v1.json").read_bytes())
    assert result["frozen_protocol"] == parent["fixed_protocol"]
    assert result["instrument_source"] == parent["instrument_source"]
    assert not result["clock_verified"] and not result["role_gain"]
    assert 1 <= result["attempt_count"] <= 30
    assert result["combined_compressed_bytes"] <= 2 * 1024 * 1024
    next_start, body_bytes = 1779769702, 0
    for binding in result["chunks"]:
        chunk_path = ROOT / binding["path"]
        assert MODULE._sha256(chunk_path) == binding["sha256"]
        chunk = json.loads(chunk_path.read_bytes())
        body = base64.b64decode(chunk["body_base64"], validate=True)
        assert hashlib.sha256(body).hexdigest() == chunk["body_sha256"]
        assert len(body) == chunk["body_bytes"] == binding["body_bytes"]
        assert chunk["start"] == next_start
        assert chunk["end"] == min(next_start + 65535, 1781733937)
        if chunk["decision"] == "COMPLETE_ADVANCE_CONTIGUOUS_ONLY":
            assert chunk["headers_verified_before_read"] and chunk["curl_returncode"] == 0
            assert len(body) == chunk["end"] - chunk["start"] + 1
            final = chunk["response_history"][-1]
            assert final["status"] == 206
            assert final["headers"]["content-range"] == f"bytes {next_start}-{chunk['end']}/4375877496"
            next_start = chunk["end"] + 1
            body_bytes += len(body)
        else:
            assert binding is result["chunks"][-1]
    assert result["combined_compressed_bytes"] == 132916 + body_bytes
    analysis = result["analysis"]
    assert result["hypothesis_assessed"] == (analysis["decision"] in {"ZERO_OFFSET_SUPPORT", "ZERO_OFFSET_NOT_SUPPORTED"})
    if analysis["decision"] != "INCONCLUSIVE_INSUFFICIENT_COMPLETE_AUDIO":
        assert analysis["decision"] in {"ZERO_OFFSET_SUPPORT", "ZERO_OFFSET_NOT_SUPPORTED", "INCONCLUSIVE_MISSING_LABEL_CLASS"}
        assert len(analysis["log_rms"]) == 250 and all(len(frame) == 8 for frame in analysis["log_rms"])
        assert [c["offset_seconds"] for c in analysis["controls"]] == [-2, 0, 2]
        for control in analysis["controls"]:
            assert control["positive_frames"] + control["negative_frames"] == 250
            assert len(control["labels"]) == 250 and len(control["channels"]) == 8
            for channel in control["channels"]:
                values = [frame[channel["channel"]] for frame in analysis["log_rms"]]
                on = [v for v, active in zip(values, control["labels"]) if active]
                off = [v for v, active in zip(values, control["labels"]) if not active]
                if on and off:
                    expected = sum(on) / len(on) - sum(off) / len(off)
                    assert abs(channel["log_rms_contrast"] - expected) < 1e-10
                else:
                    assert channel["log_rms_contrast"] is None and channel["point_biserial"] is None
    else:
        assert analysis["decision"].startswith("INCONCLUSIVE")
        assert "log_rms" not in analysis and "controls" not in analysis


def test_shared_input_review_is_not_a_physical_or_whole_actor_causality_claim() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-shared-input-causal-cut-audit-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["tests"]["passed"] == 17
    assert result["tests"]["new_parameterized_multinode_cases"] == 3
    assert not any(result["boundaries"].values())
    assert len(result["observations"]) == 3
    source = next(s for s in result["provenance"]["source_files"] if s["path"] == "tests/test_data_types.py")
    assert MODULE._sha256(ROOT / source["path"]) == source["sha256"] or git_history_has_config(source["path"], source["sha256"])


def test_paid_rendezvous_retains_all_controls_and_full_radio_costs() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-rendezvous-v1-20261020")
    raw = ROOT / row["raw_result"]
    assert raw.stat().st_size == 59429728
    assert MODULE._sha256(raw) == row["raw_result_sha256"]
    result = json.loads(raw.read_bytes())
    assert result["error"] is None and result["source_free_gate"]["rows"] == 48
    assert result["result"]["source_reuse"]["native_source_reread"] is False
    assert result["config_sha256"] == row["config_sha256"]
    assert row["boundaries"]["full_radio_mode_and_control_costs"]
    assert not row["boundaries"]["role_gain"] and not row["boundaries"]["measured_energy"]
    policies = {"fixed_dense", "fixed_sparse2", "fixed_sparse3", "paid_watch"}
    for phase in result["result"]["phases"].values():
        assert len(phase["rows"]) == 24 and {r["policy"] for r in phase["rows"]} == policies
        assert all(r["cost"]["local_sensing_attempts"] == 11664 for r in phase["rows"])
        assert all(r["rendezvous"]["cost"]["beacon_tx_bytes"] == (3159 if r["policy"] == "paid_watch" else 0)
                   for r in phase["rows"])
    probe = {r["policy"]: r for r in result["result"]["phases"]["probe"]["rows"]
             if r["seed"] == 2026101904 and r["erasure_probability"] == 0}
    assert (probe["paid_watch"]["fn"], probe["paid_watch"]["fp"]) == (7, 1)
    assert (probe["fixed_sparse2"]["fn"], probe["fixed_sparse2"]["fp"]) == (6, 4)


def test_ack_leased_clearing_retains_all60_rows_and_quality_harms() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-ack-leased-clearing-v1-20261020")
    raw = ROOT / row["raw_result"]
    assert raw.stat().st_size == 74036706 and MODULE._sha256(raw) == row["raw_result_sha256"]
    record = json.loads(raw.read_bytes())
    assert record["error"] is None and record["source_free_gate"]["rows"] == 60
    assert record["result"]["parity"]["retained_rendezvous_exact_rows"] == 48
    assert not row["boundaries"]["role_gain"] and not row["boundaries"]["unannounced_sink_reset_guarantee"]
    for phase in record["result"]["phases"].values():
        assert len(phase["rows"]) == 30
        for r in phase["rows"]:
            if r["policy"] == "ack_clear2":
                assert r["rendezvous"]["cost"]["beacon_tx_bytes"] == 0
                assert r["rendezvous"]["cost"]["receiver_plan_updates"] == 1458
    probe = {(r["policy"], r["erasure_probability"]): r for r in record["result"]["phases"]["probe"]["rows"]
             if r["seed"] == 2026101904}
    assert (probe["ack_clear2", 0.]["fn"], probe["ack_clear2", 0.]["fp"]) == (6, 1)
    assert probe["ack_clear2", .2]["fn"] == 8 > probe["fixed_sparse2", .2]["fn"] == 6


def test_shared_ACK_promise_retains72rows_costs_tail_and_absent_newPOS_gain() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    entry = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-ack-shared-promise-v1-20261020")
    raw = ROOT / entry["raw_result"]
    assert raw.stat().st_size == 92559727 and MODULE._sha256(raw) == entry["raw_result_sha256"]
    record = json.loads(raw.read_bytes())
    assert record["error"] is None and record["source_free_gate"]["rows"] == 72
    assert record["result"]["parity"]["retained_rendezvous_exact_rows"] == 60
    exact = 0
    for group in record["result"]["phases"].values():
        assert len(group["rows"]) == 36
        base = {(r["seed"], r["erasure_probability"]): r for r in group["rows"] if r["policy"] == "ack_clear2"}
        for r in group["rows"]:
            if r["policy"] != "ack_promise2": continue
            b = base[r["seed"], r["erasure_probability"]]
            assert r["rendezvous"]["boundary"]["unpaid_tail_hours"] == 0
            assert r["wire"]["ack_frame_bytes"] == 15
            assert r["cost"]["ack_tx_bytes"] == 15 * r["cost"]["ack_tx_attempts"]
            assert r["fn"] == b["fn"]
            exact += r["alarm"] == b["alarm"]
            for h, (new, old) in enumerate(zip(r["send_node_bitmasks"], b["send_node_bitmasks"])):
                positive = sum(1 << j for j, flag in enumerate(group["local_flags"][h]) if flag == 2)
                assert not (new & ~old & positive)
    assert exact == 11


def test_experiment_index_does_not_embed_retired_governance_payloads() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows
    assert all("legacy" not in row and "original_config" not in row for row in rows)
    assert all(
        artifact["path"].split("/", 1)[0]
        in {".researchops", "artifacts", "data", "outputs", "runs"}
        for row in rows
        for artifact in row["artifacts"]
    )


def test_changed_source_register_preserves_historical_config_identity() -> None:
    assert git_history_has_config(
        "configs/datasets/sources.yaml",
        "987675cbb756f3c8f8f40478392febc83dd573a43cf17186d53619f1e5e080e1",
    )


def test_retired_uwa_preserves_result_bytes_and_recoverable_config_identity() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retired = [row for row in rows if row["id"].startswith("autorole-p1r-uwa-")]
    assert len(retired) == 2
    for row in retired:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.is_file()
        assert MODULE._sha256(raw) == row["raw_result_sha256"]


def test_retired_chirpbox_rework_preserves_shared_code_and_historical_evidence() -> None:
    for relative in (
        "src/autorole/data/chirpbox_active_rework.py",
        "src/autorole/data/chirpbox_active_rework_experiment.py",
        "scripts/data/run_chirpbox_active_rework.py",
        "tests/test_chirpbox_active_rework.py",
    ):
        assert not (ROOT / relative).exists()
    from autorole.data.chirpbox_active_experiment import load_experiment_config

    config = load_experiment_config(ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml")
    assert "bounded_rework" not in config
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retained = [row for row in rows if row["id"].startswith("autorole-p1r-chirpbox-")]
    assert len(retained) == 2
    assert retained[-1]["status"] == "CLOSE_CHIRPBOX_K4_CURRENT_MATRIX_REWORK_AND_PIVOT"
    for row in retained:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.stat().st_size == next(
            item["size_bytes"] for item in row["artifacts"] if item["path"] == row["raw_result"]
        )
        assert MODULE._sha256(raw) == row["raw_result_sha256"]


def test_locata_selector_stability_independent_replay() -> None:
    """Replay selector rankings from pinned OOF/posterior artifacts without runner imports."""
    import itertools
    import numpy as np
    import pytest
    import subprocess

    directory = ROOT / "outputs/p1r_spatial/locata_selector_stability_v1"
    report_path = directory / "analysis.json"
    csv_path = directory / "rankings.csv"
    npz_path = directory / "winners.npz"
    if not all(path.is_file() for path in (report_path, csv_path, npz_path)):
        pytest.skip("selector-stability artifacts not retained yet")
    def artifact_path(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    def pinned(path, sha256, size_bytes=None):
        raw = artifact_path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha256
        if size_bytes is not None:
            assert len(raw) == size_bytes
        return raw

    def verify_binding(binding):
        """Verify each explicitly SHA-bound report/NPZ reference without runner helpers."""
        assert isinstance(binding, dict)
        pairs = (("path", "sha256"), ("fit_report", "fit_report_sha256"))
        for path_key, sha_key in pairs:
            if path_key in binding:
                assert isinstance(binding.get(path_key), str) and isinstance(binding.get(sha_key), str)
                pinned(binding[path_key], binding[sha_key], binding.get("size_bytes") if path_key == "path" else None)
        if "report" in binding:
            sha = binding.get("report_sha256", binding.get("sha256"))
            assert isinstance(binding.get("report"), str) and isinstance(sha, str)
            pinned(binding["report"], sha)
        for value in binding.values():
            if isinstance(value, dict):
                verify_binding(value)

    def historical_source(path, sha, provenance):
        raw_path = ROOT / path
        if raw_path.is_file() and hashlib.sha256(raw_path.read_bytes()).hexdigest() == sha:
            return True
        commit = provenance.get("head") if isinstance(provenance, dict) else None
        if not isinstance(commit, str) or len(commit) != 40:
            return False
        try:
            blob = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return False
        return hashlib.sha256(blob).hexdigest() == sha

    def metric(labels, prediction):
        confusion = np.bincount(3 * labels.astype(np.int64) + prediction.astype(np.int64), minlength=9).reshape(3, 3)
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        f1 = np.divide(2 * np.diag(confusion), denominator, out=np.zeros(3, dtype=np.float64), where=denominator != 0)
        return {"accuracy": float((labels == prediction).mean()), "macro_f1": float(f1.mean()),
                "per_class_f1": f1.tolist(), "confusion": confusion.tolist()}

    def probabilities(active, method, model):
        value = active.astype(np.float64)
        if method == "raw_mean":
            return value.mean(axis=1, dtype=np.float64)
        mean = value.mean(axis=1)
        log_k = np.full((len(value), 1), np.log(value.shape[1]) / np.log(15), dtype=np.float64)
        features = (np.concatenate((mean, value.max(axis=1), value.var(axis=1), log_k), axis=1)
                    if method == "moment_mlp" else np.concatenate((mean, log_k), axis=1))
        arrays = model
        normalized = (features - arrays["mean"]) / arrays["std"]
        logits = normalized @ arrays["parameter_0"] + arrays["parameter_1"]
        if method != "linear":
            logits = np.maximum(logits, 0) @ arrays["parameter_2"] + arrays["parameter_3"]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    report = json.loads(report_path.read_bytes())
    assert report["complete"] and report["schema"] == "autorole.locata_selector_stability.v1"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False
    assert report["recording3_opened"] is False and report["model_training"] is False
    assert report["provenance_before"] == report["provenance_after"]
    for name, relative in (("runner", "scripts/data/check_locata_selector_stability.py"),
                           ("learned", "scripts/data/run_locata_learned_fusion.py"),
                           ("convergence", "scripts/data/run_locata_linear_convergence.py"),
                           ("fusion", "scripts/data/analyze_locata_fusion.py")):
        before, after = report[f"{name}_sha256_before"], report[f"{name}_sha256_after"]
        assert before == after and historical_source(relative, before, report["provenance_before"])
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    row = ledger["autorole-p1r-locata-selector-stability-v1-20261025"]
    for artifact in row["artifacts"]:
        path = ROOT / artifact["path"]
        raw = path.read_bytes()
        assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    assert row["raw_result"] == str(report_path.relative_to(ROOT))
    assert row["raw_result_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    verify_binding(report["input"])
    for binding in report["fold_bindings"]:
        verify_binding(binding)
    for binding in report["model_bindings"].values():
        assert binding["kind"] == "frozen_successor_head"
        verify_binding(binding)

    input_report = json.loads(pinned(report["input"]["report"], report["input"]["report_sha256"]))
    verify_binding(input_report.get("npz_artifact", {}))
    with np.load(__import__("io").BytesIO(pinned(**{k: report["input"][k] for k in ("path", "sha256", "size_bytes")})), allow_pickle=False) as source:
        assert set(source.files) == {"features", "labels", "endpoint_indices", "cuts"}
        labels, cuts = source["labels"], source["cuts"]
    assert labels.shape == cuts.shape == (256,) and labels.dtype == np.uint8
    assert input_report["npz_artifact"] == {k: report["input"][k] for k in ("path", "sha256", "size_bytes")}

    oof = np.empty((256, 15, 3), dtype=np.float32)
    covered = np.zeros(256, dtype=bool)
    for fold, binding in enumerate(report["fold_bindings"]):
        fold_report = json.loads(pinned(binding["report"], binding["sha256"]))
        assert fold_report["complete"] and fold_report["fold"] == fold
        assert fold_report["input"]["report_sha256"] == report["input"]["report_sha256"]
        artifact = fold_report["npz_artifact"]
        verify_binding(artifact)
        with np.load(__import__("io").BytesIO(pinned(**artifact)), allow_pickle=False) as arrays:
            held = arrays["held_indices"]
            expected = np.arange(fold * 64, (fold + 1) * 64)
            assert np.array_equal(held, expected) and not covered[held].any()
            assert np.array_equal(arrays["held_labels"], labels[held]) and np.array_equal(arrays["held_cuts"], cuts[held])
            posterior = arrays["held_posterior"]
            assert posterior.shape == (64, 15, 3) and posterior.dtype == np.float32
            assert np.isfinite(posterior).all() and np.allclose(posterior.sum(axis=2), 1, atol=1e-6, rtol=0)
            oof[held] = posterior; covered[held] = True
    assert covered.all()

    shapes = {"linear": ((4, 3), (3,)), "mean_mlp": ((4, 28), (28,), (28, 3), (3,)),
              "moment_mlp": ((10, 16), (16,), (16, 3), (3,))}
    models = {}
    for method, binding in report["model_bindings"].items():
        fit = json.loads(pinned(binding["fit_report"], binding["fit_report_sha256"]))
        assert fit["complete"] and fit["model_training"] is True and fit["fold_bindings"] == report["fold_bindings"]
        artifact = fit["npz_artifact"]
        assert artifact == binding["fit_model"]
        with np.load(__import__("io").BytesIO(pinned(**artifact)), allow_pickle=False) as arrays:
            expected_names = {"mean", "std", "gradient", "loss_trace"} | {f"parameter_{i}" for i in range(len(shapes[method]))}
            assert set(arrays.files) == expected_names
            model = {key: arrays[key] for key in arrays.files}
        assert model["mean"].shape == model["std"].shape == (shapes[method][0][0],)
        assert all(model[f"parameter_{i}"].shape == shape for i, shape in enumerate(shapes[method]))
        assert all(value.dtype == np.float64 and np.isfinite(value).all() for value in model.values()) and np.all(model["std"] > 0)
        models[method] = model
    with np.load(npz_path, allow_pickle=False) as saved:
        saved_arrays = {key: saved[key] for key in saved.files}
    assert np.array_equal(saved_arrays.pop("labels"), labels) and np.array_equal(saved_arrays.pop("cuts"), cuts)
    assert len(saved_arrays) == 60
    with csv_path.open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == report["csv_rows"] == 29700
    assert set(report["methods"]) == {"raw_mean", "linear", "mean_mlp", "moment_mlp"}
    assert tuple(report["ks"]) == (1, 2, 4)
    subsets = {k: list(itertools.combinations(range(15), k)) for k in report["ks"]}
    by_group = {}
    for method in report["methods"]:
        for scope in ["full", "omit_block_0", "omit_block_1", "omit_block_2", "omit_block_3"]:
            for k in report["ks"]:
                rows = [item for item in table if item["method"] == method and item["scope"] == scope and int(item["k"]) == k]
                assert len(rows) == len(subsets[k])
                assert [int(item["rank"]) for item in rows] == list(range(1, len(rows) + 1))
                assert all(len(item["subset"].split("|")) == k for item in rows)
                assert all(sum(int(item[f"class_{c}"]) for c in range(3)) == int(item["support"]) for item in rows)
                by_group[method, scope, k] = rows
    for method, summary in report["summaries"].items():
        for k, detail in summary.items():
            k = int(k); full_ranking = []
            for scope_id, scope in enumerate(("full", "omit_block_0", "omit_block_1", "omit_block_2", "omit_block_3")):
                indices = np.arange(256) if scope_id == 0 else np.concatenate((np.arange(0, (scope_id - 1) * 64), np.arange(scope_id * 64, 256)))
                ranked = []
                for subset in subsets[k]:
                    prediction = probabilities(oof[indices][:, subset, :], method, models.get(method)).argmax(axis=1).astype(np.uint8)
                    ranked.append((subset, metric(labels[indices], prediction), prediction))
                ranked.sort(key=lambda entry: (-entry[1]["macro_f1"], -entry[1]["accuracy"], entry[0]))
                rows = by_group[method, scope, k]
                assert [tuple(map(int, item["subset"].split("|"))) for item in rows] == [entry[0] for entry in ranked]
                for item, (_, values, _) in zip(rows, ranked):
                    assert int(item["support"]) == len(indices)
                    assert [int(item[f"class_{c}"]) for c in range(3)] == np.bincount(labels[indices], minlength=3).tolist()
                    assert json.loads(item["confusion"]) == values["confusion"]
                    np.testing.assert_allclose([float(item[x]) for x in ("accuracy", "macro_f1", "f1_0", "f1_1", "f1_2")], [values["accuracy"], values["macro_f1"], *values["per_class_f1"]], atol=1e-14, rtol=0)
                key = f"{method}_{scope}_k{k}"
                assert key in saved_arrays and saved_arrays[key].shape == (len(indices),)
                np.testing.assert_array_equal(saved_arrays[key], ranked[0][2])
                if scope_id == 0:
                    full_ranking = ranked
                    assert detail["full_winner"] == list(ranked[0][0])
                    np.testing.assert_allclose(detail["full_best_minus_second_macro_f1"], ranked[0][1]["macro_f1"] - ranked[1][1]["macro_f1"], atol=1e-14, rtol=0)
                    assert detail["full_winner_metrics"] == ranked[0][1]
                else:
                    omission = detail["omissions"][scope_id - 1]
                    winner = ranked[0][0]; full = full_ranking[0][0]
                    assert omission["block"] == scope_id - 1 and omission["omitted_start"] == (scope_id - 1) * 64 and omission["omitted_stop_exclusive"] == scope_id * 64
                    assert omission["complement_class_counts"] == np.bincount(labels[indices], minlength=3).tolist()
                    assert omission["winner"] == list(winner)
                    np.testing.assert_allclose(omission["overlap_fraction"], len(set(full) & set(winner)) / k, atol=1e-14, rtol=0)
                    np.testing.assert_allclose(omission["full_score_regret_macro_f1"], full_ranking[0][1]["macro_f1"] - next(x[1]["macro_f1"] for x in full_ranking if x[0] == winner), atol=1e-14, rtol=0)
                    assert omission["full_winner_rank_on_complement"] == next(i for i, value in enumerate(ranked, 1) if value[0] == full)


def test_locata_continuous_trace_pilot_independent_replay() -> None:
    """Independent retained-artifact replay of the 64-cut native R1 admission trace."""
    import os
    import struct
    import numpy as np
    import pytest

    directory = ROOT / "outputs/p1r_spatial/locata_continuous_trace_v1"
    result_path, trace_path = directory / "trace.json", directory / "trace.npz"
    if not (result_path.is_file() and trace_path.is_file()):
        pytest.skip("continuous trace pilot artifacts not retained yet")

    def raw(path, sha, size=None):
        value = Path(path)
        value = value if value.is_absolute() else ROOT / value
        body = value.read_bytes()
        assert hashlib.sha256(body).hexdigest() == sha
        if size is not None: assert len(body) == size
        return body

    def load_npz(binding):
        import io
        with np.load(io.BytesIO(raw(binding["path"], binding["sha256"], binding["size_bytes"])), allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def frontend(history):
        """The frozen four-control/18x40-mel contract, reproduced without frontend imports."""
        x = np.asarray(history, dtype=np.float64)
        assert x.shape == (9600,) and np.isfinite(x).all()
        hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        edges = mel_to_hz(np.linspace(hz_to_mel(125.0), hz_to_mel(7500.0), 42))
        frequency = np.fft.rfftfreq(2048, 1 / 48000.0)
        weights = np.maximum(0.0, np.minimum(
            (frequency[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
            (edges[2:, None] - frequency[None, :]) / (edges[2:, None] - edges[1:-1, None]),
        )); weights /= weights.sum(axis=1, keepdims=True)
        log_rms = lambda value: np.log(max(np.sqrt(np.mean(value * value)), 1e-12))
        controls = (log_rms(x), np.log(max(np.max(np.abs(x)), 1e-12)),
                    np.mean((x[:-1] < 0) != (x[1:] < 0)), log_rms(x[4800:]) - log_rms(x[:4800]))
        frames = np.stack([x[start:start + 1200] for start in range(240, 8401, 480)])
        power = np.abs(np.fft.rfft(frames * np.hanning(1200), n=2048, axis=1)) ** 2 / 2048.0
        result = np.concatenate((controls, np.log(np.maximum(power @ weights.T, 1e-12)).ravel())).astype(np.float32)
        assert result.shape == (724,) and np.isfinite(result).all()
        return result

    def posterior(features, model, method):
        x = (features.astype(np.float64) - model["mean"]) / model["std"]
        logits = (x[..., :4] if method == "energy" else x) @ model["parameter_0"] + model["parameter_1"]
        if method == "mlp": logits = np.maximum(logits, 0) @ model["parameter_2"] + model["parameter_3"]
        logits -= logits.max(axis=-1, keepdims=True)
        value = np.exp(logits); return (value / value.sum(axis=-1, keepdims=True)).astype(np.float32)

    report = json.loads(result_path.read_bytes())
    assert report["complete"] and report["schema"] == "autorole.locata_continuous_trace.v1"
    assert report["source_pcm_opened"] is True and report["pcm_samples_decoded"] is True and report["recording2_opened"] is False and report["recording3_opened"] is False
    assert report["model_training"] is False and report["provenance_before"] == report["provenance_after"]
    def historical_bytes(path):
        import subprocess
        return subprocess.check_output(["git", "show", f"{report['provenance_before']['head']}:{path}"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
    for name, path in (("runner", "scripts/data/prepare_locata_continuous_trace.py"),
                       ("pilot", "scripts/data/run_locata_activity_pilot.py"),
                       ("frontend", "src/autorole/data/locata_activity_features.py"),
                       ("qualifier", "scripts/data/check_locata_activity.py"),
                       ("fusion", "scripts/data/analyze_locata_fusion.py")):
        assert report[f"{name}_sha256_before"] == report[f"{name}_sha256_after"]
        assert hashlib.sha256(historical_bytes(path)).hexdigest() == report[f"{name}_sha256_before"]
    assert hashlib.sha256(historical_bytes("configs/tasks/locata_native_activity.yaml")).hexdigest() == "19508392345133acaf8005b3d371d43b82668d49996e903cad1d5c72c439f4ac"
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    entry = ledger["autorole-p1r-locata-continuous-trace-v1-20261025"]
    for artifact in entry["artifacts"]:
        assert raw(artifact["path"], artifact["sha256"], artifact["size_bytes"])
    assert entry["raw_result"] == str(result_path.relative_to(ROOT))
    assert entry["raw_result_sha256"] == hashlib.sha256(result_path.read_bytes()).hexdigest()
    assert report["npz_artifact"] == {"path": str(trace_path.absolute()), "sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(), "size_bytes": trace_path.stat().st_size}

    trace = load_npz(report["npz_artifact"])
    expected = {"cuts", "labels", "features", "history_starts", "commit_samples", "reference_ready_mask", "cold_after_commit_ready_mask",
                "history_unique_samples_per_node", "continuous_charged_samples_per_node", "frontend_calls", "energy_classifier_calls", "mlp_classifier_calls",
                "energy_payload_bytes", "mlp_payload_bytes", "energy_posterior", "energy_predictions", "mlp_posterior", "mlp_predictions"}
    assert set(trace) == expected
    cuts, labels, features = trace["cuts"], trace["labels"], trace["features"]
    assert np.array_equal(cuts, 12000 + 960 * np.arange(64)) and labels.shape == (64,) and labels.dtype == np.uint8
    assert features.shape == (64, 15, 724) and features.dtype == np.float32 and np.isfinite(features).all()
    assert np.array_equal(trace["history_starts"], cuts - 9599) and np.array_equal(trace["commit_samples"], cuts - 960)
    assert np.array_equal(trace["reference_ready_mask"], np.ones((64, 15), dtype=bool))
    assert trace["cold_after_commit_ready_mask"].shape == (64, 15)
    hashes = report["trace"]["window_sha256_little_endian_interleaved"]
    assert len(hashes) == 64 and all(isinstance(value, str) and len(value) == 64 for value in hashes)

    source = report["source_verification"]
    verification = json.loads(raw(source["path"], source["sha256"]))
    assert verification["complete"] and verification["whole_member_crc_verified"] and verification["sha256"] == source["wave_sha256"] == report["wave_sha256"]
    wave = Path(source["wave_path"]); assert wave == Path(verification["wave_path"]) and wave.stat().st_size == source["wave_size_bytes"] and wave.is_file()
    fd = os.open(wave, os.O_RDONLY)
    try:
        header = os.pread(fd, 192, 0)
        assert header[:4] == b"RIFF" and header[8:12] == b"WAVE"
        assert struct.unpack_from("<HHIIHH", header, 20) == (3, 15, 48000, 5760000, 120, 64)
        histories = []
        for i, cut in enumerate(cuts):
            body = os.pread(fd, 9600 * 120, 192 + int(cut - 9599) * 120)
            assert len(body) == 9600 * 120 and hashlib.sha256(body).hexdigest() == hashes[i]
            histories.append(np.frombuffer(body, dtype="<f8").reshape(9600, 15).copy())
        for left, right in zip(histories, histories[1:]): np.testing.assert_array_equal(left[960:], right[:-960])
    finally:
        os.close(fd)

    # Retained VAD is re-read from the pinned ZIP evidence; this is independent of preparation code.
    vad = json.loads(raw("outputs/p1r_spatial/locata_activity_metadata_v1.json", "fcd325820e4f2d47ba1a297d542416af04b95adeadc6299f751ece174cb37c3b"))
    parent = json.loads(raw("outputs/p1r_spatial/locata_zip_metadata_v1.json", vad["parent_sha256"]))
    with _locata_cached_zip(parent, vad["new_attempts"]) as archive:
        names = ("dev/task4/recording1/dicit/VAD_dicit_talker1.txt", "dev/task4/recording1/dicit/VAD_dicit_talker2.txt")
        streams = [np.fromstring(archive.read(name).split(b"\n", 1)[1].decode("ascii"), sep=" ", dtype=np.uint8) for name in names]
    np.testing.assert_array_equal(labels, (streams[0][cuts] + streams[1][cuts]).astype(np.uint8))

    assert np.array_equal(trace["history_unique_samples_per_node"], np.r_[9600, np.full(63, 960)])
    assert np.array_equal(trace["continuous_charged_samples_per_node"], np.r_[12000, np.full(63, 960)])
    assert trace["history_unique_samples_per_node"].sum() == 70080
    assert trace["continuous_charged_samples_per_node"].sum() == 72480
    assert all(np.array_equal(trace[key], np.full(64, 15, trace[key].dtype)) for key in ("frontend_calls", "energy_classifier_calls", "mlp_classifier_calls"))
    assert all(np.array_equal(trace[key], np.full(64, 180, trace[key].dtype)) for key in ("energy_payload_bytes", "mlp_payload_bytes"))
    assert not trace["cold_after_commit_ready_mask"].any()
    assert report["trace"]["accounting"] == {"history_union_samples_per_node": 70080, "continuous_charged_samples_per_node": 72480,
                                                  "history_union_sample_values_all15": 1051200, "continuous_charged_sample_values_all15": 1087200,
                                                  "sample0_consumed": False, "warmup_only_prefix_samples": 2400,
                                                  "per_cut_arrays_are_increments": True, "energy_classifier_macs_per_call": 12,
                                                  "mlp_classifier_macs_per_call": 23264, "payload_assumption": "12 bytes/node/cut/arm, payload only"}

    prepared = load_npz(report["input"])
    sparse_ids = np.asarray((0, 11, 23, 34, 46, 58))
    sparse = np.searchsorted(prepared["cuts"], cuts)
    present = sparse < len(prepared["cuts"]); present[present] &= prepared["cuts"][sparse[present]] == cuts[present]
    assert np.array_equal(np.flatnonzero(present), sparse_ids)
    np.testing.assert_array_equal(features[present], prepared["features"][sparse[present]])
    np.testing.assert_array_equal(labels[present], prepared["labels"][sparse[present]])
    for index in sorted({0, 63, *sparse_ids.tolist()}):
        for channel in range(15): np.testing.assert_array_equal(features[index, channel], frontend(histories[index][:, channel]))

    for method in ("energy", "mlp"):
        binding = report["model_bindings"][method]
        assert hashlib.sha256(raw(binding["report_path"], binding["report_sha256"])).hexdigest() == binding["report_sha256"]
        with np.load(__import__("io").BytesIO(raw(binding["npz_path"], binding["npz_sha256"])), allow_pickle=False) as archive:
            model = {key: archive[key] for key in archive.files}
        values = posterior(features, model, method)
        np.testing.assert_allclose(values, trace[f"{method}_posterior"], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(values.argmax(axis=2).astype(np.uint8), trace[f"{method}_predictions"])


def test_locata_continuous_trace_full_manifest_independent_replay() -> None:
    """Stream-replay every R1 endpoint in the chained retained trace manifest."""
    import io
    import os
    import subprocess
    import numpy as np
    import pytest

    manifest_path = ROOT / "outputs/p1r_spatial/locata_continuous_trace_full_v1/manifest.json"
    if not manifest_path.is_file():
        pytest.skip("full continuous trace manifest not retained yet")

    def pinned(binding):
        path = Path(binding["path"]); path = path if path.is_absolute() else ROOT / path
        body = path.read_bytes()
        assert len(body) == binding["size_bytes"] and hashlib.sha256(body).hexdigest() == binding["sha256"]
        return body

    def historic(path, sha, provenance):
        current = ROOT / path
        if current.is_file() and hashlib.sha256(current.read_bytes()).hexdigest() == sha: return True
        try:
            blob = subprocess.check_output(["git", "show", f"{provenance['head']}:{path}"], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, KeyError, subprocess.SubprocessError):
            return False
        return hashlib.sha256(blob).hexdigest() == sha

    def feature(history):
        x = np.asarray(history, dtype=np.float64); assert x.shape == (9600,) and np.isfinite(x).all()
        to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        edge = to_hz(np.linspace(to_mel(125.), to_mel(7500.), 42)); hz = np.fft.rfftfreq(2048, 1 / 48000.)
        weight = np.maximum(0., np.minimum((hz[None, :] - edge[:-2, None]) / (edge[1:-1, None] - edge[:-2, None]),
                                            (edge[2:, None] - hz[None, :]) / (edge[2:, None] - edge[1:-1, None])))
        weight /= weight.sum(axis=1, keepdims=True)
        rms = lambda y: np.log(max(np.sqrt(np.mean(y * y)), 1e-12))
        control = (rms(x), np.log(max(np.abs(x).max(), 1e-12)), np.mean((x[:-1] < 0) != (x[1:] < 0)), rms(x[4800:]) - rms(x[:4800]))
        frames = np.stack([x[i:i + 1200] for i in range(240, 8401, 480)])
        power = np.abs(np.fft.rfft(frames * np.hanning(1200), n=2048, axis=1)) ** 2 / 2048.
        return np.concatenate((control, np.log(np.maximum(power @ weight.T, 1e-12)).ravel())).astype(np.float32)

    def forward(features, model, kind):
        x = (features.astype(np.float64) - model["mean"]) / model["std"]
        logits = (x[..., :4] if kind == "energy" else x) @ model["parameter_0"] + model["parameter_1"]
        if kind == "mlp": logits = np.maximum(logits, 0) @ model["parameter_2"] + model["parameter_3"]
        logits -= logits.max(axis=-1, keepdims=True); value = np.exp(logits)
        return (value / value.sum(axis=-1, keepdims=True)).astype(np.float32)

    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["complete"] and manifest["schema"] == "autorole.locata_continuous_trace_full.v1"
    assert manifest["source_pcm_opened"] is True and manifest["recording2_opened"] is False and manifest["recording3_opened"] is False and manifest["model_training"] is False
    chunks = manifest["chunks"]
    assert len(chunks) == 47 and [int(item["start_index"]) for item in chunks] == [0, *range(64, 2945, 64)]
    assert [int(item["count"]) for item in chunks] == [64, *([64] * 45), 31]
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    entry = ledger["autorole-p1r-locata-continuous-trace-full-v1-20261025"]
    for artifact in entry["artifacts"]: pinned(artifact)
    assert entry["raw_result"] == str(manifest_path.relative_to(ROOT)) and entry["raw_result_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert manifest["summary"] == {"total_dense_cuts": 2975, "sparse_intersections": 256, "within_chunk_overlap_checks": 2928,
                                    "cross_chunk_boundaries": 46, "history_union_samples_per_node": 2864640,
                                    "continuous_charged_samples_per_node": 2867040, "frontend_calls": 44625,
                                    "energy_classifier_calls": 44625, "mlp_classifier_calls": 44625,
                                    "energy_payload_bytes": 535500, "mlp_payload_bytes": 535500}
    assert len(manifest["resource_deferrals"]) == 2
    for binding in manifest["resource_deferrals"]:
        failed = json.loads(pinned(binding))
        assert failed["complete"] is False and failed["source_pcm_opened"] is False and failed["pcm_samples_decoded"] is False
        assert failed["recording2_opened"] is False and failed["recording3_opened"] is False and failed["model_training"] is False

    first_report = json.loads(pinned(chunks[0]["report"]))
    source = first_report["source_verification"]
    verification = json.loads(pinned({"path": source["path"], "sha256": source["sha256"], "size_bytes": Path(source["path"]).stat().st_size}))
    assert verification["complete"] and verification["whole_member_crc_verified"] and verification["sha256"] == source["wave_sha256"]
    fd = os.open(source["wave_path"], os.O_RDONLY)
    try:
        assert os.fstat(fd).st_size == source["wave_size_bytes"]
        prepared_binding = first_report["input"]
        with np.load(io.BytesIO(pinned(prepared_binding)), allow_pickle=False) as z: prepared = {key: z[key] for key in z.files}
        models = {}
        for kind, binding in first_report["model_bindings"].items():
            assert hashlib.sha256(pinned({"path": binding["report_path"], "sha256": binding["report_sha256"], "size_bytes": Path(binding["report_path"]).stat().st_size})).hexdigest() == binding["report_sha256"]
            with np.load(io.BytesIO(pinned(binding["npz_artifact"])), allow_pickle=False) as z: models[kind] = {key: z[key] for key in z.files}

        semantic = first_report["semantic_bindings"]
        activity = json.loads(pinned({"path": semantic["activity_path"], "sha256": semantic["activity_sha256"], "size_bytes": Path(semantic["activity_path"]).stat().st_size}))
        parent = json.loads(pinned({"path": semantic["directory_path"], "sha256": semantic["directory_sha256"], "size_bytes": Path(semantic["directory_path"]).stat().st_size}))
        assert json.loads(pinned({"path": semantic["clock_audit_path"], "sha256": semantic["clock_audit_sha256"], "size_bytes": Path(semantic["clock_audit_path"]).stat().st_size}))["complete"]
        with _locata_cached_zip(parent, activity["new_attempts"]) as archive:
            vad = [np.fromstring(archive.read(name).split(b"\n", 1)[1].decode("ascii"), sep=" ", dtype=np.uint8)
                   for name in ("dev/task4/recording1/dicit/VAD_dicit_talker1.txt", "dev/task4/recording1/dicit/VAD_dicit_talker2.txt")]

        previous = None; seen = []; sparse_seen = 0; sums = {key: 0 for key in ("history_unique_samples_per_node", "continuous_charged_samples_per_node", "frontend_calls", "energy_classifier_calls", "mlp_classifier_calls", "energy_payload_bytes", "mlp_payload_bytes")}
        feature_rows = set(np.linspace(0, 2974, 16, dtype=int).tolist())
        for chunk_no, item in enumerate(chunks):
            report = json.loads(pinned(item["report"])); artifact = item["npz_artifact"]
            assert report["complete"] and report["npz_artifact"] == artifact and report["source_pcm_opened"] is True
            assert report["recording2_opened"] is False and report["recording3_opened"] is False and report["model_training"] is False
            assert report["provenance_before"] == report["provenance_after"]
            assert report["source_verification"] == source and report["input"] == prepared_binding and report["model_bindings"] == first_report["model_bindings"]
            assert report["semantic_bindings"] == semantic
            for name, path in (("pilot", "scripts/data/run_locata_activity_pilot.py"), ("frontend", "src/autorole/data/locata_activity_features.py"),
                               ("qualifier", "scripts/data/check_locata_activity.py"), ("fusion", "scripts/data/analyze_locata_fusion.py")):
                assert report[f"{name}_sha256_before"] == report[f"{name}_sha256_after"]
                assert historic(path, report[f"{name}_sha256_before"], report["provenance_before"])
            runner = "scripts/data/prepare_locata_continuous_trace.py"
            assert report["runner_sha256_before"] == report["runner_sha256_after"] and historic(runner, report["runner_sha256_before"], report["provenance_before"])
            if chunk_no:
                assert report["cohort"] == {"start_index": int(item["start_index"]), "count": int(item["count"]), "total": 2975}
                previous_item = chunks[chunk_no - 1]
                prior_path = Path(previous_item["report"]["path"])
                assert report["previous_binding"] == {"report": str((ROOT / prior_path).absolute()) if not prior_path.is_absolute() else str(prior_path),
                                                      "sha256": previous_item["report"]["sha256"], "npz_artifact": previous_item["npz_artifact"]}
            with np.load(io.BytesIO(pinned(artifact)), allow_pickle=False) as z: arrays = {key: z[key] for key in z.files}
            count, start = int(item["count"]), int(item["start_index"])
            assert arrays["features"].shape == (count, 15, 724) and arrays["features"].dtype == np.float32
            cuts = arrays["cuts"]; assert np.array_equal(cuts, 12000 + 960 * np.arange(start, start + count))
            assert np.array_equal(arrays["labels"], (vad[0][cuts] + vad[1][cuts]).astype(np.uint8))
            assert arrays["reference_ready_mask"].all() and not arrays["cold_after_commit_ready_mask"].any()
            for key in sums: sums[key] += int(arrays[key].sum())
            for kind in ("energy", "mlp"):
                value = forward(arrays["features"], models[kind], kind)
                np.testing.assert_allclose(value, arrays[f"{kind}_posterior"], atol=1e-7, rtol=0)
                np.testing.assert_array_equal(value.argmax(axis=2).astype(np.uint8), arrays[f"{kind}_predictions"])
            sparse = np.searchsorted(prepared["cuts"], cuts); present = sparse < len(prepared["cuts"]); present[present] &= prepared["cuts"][sparse[present]] == cuts[present]
            np.testing.assert_array_equal(arrays["features"][present], prepared["features"][sparse[present]])
            sparse_seen += int(present.sum()); seen.extend(cuts.tolist())
            for local, cut in enumerate(cuts):
                body = os.pread(fd, 9600 * 120, 192 + (int(cut) - 9599) * 120)
                assert len(body) == 9600 * 120 and hashlib.sha256(body).hexdigest() == report["trace"]["window_sha256_little_endian_interleaved"][local]
                history = np.frombuffer(body, dtype="<f8").reshape(9600, 15).copy()
                if previous is not None: np.testing.assert_array_equal(previous[960:], history[:-960])
                if start + local in feature_rows:
                    for channel in range(15): np.testing.assert_array_equal(arrays["features"][local, channel], feature(history[:, channel]))
                previous = history
            if chunk_no:
                prior = report["trace"]["previous_boundary"]
                assert prior == {"previous_cut": int(cuts[0] - 960), "current_cut": int(cuts[0]), "overlap_samples_per_channel": 8640, "exact": True}
            else: assert "previous_boundary" not in report["trace"]
    finally:
        os.close(fd)
    assert seen == (12000 + 960 * np.arange(2975)).tolist() and sparse_seen == 256
    assert sums == {"history_unique_samples_per_node": 2864640, "continuous_charged_samples_per_node": 2867040,
                    "frontend_calls": 44625, "energy_classifier_calls": 44625, "mlp_classifier_calls": 44625,
                    "energy_payload_bytes": 535500, "mlp_payload_bytes": 535500}


def test_locata_paid_k1_independent_replay() -> None:
    """Numerically replay retained full-trace K1 policies without the producer or oracle helper."""
    import ast
    import io
    import subprocess
    import numpy as np
    import pytest

    directory = ROOT / "outputs/p1r_spatial/locata_paid_k1_v1"
    report_path, npz_path, csv_path = directory / "analysis.json", directory / "trajectories.npz", directory / "summary.csv"
    if not all(path.is_file() for path in (report_path, npz_path, csv_path)):
        pytest.skip("paid K1 artifacts not retained yet")

    def binding(value):
        path = Path(value["path"]); path = path if path.is_absolute() else ROOT / path
        raw = path.read_bytes(); assert len(raw) == value["size_bytes"] and hashlib.sha256(raw).hexdigest() == value["sha256"]
        return raw

    def historic(relative, sha, provenance):
        path = ROOT / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha: return True
        try: raw = subprocess.check_output(["git", "show", f"{provenance['head']}:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, KeyError, subprocess.SubprocessError): return False
        return hashlib.sha256(raw).hexdigest() == sha

    def metrics(y, p):
        conf = np.bincount(3 * y.astype(np.int64) + p.astype(np.int64), minlength=9).reshape(3, 3)
        den = conf.sum(0) + conf.sum(1); f1 = np.divide(2 * np.diag(conf), den, out=np.zeros(3), where=den != 0)
        return {"accuracy": float((y == p).mean()), "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(),
                "confusion": conf.tolist(), "errors": int(np.count_nonzero(y != p)), "class_counts": np.bincount(y, minlength=3).tolist()}

    def replay(post, nodes, requested, y, compiled):
        t = len(y); age = np.empty(t, np.uint8); ready = np.empty(t, bool); emit = np.empty(t, bool); out = np.empty(t, np.uint8); stale = np.empty(t, np.int16)
        active, run, held, switches, last_stale = int(nodes[0]), 10, None, 0, 0
        for i in range(t):
            node = int(nodes[i])
            if i:
                if node == active: run = min(10, run + 1)
                else: active, run, switches = node, 1, switches + 1
            age[i], ready[i] = run, run == 10; emit[i] = bool(ready[i] and requested[i])
            if emit[i]: held, last_stale = int(post[i, node].argmax()), 0
            else: last_stale += 1
            assert held is not None; out[i], stale[i] = held, last_stale
        calls = int(emit.sum()); cost = {"sample_values": 12000 + 960 * (t - 1), "frontend_calls": calls, "classifier_calls": calls,
                "posterior_bytes": 12 * calls, "activation_events": switches + 1, "switches": switches,
                "control_bytes": 4 if compiled else 4 * (switches + 1), "total_declared_payload_bytes": 12 * calls + (4 if compiled else 4 * (switches + 1)),
                "cold_steps": int((~ready).sum()), "max_staleness_steps": int(stale.max()), "total_staleness_steps": int(stale.sum())}
        return age, ready, emit, out, stale, cost

    def backward_errors(q, y, switches):
        # V[i, age-1, held] is remaining error from t onward after t-1 state.
        nodes, h = q.shape[1], 10; value = np.zeros((nodes, h, 3), np.int32)
        for t in range(len(y) - 1, 0, -1):
            nxt = np.empty_like(value)
            for i in range(nodes):
                for age in range(1, h + 1):
                    a = min(h, age + 1)
                    for held in range(3):
                        choices = [int(held != y[t]) + value[i, a - 1, held]]
                        if a == h:
                            fresh = int(q[t, i]); choices.append(int(fresh != y[t]) + value[i, h - 1, fresh])
                        if switches:
                            choices.extend(int(held != y[t]) + value[j, 0, held] for j in range(nodes) if j != i)
                        nxt[i, age - 1, held] = min(choices)
            value = nxt
        initial = [int(q[0, i] != y[0]) + value[i, h - 1, int(q[0, i])] for i in range(nodes)]
        return np.asarray(initial), int(min(initial))

    report = json.loads(report_path.read_bytes())
    assert report["complete"] and report["schema"] == "autorole.locata_paid_k1.v1"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False and report["recording3_opened"] is False and report["model_training"] is False
    assert report["provenance_before"] == report["provenance_after"]
    modules = {"runner": "scripts/data/run_locata_paid_k1.py", "pilot": "scripts/data/run_locata_activity_pilot.py", "fusion": "scripts/data/analyze_locata_fusion.py", "oracle": "scripts/data/locata_k1_oracle.py"}
    for name, path in modules.items(): assert report["module_sha256_before"][name] == report["module_sha256_after"][name] and historic(path, report["module_sha256_before"][name], report["provenance_before"])
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    entry = ledger["autorole-p1r-locata-paid-k1-v1-20261025"]
    for item in entry["artifacts"]: binding(item)
    assert entry["raw_result"] == str(report_path.relative_to(ROOT)) and entry["raw_result_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert report["npz_artifact"] == {"path": str(npz_path.absolute()), "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(), "size_bytes": npz_path.stat().st_size}
    assert report["csv_artifact"] == {"path": str(csv_path.absolute()), "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "size_bytes": csv_path.stat().st_size}

    manifest = json.loads(binding({"path": report["input"]["manifest"], "sha256": report["input"]["sha256"], "size_bytes": Path(report["input"]["manifest"]).stat().st_size}))
    labels, cuts, posterior = [], [], {"energy": [], "mlp": []}
    for chunk in report["input"]["chunks"]:
        with np.load(io.BytesIO(binding(chunk["npz_artifact"])), allow_pickle=False) as z:
            labels.append(z["labels"]); cuts.append(z["cuts"])
            for head in posterior: posterior[head].append(z[f"{head}_posterior"])
    labels, cuts = np.concatenate(labels), np.concatenate(cuts); posterior = {key: np.concatenate(value) for key, value in posterior.items()}
    assert manifest["complete"] and len(labels) == 2975 and np.array_equal(cuts, 12000 + 960 * np.arange(2975))
    with np.load(npz_path, allow_pickle=False) as z: saved = {key: z[key] for key in z.files}
    assert np.array_equal(saved.pop("labels"), labels) and np.array_equal(saved.pop("cuts"), cuts)
    with csv_path.open(newline="") as stream: csv_rows = list(csv.DictReader(stream))
    assert len(report["summaries"]) == len(csv_rows) == 98
    policies = [*(f"static_everyready_n{i}" for i in range(15)), *(f"static_report10_n{i}" for i in range(15)), "periodic_L10", "periodic_L50", "causal_confidence", *(f"fixed_report_oracle_n{i}" for i in range(15)), "joint_report_oracle"]
    assert {row["policy"] for row in report["summaries"]} == set(policies)
    by_summary = {(row["head"], row["policy"]): row for row in report["summaries"]}
    for row in csv_rows:
        summary = by_summary[row["head"], row["policy"]]
        for key, value in summary.items():
            if key in {"head", "policy", "family"}: assert row[key] == value
            elif key in {"per_class_f1", "confusion", "class_counts"}: assert ast.literal_eval(row[key]) == value
            elif key == "legal_utility_flag": assert (row[key] == "True") == value
            elif isinstance(value, float): np.testing.assert_allclose(float(row[key]), value, atol=1e-14, rtol=0)
            else: assert int(row[key]) == value
    for head, post in posterior.items():
        q = post.argmax(axis=-1).astype(np.uint8); fixed_errors, joint_error = backward_errors(q, labels, True)
        no_switch, _ = backward_errors(q, labels, False)
        active = np.empty(len(labels), np.uint8); expected_emit = np.ones(len(labels), bool)
        node, age, low, reports = 0, 10, 0, 0
        for t in range(len(labels)):
            active[t] = node
            if age >= 10:
                confidence = float(post[t, node].max()); reports += 1
                low = low + 1 if confidence <= .55 else (0 if confidence >= .80 else low)
                if low >= 3 and reports >= 10: node, age, low, reports = (node + 1) % 15, 0, 0, 0
            age = min(10, age + 1)
        np.testing.assert_array_equal(saved[f"{head}__causal_confidence__active"], active)
        np.testing.assert_array_equal(saved[f"{head}__causal_confidence__emit"], replay(post, active, expected_emit, labels, False)[2])
        for policy in policies:
            prefix = f"{head}__{policy}__"; nodes, requested = saved[prefix + "active"], saved[prefix + "emit"]
            age, ready, emit, output, stale, cost = replay(post, nodes, requested, labels, policy.startswith(("static_", "periodic_")))
            for suffix, actual in (("age", age), ("ready", ready), ("emit", emit), ("prediction", output), ("staleness", stale)):
                np.testing.assert_array_equal(saved[prefix + suffix], actual)
            detail = {**metrics(labels, output), **cost, "classifier_macs": cost["classifier_calls"] * (12 if head == "energy" else 23264)}
            row = by_summary[head, policy]
            for key, value in detail.items():
                if isinstance(value, float): np.testing.assert_allclose(row[key], value, atol=1e-14, rtol=0)
                else: assert row[key] == value
            if policy.startswith("fixed_report_oracle_n"):
                assert detail["errors"] == int(no_switch[int(policy.rsplit("n", 1)[1])])
            if policy == "joint_report_oracle": assert detail["errors"] == joint_error
        best = max((by_summary[head, f"static_everyready_n{i}"] for i in range(15)), key=lambda r: r["macro_f1"])
        report10 = [by_summary[head, f"static_report10_n{i}"] for i in range(15)]
        for policy in policies:
            row = by_summary[head, policy]
            qualifies = row["policy"] in {"periodic_L10", "periodic_L50", "causal_confidence"} and row["macro_f1"] > best["macro_f1"] + .01
            qualifies &= row["accuracy"] >= best["accuracy"] and row["per_class_f1"][1] >= best["per_class_f1"][1]
            dominated = any(other["macro_f1"] >= row["macro_f1"] and other["accuracy"] >= row["accuracy"] and other["per_class_f1"][1] >= row["per_class_f1"][1]
                            and other["frontend_calls"] <= row["frontend_calls"] and other["total_declared_payload_bytes"] <= row["total_declared_payload_bytes"] for other in report10)
            assert row["legal_utility_flag"] == bool(qualifies and not dominated)
        fixed_min = int(no_switch.min())
        assert report["analysis_per_head"][head] == {"min_static_errors": min(by_summary[head, f"static_everyready_n{i}"]["errors"] for i in range(15)),
                                                     "min_fixed_reporting_oracle_errors": fixed_min, "joint_oracle_errors": joint_error,
                                                     "reporting_only_error_gain": min(by_summary[head, f"static_everyready_n{i}"]["errors"] for i in range(15)) - fixed_min,
                                                     "incremental_node_error_gain": fixed_min - joint_error,
                                                     "macro_f1_is_descriptive_not_bound": True}


def test_locata_send_on_class_change_independent_replay() -> None:
    """Replay fixed-node class-change sends from retained frozen full-trace argmaxes."""
    import ast
    import io
    import numpy as np
    import pytest
    import subprocess

    directory = ROOT / "outputs/p1r_spatial/locata_send_on_change_v1"
    report_path, npz_path, csv_path = directory / "analysis.json", directory / "trajectories.npz", directory / "summary.csv"
    if not all(path.is_file() for path in (report_path, npz_path, csv_path)):
        pytest.skip("send-on-change artifacts not retained yet")

    def raw(item):
        path = Path(item["path"]); path = path if path.is_absolute() else ROOT / path
        value = path.read_bytes(); assert len(value) == item["size_bytes"] and hashlib.sha256(value).hexdigest() == item["sha256"]
        return value

    def historic(relative, sha, provenance):
        path = ROOT / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha: return True
        try: value = subprocess.check_output(["git", "show", f"{provenance['head']}:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, KeyError, subprocess.SubprocessError): return False
        return hashlib.sha256(value).hexdigest() == sha

    def common_metrics(y, p):
        conf = np.bincount(3 * y.astype(np.int64) + p.astype(np.int64), minlength=9).reshape(3, 3)
        den = conf.sum(0) + conf.sum(1); f1 = np.divide(2 * np.diag(conf), den, out=np.zeros(3), where=den != 0)
        return {"accuracy": float((y == p).mean()), "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(), "confusion": conf.tolist(),
                "errors": int(np.count_nonzero(y != p)), "class_counts": np.bincount(y, minlength=3).tolist()}

    report = json.loads(report_path.read_bytes())
    assert report["complete"] and report["schema"] == "autorole.locata_send_on_change.v1"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False and report["recording3_opened"] is False and report["model_training"] is False
    assert report["provenance_before"] == report["provenance_after"]
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    entry = ledger["autorole-p1r-locata-send-on-change-v1-20261025"]
    for artifact in entry["artifacts"]: raw(artifact)
    assert entry["raw_result"] == str(report_path.relative_to(ROOT)) and entry["raw_result_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert report["npz_artifact"] == {"path": str(npz_path.absolute()), "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(), "size_bytes": npz_path.stat().st_size}
    assert report["csv_artifact"] == {"path": str(csv_path.absolute()), "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "size_bytes": csv_path.stat().st_size}
    modules = {"runner": "scripts/data/run_locata_send_on_change.py", "paid_runner": "scripts/data/run_locata_paid_k1.py",
               "paid_pilot": "scripts/data/run_locata_activity_pilot.py", "paid_fusion": "scripts/data/analyze_locata_fusion.py",
               "paid_source": "src/autorole/data/locata_audio_source.py", "paid_oracle": "scripts/data/locata_k1_oracle.py"}
    for name, path in modules.items():
        assert report["module_sha256_before"][name] == report["module_sha256_after"][name]
        assert historic(path, report["module_sha256_before"][name], report["provenance_before"])
    parent = report["parent_report"]
    assert parent["sha256"] == "6d7203962e12b0f6daadf8ecdfb39d495a225ace0c92438c52b2d2d48d781787"
    parent_report = json.loads(raw({"path": parent["path"], "sha256": parent["sha256"], "size_bytes": Path(parent["path"]).stat().st_size}))
    manifest_binding = report["input"]
    assert manifest_binding["sha256"] == "05e46fb3e1bfea9f6b8b1835fa50925ba55720a39acd1bcdb3e8375191093803"
    manifest = json.loads(raw({"path": manifest_binding["manifest"], "sha256": manifest_binding["sha256"], "size_bytes": Path(manifest_binding["manifest"]).stat().st_size}))
    assert manifest["complete"] and manifest_binding["chunks"] == manifest["chunks"]
    labels, cuts, post = [], [], {"energy": [], "mlp": []}
    for chunk in manifest_binding["chunks"]:
        with np.load(io.BytesIO(raw(chunk["npz_artifact"])), allow_pickle=False) as source:
            labels.append(source["labels"]); cuts.append(source["cuts"])
            for head in post: post[head].append(source[f"{head}_posterior"])
    labels, cuts = np.concatenate(labels), np.concatenate(cuts); post = {head: np.concatenate(parts) for head, parts in post.items()}
    assert parent_report["complete"] and len(labels) == 2975 and np.array_equal(cuts, 12000 + 960 * np.arange(2975))
    with np.load(npz_path, allow_pickle=False) as source: saved = {key: source[key] for key in source.files}
    assert np.array_equal(saved.pop("cuts"), cuts) and np.array_equal(saved.pop("labels"), labels) and len(saved) == 150
    with csv_path.open(newline="") as stream: rows = list(csv.DictReader(stream))
    assert len(rows) == len(report["summaries"]) == 30
    summary = {(row["head"], int(row["node"])): row for row in report["summaries"]}
    for row in rows:
        detail = summary[row["head"], int(row["node"])]
        for key, value in detail.items():
            if key in {"head", "policy", "family"}: assert row[key] == value
            elif key in {"per_class_f1", "confusion", "class_counts"}: assert ast.literal_eval(row[key]) == value
            elif isinstance(value, bool): assert (row[key] == "True") == value
            elif isinstance(value, float): np.testing.assert_allclose(float(row[key]), value, atol=1e-14, rtol=0)
            else: assert int(row[key]) == value
    parent_static = {(row["head"], int(row["policy"].rsplit("n", 1)[1])): row for row in parent_report["summaries"] if row["policy"].startswith("static_everyready_n")}
    for head, values in post.items():
        q = values.argmax(axis=-1).astype(np.uint8)
        for node in range(15):
            send = np.empty(len(labels), bool); send[0] = True; send[1:] = q[1:, node] != q[:-1, node]
            prediction = q[:, node].copy(); infer = np.ones(len(labels), bool); active = np.full(len(labels), node, np.uint8)
            since = np.empty(len(labels), np.int16); elapsed = 0
            for t, flag in enumerate(send):
                elapsed = 0 if flag else elapsed + 1; since[t] = elapsed
            prefix = f"{head}__n{node}__"
            for name, actual in (("send", send), ("infer", infer), ("prediction", prediction), ("steps_since_payload", since), ("active", active)):
                np.testing.assert_array_equal(saved[prefix + name], actual)
            detail = {**common_metrics(labels, prediction), "sample_values": 12000 + 960 * 2974, "frontend_calls": 2975, "classifier_calls": 2975,
                      "classifier_macs": 2975 * (12 if head == "energy" else 23264), "payload_bytes": int(12 * send.sum() + 4),
                      "send_count": int(send.sum()), "static_descriptor_bytes": 4, "switches": 0, "comparisons": 2974,
                      "local_class_cache_bytes": 1, "reporting_gap_is_not_delay_or_current_confidence": True}
            assert summary[head, node] == {"head": head, "node": node, "policy": "fixed_send_on_class_change", "family": "send_on_change", **detail}
            for key in ("accuracy", "macro_f1", "per_class_f1", "confusion", "errors", "class_counts"):
                assert detail[key] == parent_static[head, node][key]


def test_locata_causal_mean5_independent_replay() -> None:
    """Replay the float64 chronological five-posterior decoder without producer imports."""
    import ast
    import io
    import numpy as np
    import pytest
    directory = ROOT / "outputs/p1r_spatial/locata_causal_mean5_v1"
    result, archive, table = directory / "analysis.json", directory / "trajectories.npz", directory / "summary.csv"
    if not all(path.is_file() for path in (result, archive, table)): pytest.skip("causal mean5 artifacts not retained yet")
    def load(item):
        path = Path(item["path"]); path = path if path.is_absolute() else ROOT / path; raw = path.read_bytes()
        assert len(raw) == item["size_bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"]; return raw
    def historic(relative, sha):
        path=ROOT/relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==sha: return True
        import subprocess
        try: raw=subprocess.check_output(["git","show",f"{report['provenance_before']['head']}:{relative}"],cwd=ROOT,stderr=subprocess.DEVNULL,timeout=5)
        except (OSError,KeyError,subprocess.SubprocessError): return False
        return hashlib.sha256(raw).hexdigest()==sha
    def quality(y, p):
        conf=np.bincount(3*y.astype(np.int64)+p.astype(np.int64),minlength=9).reshape(3,3); den=conf.sum(0)+conf.sum(1); f=np.divide(2*np.diag(conf),den,out=np.zeros(3),where=den!=0)
        return {"accuracy":float((y==p).mean()),"macro_f1":float(f.mean()),"per_class_f1":f.tolist(),"confusion":conf.tolist(),"errors":int(np.count_nonzero(y!=p)),"class_counts":np.bincount(y,minlength=3).tolist()}
    report=json.loads(result.read_bytes()); assert report["complete"] and report["schema"]=="autorole.locata_causal_temporal.v1" and report["decoder"]=="causal_mean5"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False and report["recording3_opened"] is False and report["model_training"] is False and report["provenance_before"]==report["provenance_after"]
    ledger={row["id"]:row for row in (json.loads(line) for line in (ROOT/"EXPERIMENT_INDEX.jsonl").read_text().splitlines())}; entry=ledger["autorole-p1r-locata-causal-mean5-v1-20261025"]
    for item in entry["artifacts"]: load(item)
    assert entry["raw_result"]==str(result.relative_to(ROOT)) and entry["raw_result_sha256"]==hashlib.sha256(result.read_bytes()).hexdigest()
    assert report["npz_artifact"]=={"path":str(archive.absolute()),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"size_bytes":archive.stat().st_size}
    assert report["csv_artifact"]=={"path":str(table.absolute()),"sha256":hashlib.sha256(table.read_bytes()).hexdigest(),"size_bytes":table.stat().st_size}
    modules={"runner":"scripts/data/run_locata_send_on_change.py","paid_runner":"scripts/data/run_locata_paid_k1.py","paid_pilot":"scripts/data/run_locata_activity_pilot.py","paid_fusion":"scripts/data/analyze_locata_fusion.py","paid_source":"src/autorole/data/locata_audio_source.py","paid_oracle":"scripts/data/locata_k1_oracle.py"}
    for name,path in modules.items(): assert report["module_sha256_before"][name]==report["module_sha256_after"][name] and historic(path,report["module_sha256_before"][name])
    assert report["baseline_report"]["sha256"] == "b747b450a3291b20ea2d3cc3fda68dee926e7d7d3d5ece16014201cd17f8a085"
    assert report["parent_report"]["sha256"] == "6d7203962e12b0f6daadf8ecdfb39d495a225ace0c92438c52b2d2d48d781787"
    baseline=json.loads(load(report["baseline_report"])); parent=json.loads(load(report["parent_report"]))
    assert baseline["complete"] and parent["complete"] and report["input"]["sha256"]=="05e46fb3e1bfea9f6b8b1835fa50925ba55720a39acd1bcdb3e8375191093803"
    manifest=json.loads(load({"path":report["input"]["manifest"],"sha256":report["input"]["sha256"],"size_bytes":Path(report["input"]["manifest"]).stat().st_size})); assert manifest["complete"] and report["input"]["chunks"]==manifest["chunks"]
    labels=[]; posts={"energy":[],"mlp":[]}
    for chunk in report["input"]["chunks"]:
        with np.load(io.BytesIO(load(chunk["npz_artifact"])),allow_pickle=False) as z:
            labels.append(z["labels"])
            for head in posts: posts[head].append(z[f"{head}_posterior"])
    labels=np.concatenate(labels); posts={h:np.concatenate(v) for h,v in posts.items()}; assert len(labels)==2975
    with np.load(archive,allow_pickle=False) as z: saved={k:z[k] for k in z.files}
    assert np.array_equal(saved.pop("labels"),labels) and np.array_equal(saved.pop("cuts"),12000+960*np.arange(2975)); assert len(saved)==180
    with table.open(newline="") as f: csvrows=list(csv.DictReader(f))
    with table.open(newline="") as f: header=next(csv.reader(f))
    summaries={(r["head"],int(r["node"])):r for r in report["summaries"]}; assert len(summaries)==len(csvrows)==30 and all(r["policy"]=="fixed_causal_mean5_send_on_change" and r["family"]=="causal_temporal_mean5" for r in report["summaries"])
    rawrows={(r["head"],int(r["node"])):r for r in baseline["summaries"]}
    parentstatic={(r["head"],int(r["policy"].rsplit("n",1)[1])):r for r in parent["summaries"] if r["policy"].startswith("static_everyready_n")}
    for head,post in posts.items():
        for node in range(15):
            decoded=np.empty((len(labels),3),np.float32)
            for t in range(len(labels)): decoded[t]=(post[max(0,t-4):t+1,node].astype(np.float64).sum(axis=0)/min(5,t+1)).astype(np.float32)
            pred=decoded.argmax(1).astype(np.uint8); send=np.r_[True,pred[1:]!=pred[:-1]]; gap=np.empty(len(labels),np.int16); n=0
            for t,flag in enumerate(send): n=0 if flag else n+1; gap[t]=n
            prefix=f"{head}__n{node}__"
            for suffix,value in (("decoded_posterior",decoded),("prediction",pred),("send",send),("steps_since_payload",gap),("infer",np.ones(len(labels),bool)),("active",np.full(len(labels),node,np.uint8))): np.testing.assert_array_equal(saved[prefix+suffix],value)
            cost={"sample_values":2867040,"frontend_calls":2975,"classifier_calls":2975,"classifier_macs":2975*(12 if head=="energy" else 23264),"payload_bytes":int(12*send.sum()+4),"send_count":int(send.sum()),"static_descriptor_bytes":4,"switches":0,"comparisons":2974,"local_class_cache_bytes":1,"scalar_adds":35670,"divisions":8925,"buffer_writes":8925,"persistent_decoder_state_bytes":66,"temporary_decoder_scratch_bytes":36,"reporting_gap_is_not_delay_or_current_confidence":True}
            row=summaries[head,node]; assert {k:row[k] for k in quality(labels,pred)|cost}==quality(labels,pred)|cost
            assert row["raw_macro_f1"]==rawrows[head,node]["macro_f1"] and row["raw_payload_bytes"]==rawrows[head,node]["payload_bytes"] and row["payload_delta_bytes"]==cost["payload_bytes"]-row["raw_payload_bytes"]
            assert row["raw_accuracy"]==rawrows[head,node]["accuracy"] and row["raw_class1_f1"]==rawrows[head,node]["per_class_f1"][1]
            np.testing.assert_allclose([row["delta_macro_f1"],row["delta_accuracy"],row["delta_class1_f1"]],[row["macro_f1"]-row["raw_macro_f1"],row["accuracy"]-row["raw_accuracy"],row["per_class_f1"][1]-row["raw_class1_f1"]],atol=1e-14,rtol=0)
            for key in ("accuracy","macro_f1","per_class_f1","confusion","errors","class_counts"): assert parentstatic[head,node][key] == rawrows[head,node][key]
    for line in csvrows:
        row=summaries[line["head"],int(line["node"])]
        for key,value in row.items():
            if key in {"head","policy","family"}: assert line[key]==value
            elif key in {"per_class_f1","confusion","class_counts"}: assert ast.literal_eval(line[key])==value
            elif isinstance(value,bool): assert (line[key]=="True")==value
            elif isinstance(value,float): np.testing.assert_allclose(float(line[key]),value,atol=1e-14,rtol=0)
            else: assert int(line[key])==value
    assert len(set(header))==len(header)
    expected_gate={"any_row":False,"per_head":{},"f1_only_descriptive":True}
    for head in ("energy","mlp"):
        choices=[(parentstatic[head,n],n) for n in range(15)]; best,node=max(choices,key=lambda item:(item[0]["macro_f1"],item[0]["accuracy"],-item[1]))
        eligible=[f"n{r['node']}" for r in report["summaries"] if r["head"]==head and r["macro_f1"]>best["macro_f1"]+.01 and r["accuracy"]>=best["accuracy"] and r["per_class_f1"][1]>=best["per_class_f1"][1] and r["payload_bytes"]<=r["raw_payload_bytes"]]
        expected_gate["per_head"][head]={"best_static_node":node,"best_static_macro_f1":best["macro_f1"],"eligible_rows":eligible}; expected_gate["any_row"]|=bool(eligible)
    assert report["global_gate"]==expected_gate


def test_locata_reliability_forecast_independent_replay() -> None:
    """Rebuild the purged OOF forecast screen without importing its producer/core."""
    import ast
    import io
    import subprocess
    import numpy as np
    import pytest

    directory = ROOT / "outputs/p1r_spatial/locata_reliability_forecast_v1"
    report_path, npz_path, csv_path = directory / "analysis.json", directory / "predictions.npz", directory / "summary.csv"
    if not all(path.is_file() for path in (report_path, npz_path, csv_path)):
        pytest.skip("reliability-forecast artifacts not retained yet")

    def bound(item):
        path = Path(item["path"]); path = path if path.is_absolute() else ROOT / path
        value = path.read_bytes()
        assert len(value) == item["size_bytes"] and hashlib.sha256(value).hexdigest() == item["sha256"]
        return value

    def historic(relative, sha, provenance):
        path = ROOT / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return True
        try:
            value = subprocess.check_output(["git", "show", f"{provenance['head']}:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, KeyError, subprocess.SubprocessError):
            return False
        return hashlib.sha256(value).hexdigest() == sha

    def current_features(p, node, centers):
        x = p[centers, node, :2].astype(np.float64); a, b = x[:, 0], x[:, 1]
        aa, ab, bb = a*a, a*b, b*b
        return np.column_stack((a, b, aa, ab, bb, aa*a, aa*b, ab*b, bb*b))

    def history_features(p, node, centers):
        value = np.empty((len(centers), 9), np.float64)
        for row, t in enumerate(centers):
            local = p[t-4:t+1, node, :2].astype(np.float64)
            mean = local.mean(axis=0); centered = local - mean; variance = (centered*centered).mean(axis=0)
            delta = local[-1] - local[0]
            value[row] = (local[-1, 0], local[-1, 1], mean[0], mean[1], variance[0], variance[1],
                          (centered[:, 0]*centered[:, 1]).mean(), delta[0], delta[1])
        return value

    def ridge(x, y):
        """Independent normal-equation solve after the prescribed X-only df bisection."""
        mu = x.mean(axis=0); scale = x.std(axis=0); scale[scale <= 1e-12] = 1.
        z = (x-mu)/scale; intercept = float(y.mean()); yc = y-intercept
        gram = z.T @ z / len(z); eigenvalues = np.linalg.eigvalsh(gram)
        largest = float(eigenvalues[-1]); rank = int(np.count_nonzero(eigenvalues > 1e-12*largest))
        low, high = 0., max(1., 9.*largest)
        for _ in range(80):
            middle = (low+high)/2
            if float(np.sum(eigenvalues/(eigenvalues+middle))) > 4.:
                low = middle
            else:
                high = middle
        alpha = (low+high)/2
        weights = np.linalg.solve(gram + alpha*np.eye(9), z.T @ yc / len(z))
        slopes = float(np.sum(eigenvalues/(eigenvalues+alpha)))
        gradient = z.T @ (z @ weights-yc)/len(z) + alpha*weights
        raw = z @ weights + intercept
        return {"mu": mu, "scale": scale, "weights": weights, "intercept": intercept,
                "alpha": alpha, "eigenvalues": eigenvalues, "defined_rank": rank,
                "effective_df": 1.+slopes, "slopes_df": slopes, "coeff_count": 10,
                "objective": "mse_plus_alpha_l2_slopes",
                "objective_value": float(np.mean((raw-y)**2)+alpha*(weights@weights)),
                "normal_equation_residual_gradInf": float(np.abs(gradient).max())}

    def forecast_metrics(y, raw, prediction):
        bins = np.minimum((prediction.ravel()*10).astype(int), 9); y, raw, prediction = y.ravel(), raw.ravel(), prediction.ravel()
        calibration = []
        for index in range(10):
            select = bins == index
            calibration.append({"count": int(select.sum()),
                                "mean_prediction": float(prediction[select].mean()) if select.any() else None,
                                "mean_future_error": float(y[select].mean()) if select.any() else None})
        return {"mse": float(np.mean((prediction-y)**2)), "mae": float(np.mean(np.abs(prediction-y))),
                "mean_bias": float(np.mean(prediction-y)), "clipfraction": float(np.mean(raw != prediction)),
                "calibration": calibration,
                "weighted_abs_bin_bias": float(sum(row["count"]*abs(row["mean_prediction"]-row["mean_future_error"])
                                                   for row in calibration if row["count"])/len(y))}

    report = json.loads(report_path.read_bytes())
    assert report["complete"] and report["schema"] == "autorole.locata_reliability_forecast.v1"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False and report["recording3_opened"] is False
    assert report["forecast_training"] is True and report["frozen_base_training"] is False and report["actor_training"] is False
    assert report["provenance_before"] == report["provenance_after"]
    modules = {"runner": "scripts/data/run_locata_reliability_forecast.py", "forecast": "scripts/data/locata_reliability_forecast.py",
               "paid_runner": "scripts/data/run_locata_paid_k1.py", "paid_pilot": "scripts/data/run_locata_activity_pilot.py",
               "paid_fusion": "scripts/data/analyze_locata_fusion.py", "paid_source": "src/autorole/data/locata_audio_source.py",
               "paid_oracle": "scripts/data/locata_k1_oracle.py"}
    for name, path in modules.items():
        assert report["module_sha256_before"][name] == report["module_sha256_after"][name]
        assert historic(path, report["module_sha256_before"][name], report["provenance_before"])
    ledger = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines())}
    entry = ledger["autorole-p1r-locata-reliability-forecast-v1-20261025"]
    for artifact in entry["artifacts"]: bound(artifact)
    assert entry["raw_result"] == str(report_path.relative_to(ROOT)) and entry["raw_result_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert report["npz_artifact"] == {"path": str(npz_path.absolute()), "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(), "size_bytes": npz_path.stat().st_size}
    assert report["csv_artifact"] == {"path": str(csv_path.absolute()), "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "size_bytes": csv_path.stat().st_size}

    input_binding = report["input"]
    manifest_path = Path(input_binding["manifest"]); manifest_path = manifest_path if manifest_path.is_absolute() else ROOT / manifest_path
    manifest_raw = manifest_path.read_bytes()
    assert input_binding["sha256"] == "05e46fb3e1bfea9f6b8b1835fa50925ba55720a39acd1bcdb3e8375191093803"
    assert hashlib.sha256(manifest_raw).hexdigest() == input_binding["sha256"]
    manifest = json.loads(manifest_raw); assert manifest["complete"] and input_binding["chunks"] == manifest["chunks"]
    labels, cuts, posterior, predictions = [], [], {"energy": [], "mlp": []}, {"energy": [], "mlp": []}
    first_trace = None
    for chunk_index, chunk in enumerate(input_binding["chunks"]):
        assert chunk["start_index"] == sum(len(value) for value in labels)
        trace_report = json.loads(bound(chunk["report"]))
        assert trace_report["complete"] and trace_report["npz_artifact"] == chunk["npz_artifact"]
        assert trace_report["source_pcm_opened"] is True and trace_report["recording2_opened"] is False and trace_report["recording3_opened"] is False and trace_report["model_training"] is False
        if first_trace is None:
            first_trace = trace_report
        else:
            assert trace_report["input"] == first_trace["input"]
            assert trace_report["source_verification"] == first_trace["source_verification"]
            assert trace_report["model_bindings"] == first_trace["model_bindings"]
            assert trace_report["semantic_bindings"] == first_trace["semantic_bindings"]
            assert trace_report["previous_binding"]["sha256"] == input_binding["chunks"][chunk_index-1]["report"]["sha256"]
            assert trace_report["previous_binding"]["npz_artifact"] == input_binding["chunks"][chunk_index-1]["npz_artifact"]
        with np.load(io.BytesIO(bound(chunk["npz_artifact"])), allow_pickle=False) as source:
            labels.append(source["labels"]); cuts.append(source["cuts"])
            for head in posterior:
                posterior[head].append(source[f"{head}_posterior"])
                predictions[head].append(source[f"{head}_predictions"])
    labels, cuts = np.concatenate(labels), np.concatenate(cuts)
    posterior = {head: np.concatenate(value) for head, value in posterior.items()}
    predictions = {head: np.concatenate(value) for head, value in predictions.items()}
    assert input_binding["identity"] == {key: first_trace[key] for key in ("input", "source_verification", "model_bindings", "semantic_bindings")}
    assert labels.shape == (2975,) and labels.dtype == np.uint8 and np.array_equal(cuts, 12000+960*np.arange(2975))
    for head in posterior:
        assert posterior[head].shape == (2975, 15, 3) and posterior[head].dtype == np.float32
        assert predictions[head].shape == (2975, 15) and predictions[head].dtype == np.uint8
        np.testing.assert_array_equal(predictions[head], posterior[head].argmax(axis=-1).astype(np.uint8))

    centers = np.arange(4, 2965, dtype=np.int64); fold_parts = np.array_split(centers, 4)
    held_masks = np.stack([np.isin(centers, part) for part in fold_parts])
    train_masks, expected_folds = [], []
    for held in fold_parts:
        held_start, held_end = 12000+960*int(held[0])-13439, 12000+960*int(held[-1])+9600
        starts, ends = 12000+960*centers-13439, 12000+960*centers+9600
        allowed = (ends < held_start) | (starts > held_end)
        assert np.all((ends[allowed] < held_start) | (starts[allowed] > held_end))
        train_masks.append(allowed)
        expected_folds.append({"index": len(expected_folds), "held_center_bounds": [int(held[0]), int(held[-1])],
                               "held_support": [int(held_start), int(held_end)], "train_centers": int(allowed.sum()),
                               "held_centers": int(len(held)), "purged_centers": int((~allowed & ~np.isin(centers, held)).sum())})
    train_masks = np.stack(train_masks); fold_id = held_masks.argmax(axis=0).astype(np.int8)
    assert np.all(held_masks.sum(axis=0) == 1) and np.all(train_masks.sum(axis=0) <= 3)
    assert not np.any(train_masks & held_masks)
    assert report["folds"] == expected_folds
    with np.load(npz_path, allow_pickle=False) as archive: saved = {key: archive[key] for key in archive.files}
    assert len(saved) == 24
    for name, value, dtype in (("centers", centers, np.int64), ("cuts", cuts[centers], np.int64), ("labels", labels, np.uint8),
                               ("fold_id", fold_id, np.int8), ("train_masks", train_masks, bool), ("held_masks", held_masks, bool)):
        actual = saved.pop(name)
        assert actual.shape == value.shape and actual.dtype == dtype
        np.testing.assert_array_equal(actual, value)
    expected_summaries, expected_gates = [], {}
    for head in ("energy", "mlp"):
        q, p = predictions[head], posterior[head]
        target = np.empty((len(centers), 15), np.float64)
        for index, center in enumerate(centers):
            target[index] = (q[center+1:center+11] != labels[center+1:center+11, None]).mean(axis=0)
        actual_target = saved.pop(f"{head}__target")
        assert actual_target.shape == (2961, 15) and actual_target.dtype == np.float64
        np.testing.assert_array_equal(actual_target, target)
        features = {"current_poly": np.stack([current_features(p, node, centers) for node in range(15)], axis=1),
                    "history": np.stack([history_features(p, node, centers) for node in range(15)], axis=1)}
        raw_all = {arm: np.full(target.shape, np.nan) for arm in ("prior", "confidence", "current_poly", "history")}
        pred_all = {arm: np.full(target.shape, np.nan) for arm in raw_all}
        for fold in range(4):
            train, held = train_masks[fold], held_masks[fold]
            raw_all["prior"][held] = target[train].mean(); pred_all["prior"][held] = raw_all["prior"][held]
            raw_all["confidence"][held] = 1.-p[centers[held]].astype(np.float64).max(axis=-1); pred_all["confidence"][held] = raw_all["confidence"][held]
            for arm in ("current_poly", "history"):
                model = ridge(features[arm][train].reshape(-1, 9), target[train].ravel())
                stored = next(item for item in report["models"] if item["head"] == head and item["arm"] == arm and item["fold"] == fold)
                assert stored["train_observations"] == int(target[train].size)
                actual = stored["model"]
                for key in ("mu", "scale", "weights", "eigenvalues"):
                    np.testing.assert_allclose(np.asarray(actual[key]), model[key], atol=2e-10, rtol=2e-10)
                for key in ("intercept", "alpha", "effective_df", "slopes_df", "objective_value", "normal_equation_residual_gradInf"):
                    np.testing.assert_allclose(actual[key], model[key], atol=2e-10, rtol=2e-10)
                for key in ("defined_rank", "coeff_count", "objective"): assert actual[key] == model[key]
                values = ((features[arm][held].reshape(-1, 9)-model["mu"])/model["scale"]) @ model["weights"] + model["intercept"]
                raw_all[arm][held] = values.reshape(-1, 15); pred_all[arm][held] = np.clip(raw_all[arm][held], 0, 1)
            for arm in raw_all:
                expected_summaries.append({"head": head, "arm": arm, "fold": fold, "observations": int(target[held].size), **forecast_metrics(target[held], raw_all[arm][held], pred_all[arm][held])})
        for arm in raw_all:
            actual_raw, actual_prediction = saved.pop(f"{head}__{arm}__raw"), saved.pop(f"{head}__{arm}__prediction")
            assert actual_raw.shape == actual_prediction.shape == (2961, 15) and actual_raw.dtype == actual_prediction.dtype == np.float64
            np.testing.assert_allclose(actual_raw, raw_all[arm], atol=2e-12, rtol=0)
            np.testing.assert_allclose(actual_prediction, pred_all[arm], atol=2e-12, rtol=0)
            expected_summaries.append({"head": head, "arm": arm, "fold": "pooled", "observations": int(target.size), **forecast_metrics(target, raw_all[arm], pred_all[arm])})
        pooled = {row["arm"]: row for row in expected_summaries if row["head"] == head and row["fold"] == "pooled"}
        fold_mse = lambda arm: [row["mse"] for row in expected_summaries if row["head"] == head and row["arm"] == arm and row["fold"] != "pooled"]
        expected_gates[head] = bool(pooled["history"]["mse"] <= .95*min(pooled["prior"]["mse"], pooled["confidence"]["mse"], pooled["current_poly"]["mse"])
                                    and pooled["history"]["mae"] <= pooled["current_poly"]["mae"]
                                    and sum(a < b for a, b in zip(fold_mse("history"), fold_mse("current_poly"))) >= 3)
    assert not saved
    assert len(report["models"]) == 16 and len(report["summaries"]) == len(expected_summaries) == 40
    for actual, expected in zip(report["summaries"], expected_summaries):
        assert actual["head"] == expected["head"] and actual["arm"] == expected["arm"] and actual["fold"] == expected["fold"] and actual["observations"] == expected["observations"]
        for key in ("mse", "mae", "mean_bias", "clipfraction", "weighted_abs_bin_bias"):
            np.testing.assert_allclose(actual[key], expected[key], atol=2e-12, rtol=0)
        for observed, replayed in zip(actual["calibration"], expected["calibration"]):
            assert observed["count"] == replayed["count"]
            for key in ("mean_prediction", "mean_future_error"):
                if replayed[key] is None:
                    assert observed[key] is None
                else:
                    np.testing.assert_allclose(observed[key], replayed[key], atol=2e-12, rtol=0)
    assert report["gates"] == expected_gates and report["primary_mlp_gate"] is expected_gates["mlp"]
    contract = report["forecast_contract"]
    assert contract["past_steps"] == 5 and contract["future_steps"] == 10 and contract["preclip_smoother_df"] == 5 and contract["coeff_count"] == 10
    assert contract["future_teacher_offline_only"] is True and contract["base_models_are_infit_R1_not_fully_outoffit"] is True
    assert contract["blocked_not_rolling_origin"] is True and contract["no_inactive_quality_or_handover_benefit_inferred"] is True
    assert contract["different_nonnested_feature_families"] is True and contract["capacity_match_does_not_identify_temporal_information_causally"] is True
    assert contract["all_nodes_share_time_folds"] is True and contract["history_acoustic_support_ms"] == 280 and contract["target_horizon_ms"] == 200
    assert report["accounting"] == {"sample_values_per_reference_node": 2867040, "frontend_and_classifier_calls_per_reference_node": 2975,
        "forecast_calls_per_node": 2961, "classifier_macs_per_node": {"energy": 35700, "mlp": 69210400},
        "current_feature_multiplications_per_forecast": 7, "history_feature_ops_per_forecast": {"additions": 20, "subtractions": 12, "multiplications": 15, "divisions": 5},
        "ridge_ops_per_forecast": {"normalization_subtractions": 9, "normalization_divisions": 9, "dot_macs": 9, "clip_comparisons": 2},
        "logical_model_parameter_bytes_float64": 224, "logical_history_ring_state_bytes": 45, "history_ring_float32_writes_per_reference_node": 5950,
        "counts_are_component_proxies_not_python_rss_or_measured_mcu_cost": True, "all15_reference_inputs_not_free_actor_observations": True, "no_actor_or_new_transmission_tested": True}
    with csv_path.open(newline="") as stream: rows = list(csv.DictReader(stream))
    with csv_path.open(newline="") as stream: header = next(csv.reader(stream))
    assert len(rows) == 40 and len(set(header)) == len(header)
    lookup = {(row["head"], row["arm"], str(row["fold"])): row for row in report["summaries"]}
    for row in rows:
        actual = lookup[row["head"], row["arm"], row["fold"]]
        for key, value in actual.items():
            if key in {"head", "arm", "fold"}: assert row[key] == str(value)
            elif key == "calibration": assert json.loads(row[key]) == value
            elif isinstance(value, int): assert int(row[key]) == value
            else: np.testing.assert_allclose(float(row[key]), value, atol=2e-12, rtol=0)
