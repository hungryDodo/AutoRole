from pathlib import Path
import importlib.util
import json
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/data"))
spec = importlib.util.spec_from_file_location("fit_extension", ROOT / "scripts/data/collect_dipco_fit_extension.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


def test_wrong_tail_range_identity_is_rejected(tmp_path, monkeypatch):
    body = tmp_path / "pcm.bin"; body.write_bytes(b"x")
    monkeypatch.setattr(runner.signal.headers.metadata, "sha", lambda value: "body")
    request = {"url": "url", "complete": True, "status": 206, "range": "bytes=0-1", "content_range": "bytes 0-1/9", "content_length": "1", "size_bytes": 1, "sha256": "body"}
    monkeypatch.setattr(runner.signal, "source_url", lambda cfg, node: "url")
    with pytest.raises(ValueError, match="tail byte range"):
        runner._request_identity({}, "U01", {"path": "audio/dev/S02_U01.CH1.wav", "size_bytes": 57_618_044}, request, body)


def test_last_cached_node_failure_precedes_pcm_decode(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'BASE',tmp_path)
    monkeypatch.setattr(runner.signal,'source_url',lambda cfg,node:'frozen/'+node)
    entry=lambda node:{'path':f'audio/dev/S02_{node}.CH1.wav','size_bytes':57618044}
    monkeypatch.setattr(runner.signal.headers,'load',lambda node:(None,entry(node),None,None))
    prov={'commit':'frozen'}
    for node in runner.NODES:
        folder=tmp_path/node;folder.mkdir();body=folder/'pcm.bin'
        with body.open('wb') as f:f.truncate(runner.BODY_BYTES)
        request={'url':'frozen/'+node,'complete':True,'status':206,'range':f'bytes={runner.FIRST}-{runner.LAST}',
                 'content_range':f'bytes {runner.FIRST}-{runner.LAST}/57618044','content_length':str(runner.BODY_BYTES),
                 'size_bytes':runner.BODY_BYTES,'sha256':runner.signal.headers.metadata.sha(body.read_bytes())}
        (folder/'request.json').write_text(json.dumps(request))
        record={'complete':True,'stage':node,'provenance':prov,'entry':entry(node),'request':request,'input_bindings':[],
                'artifacts':[runner.file_evidence(p) for p in (body,folder/'request.json')]}
        (folder/'result.json').write_text(json.dumps(record))
    with (tmp_path/'U03/pcm.bin').open('r+b') as f:f.write(b'changed')
    monkeypatch.setattr(runner.np, "fromfile", lambda *args, **kwargs: pytest.fail("PCM decoded before complete authentication"))
    with pytest.raises(ValueError, match="stage artifact digest"):
        runner.audit({},prov,[],tmp_path/'audit',{"source_exposure": {}})
