"""Replay model-return ownership against already validated calls and actions.

This validates a source execution record, not native source authenticity or
ownership of packets, predictions, arbitrary input aliases or total host RAM.
"""
from copy import deepcopy


SCOPE = 'explicit weakref-observed NumPy model return arrays only'
EXCLUDES = ('packets, predictions, raw inputs, gate copied features/contexts, cache copies, '
            'constructors, validation, Python/NumPy internals, allocator and physical RAM')


def _same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(_same(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def validate_caller_returns(record, raw, kernel, schedule, frames):
    """Reconstruct every expected weak allocation/release and call boundary."""
    events, live = [], []
    calls = kernel['calls']
    at = 0

    def event(**fields):
        events.append(dict(ordinal=len(events), **fields))

    def checkpoint(name, **fields):
        event(event='checkpoint', checkpoint=name, **fields,
              live_token_ids=list(live), live_bytes=40*len(live))

    def infer(kind, tick, node):
        nonlocal at
        if at >= len(calls) or schedule[at] != dict(tick=tick, node=node, kind=kind):
            raise ValueError('caller return call schedule differs')
        if live:
            raise ValueError('caller return expected stale-free C entry')
        checkpoint('before_kernel', kind=kind, node=node, call_ordinal=at)
        call = calls[at]
        identity = dict(token=f'{kind}:{node}:{at}', kind=kind, node=node, call_ordinal=at,
                        output_sha256=call['output_sha256'], bytes=40, shape=[10], dtype='int32')
        live.append(identity['token'])
        event(event='allocation', **identity)
        at += 1
        return identity

    def release(identity):
        if live != [identity['token']]:
            raise ValueError('caller return alias or release order differs')
        live.remove(identity['token'])
        event(event='release', **{k: v for k, v in identity.items() if k not in {'shape', 'dtype'}})

    gate_mode = raw['mode'] in {'LOCAL_EXIT', 'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'}
    fused_ticks = ({20} if raw['mode'] == 'PRESTIMULUS_FULL' else {21}
                   if raw['mode'] in {'CONTEXT_ONLY', 'CONTEXT_ONLY_FULL'} else set(range(21, 81)))
    for frame in frames:
        tick = frame['tick']
        for node, action in enumerate(frame['actions']):
            if not action['active']:
                continue
            selected = infer('affine', tick, node) if action['cheap'] else None
            if gate_mode:
                checkpoint('gate_input', tick=tick, node=node)
            if action['full']:
                if selected is not None:
                    release(selected)
                selected = infer('mlp', tick, node)
            # A cache hit constructs a separate cache copy, not a model return.
            if raw['mode'] == 'LOCAL_CACHE' and not action['full']:
                release(selected)
                continue
            checkpoint('score_encode', tick=tick, node=node)
            release(selected)
            checkpoint('receiver_ingest', tick=tick, node=node)
        if tick in fused_ticks:
            checkpoint('receiver_fuse', tick=tick)
    if at != len(calls) or live:
        raise ValueError('caller return inventory is incomplete')
    expected = dict(schema='autorole.gas-caller-returns.v1', mode=raw['mode'],
                    input_feature_sha256=raw['input_feature_sha256'], events=events,
                    totals=dict(allocation_count=at, release_count=at,
                                checkpoint_count=sum(e['event'] == 'checkpoint' for e in events),
                                peak_live_bytes=40 if at else 0, expected_peak_live_bytes=40,
                                end_live_bytes=0, end_live_token_ids=[]), scope=SCOPE, excludes=EXCLUDES)
    if not _same(record, expected):
        raise ValueError('caller return weak lifetime/hash/boundary record does not replay')
    return deepcopy(record), dict(model_return_count=at, weak_observed_model_return_peak_bytes=40 if at else 0,
                                 end_live_model_return_bytes=0, additional_payload_traffic_bytes=0,
                                 scope='model return writes already belong to kernel bridge; no total caller or physical RAM claim')
