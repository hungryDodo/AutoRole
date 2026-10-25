"""PIR-only fixed-clock observations and private provider-onset targets."""
from __future__ import annotations

import re
import numpy as np

PIR_IDS=tuple(f'M{i:03d}' for i in range(1,32))
CLASS=re.compile(rb'[A-Za-z][A-Za-z0-9_-]{0,63}')


def prepare_fit(raw:bytes,dates:list[str],ids=PIR_IDS,bin_seconds=60):
    """The caller authenticates raw bytes; date-gate precedes suffix interpretation.

    Actor arrays are fixed-size PIR-only count grids. Source pseudo rows cannot
    affect ticks, count histories, observed/unobserved status or resets. Targets
    are a separate evaluator object and never determine actor availability.
    """
    if not isinstance(raw,bytes) or len(raw)>64<<20:raise ValueError('bounded authenticated bytes required')
    if not dates or len(set(dates))!=len(dates) or len(set(ids))!=len(ids):raise ValueError('unique dates/IDs')
    positions={name.encode('ascii'):j for j,name in enumerate(ids)}
    days={day.encode('ascii'):i for i,day in enumerate(dates)}
    if bin_seconds not in (10,60):raise ValueError('supported fixed interval')
    per_day=86400//bin_seconds
    n=len(dates)*per_day;on=np.zeros((n,len(ids)),np.int32);off=np.zeros_like(on);counts=np.zeros_like(on)
    onsets={};rows=pir_rows=begin_markers=end_markers=bad_pir=bad_annotation=0
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith(b'#'):continue
        fields=line.split(maxsplit=3)
        if not fields or fields[0] not in days:continue
        if len(line)>8192 or len(fields)!=4:raise ValueError('fit source row schema')
        # Only already-authorized fit time metadata is interpreted.
        hour,minute,second=int(fields[1][:2]),int(fields[1][3:5]),int(fields[1][6:8])
        if not (0<=hour<24 and 0<=minute<60 and 0<=second<60):raise ValueError('source time domain')
        t=days[fields[0]]*per_day+(hour*3600+minute*60+second)//bin_seconds
        rows+=1;sid=fields[2];tail=fields[3].split()
        if not tail:raise ValueError('source message required')
        # Filter before any actor message interpretation, including pseudo rows.
        if sid in positions:
            j=positions[sid];counts[t,j]+=1;pir_rows+=1
            if tail[0]==b'ON':on[t,j]+=1
            elif tail[0]==b'OFF':off[t,j]+=1
            else:bad_pir+=1
        # This branch is evaluator-only; the non-PIR message remains opaque.
        if len(tail)==1:continue
        if tail[-1] not in (b'begin',b'end') or len(tail) not in (2,3) or not CLASS.fullmatch(tail[-2]):
            bad_annotation+=1;continue
        if len(tail)==2 and sid not in (b'ENTERHOME',b'LEAVEHOME'):
            bad_annotation+=1;continue
        name=tail[-2].decode('ascii')
        if tail[-1]==b'begin':
            begin_markers+=1;onsets.setdefault(t,set()).add(name)
        else:end_markers+=1
    valid_names=sorted({next(iter(names)) for names in onsets.values() if len(names)==1})
    if len(valid_names)>32:raise ValueError('fit class-count resource cap')
    vocabulary={name:i for i,name in enumerate(valid_names)}
    target=np.full(n,-1,np.int16);ambiguous=0
    for tick,names in onsets.items():
        if len(names)==1:target[tick]=vocabulary[next(iter(names))]
        else:ambiguous+=1
    scored=target>=0
    label_counts={name:int((target==j).sum()) for name,j in vocabulary.items()}
    return {'on_counts':on,'off_counts':off,'raw_counts':counts,'target_ids':target,'scored_mask':scored,
            'vocabulary':valid_names,'source_rows_on_fit_dates':rows,'PIR_record_events':pir_rows,
            'begin_markers':begin_markers,'end_markers':end_markers,'ambiguous_onset_intervals':ambiguous,
            'repeated_sameclass_BEGINs_in_interval':begin_markers-sum(len(names) for names in onsets.values()),
            'unsupported_PIR_messages':bad_pir,'unsupported_annotation_suffixes':bad_annotation,
            'scored_onset_intervals':int(scored.sum()),'class_counts':label_counts,
            'executed_fit_intervals':n,'bin_seconds':bin_seconds,'common_offline_fit_report_events':n*len(ids),
            'workload_eligible':len(valid_names)>=2 and int(scored.sum())>=100 and bad_pir==0 and bad_annotation==0,
            'actor_clock_derived_from_source_rows':False,'pseudo_events_in_actor_inputs':False}
