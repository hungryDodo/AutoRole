#!/usr/bin/env python3
"""Local-score predictability screen; window choices are not a joint policy."""
from run_indoor_reporter_exchange import collect, schedules, load_timing, ROOT
from run_indoor_local_window_opportunity import main as run

CONFIG=ROOT/'configs/tasks/indoor_local_pair_prediction.yaml'


def sample_steps(steps,cfg):
    return list(range(cfg['sample_first'],steps-cfg['horizon']+1,cfg['sample_stride']))


def load_config():
    import yaml
    content=CONFIG.read_bytes(); cfg=yaml.safe_load(content)
    expected=dict(id='indoor_local_pair_prediction_v2',sourcefree_geometry='retained_parent',
                  segment_start=0,segment_steps=859,sample_first=27,sample_stride=7,horizon=8,
                  fit_cut=651,representations=['linear11','quadratic77'],ridge_alpha=.001,
                  arms=['static_pair','periodic_staggered'],maximum_projection_seconds=600)
    if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError('pair prediction design changed')
    cfg['cycles']=[1]
    cfg['sourcefree_to_native_multiplier']=len(sample_steps(859,cfg))/len(sample_steps(105,cfg))
    tc,pc,base,snapshots=load_timing(); snapshots[CONFIG]=content
    return cfg,tc,pc,base,snapshots


def panel(values,mesh,models,cfg,tc,pc):
    result={}; design=dict(cfg,sample_steps=sample_steps(len(values),cfg))
    for seed in pc['roster_seeds']:
        tapes=schedules(len(values),seed,pc,tc)
        for arm in cfg['arms']:
            for name,model in models.items():
                if '_peer_' not in name: continue
                result[f'{seed}_{arm}_{name}']=collect(values,tapes[arm],mesh,model,design,tc,
                                                      adjacent_only=True,include_features=True)
    if len(result)!=8: raise ValueError('eight panels required')
    return result


def candidates(row):
    import numpy as np
    masks=np.asarray(row['masks'],bool)
    for i in range(1,len(masks)):
        if row['feasible'][i]:
            a=int(np.flatnonzero(masks[0]&~masks[i])[0]);b=int(np.flatnonzero(~masks[0]&masks[i])[0])
            yield i,a,b


def score(panels,cfg,*,pair_fitter=None):
    import numpy as np
    from autorole.data.local_pair_prediction import fit_pair_score
    groups={}
    for name,p in panels.items():
        context=name.split('_direct_')[0]
        for r in p['samples']:
            if r['step']+cfg['horizon']>cfg['fit_cut']: continue
            for i,a,b in candidates(r):
                key=(context,r['step'],a,b)
                item=groups.setdefault(key,dict(donor=r['node_features'][a],recipient=r['node_features'][b],ys=[]))
                if item['donor']!=r['node_features'][a] or item['recipient']!=r['node_features'][b]:
                    raise ValueError('decoder feature alignment mismatch')
                item['ys'].append(r['cumulative_mse'][0]-r['cumulative_mse'][i])
    if not groups or any(len(v['ys'])!=2 for v in groups.values()): raise ValueError('paired train labels required')
    rows=list(groups.values()); target=np.array([np.mean(r['ys']) for r in rows])
    pair_targets={}
    for key,r in groups.items():pair_targets.setdefault(key[2:],[]).append(float(np.mean(r['ys'])))
    constants={key:float(np.mean(y)) for key,y in pair_targets.items()}
    results={}
    for representation in cfg['representations']:
        model=(pair_fitter or fit_pair_score)([r['donor'] for r in rows],[r['recipient'] for r in rows],target,
                             representation=representation,alpha=cfg['ridge_alpha'])
        ev={}
        for name,p in panels.items():
            decisions=[]; errors=[]
            for r in p['samples']:
                if r['step']<cfg['fit_cut']:continue
                opts=list(candidates(r))
                if pair_fitter is None:
                    scores=model.predict(r['node_features'])
                    learned=[scores[b]-scores[a] for i,a,b in opts]
                else:
                    learned=[float(model.predict_pair(r['node_features'][a],r['node_features'][b])) for i,a,b in opts]
                utilities={'learned':learned,
                           'static_pair_rule':[constants.get((a,b),0.) for i,a,b in opts],
                           'age':[r['node_features'][b][1]-r['node_features'][a][1] for i,a,b in opts]}
                chosen={'retain':0,'always_transfer':opts[0][0] if opts else 0,
                        'oracle':min([0]+[i for i,a,b in opts],key=lambda i:r['cumulative_mse'][i])}
                for k,u in utilities.items():
                    j=int(np.argmax([0.]+u)); chosen[k]=opts[j-1][0] if j else 0
                decisions.append(dict(step=r['step'],choices=chosen,
                    losses={k:r['cumulative_mse'][i] for k,i in chosen.items()}))
                for (i,a,b),pred in zip(opts,learned):
                    y=r['cumulative_mse'][0]-r['cumulative_mse'][i];pred=float(pred)
                    errors.append(dict(step=r['step'],donor=a,recipient=b,target=y,prediction=pred,
                                       static_prediction=constants.get((a,b),0.)))
            if not decisions:raise ValueError('no calibration windows')
            means={k:float(np.mean([r['losses'][k] for r in decisions])) for k in decisions[0]['losses']}
            ev[name]=dict(means=means,decisions=decisions,signed_targets=errors,
                target_mse=float(np.mean([(e['target']-e['prediction'])**2 for e in errors])) if errors else None,
                beats_retain_and_static=all(means['learned']<means[k] for k in ('retain','static_pair_rule')))
        results[representation]=dict(model=model.to_dict(),calibration=ev)
    return dict(fit_rows=len(rows),static_rules=[dict(pair=list(k),mean=v) for k,v in sorted(constants.items())],
                variants=results)


def main(argv=None):return run(argv,design_loader=load_config,evaluator=panel,finalize=score)


if __name__=='__main__':raise SystemExit(main())
