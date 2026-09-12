"""Fixed-N information ablation for a causal reference, not a local policy."""
import numpy as np


def context_features(rows, index, donor, recipient, mode, *, history=4):
    if mode not in ('pair_current','global_current','global_history') or history<1:
        raise ValueError('invalid information mode')
    now=rows[index];f=np.asarray(now['node_features'],dtype=np.float32)
    n,c=f.shape
    if c!=11 or not (0<=donor<n and 0<=recipient<n) or donor==recipient:
        raise ValueError('invalid endpoint features')
    block=np.zeros((history,n,c),dtype=np.float32);valid=np.zeros(history)
    steps=history if mode=='global_history' else 1
    for lag in range(min(steps,index+1)):
        row=rows[index-lag]
        if row['step']>now['step'] or (lag and rows[index-lag+1]['step']<=row['step']):
            raise ValueError('history not strictly causal ordered')
        value=np.asarray(row['node_features'],dtype=np.float32)
        if value.shape!=f.shape or not np.isfinite(value).all():raise ValueError('invalid history features')
        if mode=='pair_current':block[lag,[donor,recipient]]=value[[donor,recipient]]
        else:block[lag]=value
        valid[lag]=1
    a=np.zeros(n);b=np.zeros(n);a[donor]=1;b[recipient]=1
    plan=np.asarray(now['masks'][0],dtype=float)
    if plan.shape!=(n,) or not np.isin(plan,[0,1]).all():raise ValueError('invalid known action plan')
    return np.r_[block.ravel(),valid,plan,a,b]


def fit_reference(x,y,*,seed,updates=300,batch_size=256):
    import torch
    from torch import nn
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('invalid training arrays')
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1.
    ym=float(y.mean());ys=float(y.std());ys=ys if ys>=1e-12 else 1.
    tx=torch.tensor((x-mu)/sd,dtype=torch.float32);ty=torch.tensor((y-ym)/ys,dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.Adam(model.parameters(),lr=.001);rng=torch.Generator().manual_seed(seed);trace=[]
    for _ in range(updates):
        ids=torch.randint(len(x),(batch_size,),generator=rng)
        loss=(model(tx[ids]).squeeze(-1)-ty[ids]).square().mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
        opt.zero_grad();loss.backward();opt.step();trace.append(float(loss.detach()))
    model.eval()
    meta=dict(mean=mu.tolist(),scale=sd.tolist(),target_mean=ym,target_scale=ys,
              parameters=sum(p.numel() for p in model.parameters()),losses=trace,
              state={k:v.detach().tolist() for k,v in model.state_dict().items()})
    return model,meta


def predict_reference(model,meta,x):
    import torch
    with torch.no_grad():
        out=model(torch.tensor((np.asarray(x)-meta['mean'])/meta['scale'],dtype=torch.float32)).squeeze(-1).numpy()
    y=out*meta['target_scale']+meta['target_mean']
    if not np.isfinite(y).all():raise ValueError('nonfinite prediction')
    return y
