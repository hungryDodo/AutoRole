"""Matched node-set history regressor for an offline information comparison."""
import numpy as np
import torch
from torch import nn


class HistorySetRegressor(nn.Module):
    def __init__(self, history_steps=26, hidden=32):
        super().__init__()
        if history_steps<1 or hidden<1:raise ValueError('positive model dimensions required')
        self.history_steps=history_steps
        self.encoder=nn.Sequential(nn.Linear(history_steps*3+2,hidden),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(2*hidden+1,hidden),nn.ReLU(),nn.Linear(hidden,2))

    def forward(self, history, is_actor, one_hop, widths):
        if history.ndim!=4 or history.shape[2:]!=(self.history_steps,3):
            raise ValueError('batch-node-history-channel shape required')
        shape=history.shape[:2]
        if (is_actor.shape!=shape or one_hop.shape!=shape or widths.shape!=(shape[0],)
                or is_actor.dtype!=torch.bool or one_hop.dtype!=torch.bool
                or not torch.all(is_actor.sum(1)==1) or torch.any(is_actor&one_hop)
                or not torch.isfinite(history).all() or not torch.isfinite(widths).all()
                or not torch.all((widths==1)|(widths==2)|(widths==3))):
            raise ValueError('invalid actor, topology flags or widths')
        known=history[...,2]
        if not torch.all((known==0)|(known==1)):raise ValueError('binary observation mask required')
        # Enforce missing-payload masking inside the model, not just in the loader.
        safe=torch.cat((torch.where(known[...,None].bool(),history[...,:2],0.),known[...,None]),-1)
        inputs=torch.cat((safe.flatten(2),is_actor[...,None].float(),one_hop[...,None].float()),-1)
        encoded=self.encoder(inputs)
        own=(encoded*is_actor[...,None]).sum(1)
        acquired=known.bool().any(2)
        pooled=(encoded*acquired[...,None]).sum(1)/acquired.sum(1,keepdim=True).clamp_min(1)
        return self.head(torch.cat((own,pooled,widths[:,None]/3.),1))


def fit_history_model(history,is_actor,one_hop,widths,targets,*,seed,updates=300,batch_size=256,learning_rate=.001):
    """Accept TRAIN rows only. Caller must enforce the temporal label embargo.

    Each offset has independent train-only normalization and masked MSE. Width-one
    rows carry no action target. Calibration outcomes are not arguments here.
    Returned state includes final weights only, without validation selection.
    """
    h=np.asarray(history);w=np.asarray(widths);y=np.asarray(targets,dtype=float)
    if (h.ndim!=4 or not len(h) or y.shape!=(len(h),2) or w.shape!=(len(h),)
            or not np.isfinite(y).all() or updates<0 or batch_size<1 or learning_rate<=0):
        raise ValueError('finite aligned training rows and valid optimizer settings required')
    mask=w[:,None]>np.array([1,2])
    if not mask.any(0).all():raise ValueError('both offsets need training support')
    eligible=torch.tensor(np.flatnonzero(mask.any(1)),dtype=torch.long)
    mean=np.array([y[mask[:,i],i].mean() for i in range(2)])
    scale=np.array([y[mask[:,i],i].std() for i in range(2)])
    scale[scale<1e-12]=1.
    normalized=np.where(mask,(y-mean)/scale,0.)
    tensors=[torch.tensor(v,dtype=d) for v,d in [(h,torch.float32),(is_actor,torch.bool),
        (one_hop,torch.bool),(w,torch.float32),(normalized,torch.float32),(mask,torch.float32)]]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=HistorySetRegressor(h.shape[2])
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    generator=torch.Generator().manual_seed(seed)
    losses=[]
    for _ in range(updates):
        ids=eligible[torch.randint(len(eligible),(batch_size,),generator=generator)]
        a,b,c,d,target,valid=[v[ids] for v in tensors]
        prediction=model(a,b,c,d);count=valid.sum(0)
        active=count>0
        loss=(((prediction-target).square()*valid).sum(0)/count.clamp_min(1))[active].mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
        optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError('nonfinite trained weights')
    return model.eval(),dict(mean=mean.tolist(),scale=scale.tolist(),losses=losses,
        training_rows=len(h),offset_support=mask.sum(0).tolist(),
        parameters=sum(p.numel() for p in model.parameters()))


def predict_history(model,normalization,history,is_actor,one_hop,widths):
    with torch.no_grad():
        tensors=[torch.tensor(v,dtype=d) for v,d in [(history,torch.float32),
            (is_actor,torch.bool),(one_hop,torch.bool),(widths,torch.float32)]]
        output=model(*tensors).numpy()
    return output*np.asarray(normalization['scale'])+np.asarray(normalization['mean'])
