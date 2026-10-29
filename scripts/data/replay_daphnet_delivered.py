"""Source-free independent kernels for the frozen Daphnet delivered baseline."""
from __future__ import annotations
import math
import numpy as np

HANN=.5-.5*np.cos(2*np.pi*np.arange(256,dtype=np.float64)/255)
# Reduce phase before rounding roots; avoid large-angle double trig error in
# weak power bins beside large raw acceleration components. No FFT is used.
_angle=2*np.arccos(np.longdouble(-1))*np.arange(256,dtype=np.longdouble)/256
_roots=np.cos(_angle).astype(np.float64)-1j*np.sin(_angle).astype(np.float64)
_roots[[0,64,128,192]]=[1,-1j,-1,1j]
DFT=_roots[(np.arange(1,129)[:,None]*np.arange(256))%256]
RUNS={1:(1,2),2:(1,2),3:(1,2,3),4:(1,),5:(1,2),6:(1,2)}

def need(ok,message):
 if not ok: raise ValueError(message)
def index_reference(rows,subject,run):
 """Index label-nonzero contiguous episodes without decoding any archive."""
 a=np.asarray(rows); need(a.ndim==2 and a.shape[1]==11 and a.dtype==np.int64,'int64 11-column rows')
 need(isinstance(subject,int) and not isinstance(subject,bool) and subject in RUNS and isinstance(run,int) and not isinstance(run,bool) and run in RUNS[subject],'subject/run')
 labels=a[:,10]; need(np.isin(labels,(0,1,2)).all(),'labels')
 need(len(a)<2 or (np.all(a[1:,0]>a[:-1,0]) and np.isin(np.diff(a[:,0]),(15,16)).all()),'source clock increments')
 episodes=[]; windows=[]; pos=0; local=0
 while pos<len(a):
  while pos<len(a) and labels[pos]==0: pos+=1
  left=pos
  while pos<len(a) and labels[pos]!=0: pos+=1
  if left==pos: continue
  right=pos; length=right-left; count=max(0,(length-224)//32); segment=10000*subject+100*run+local
  episodes.append(dict(segment_id=segment,start=left,stop=right,samples=length,windows=count,warmup_samples=min(224,length),tail_samples=length-min(224,length)-32*count))
  for c in range(count):
   start=left+32*c; end=start+255
   windows.append(dict(subject=subject,recording_id=100*subject+run,segment_id=segment,window=c,start=start,stop=start+256,endpoint=end,source_clock=int(a[end,0]),train_selected=bool(c%8==0)))
  local+=1
 return dict(windows=windows,episodes=episodes)
def feature_reference(x,profile):
 """Literal float64 statistics and direct DFT; cheap intentionally avoids DFT."""
 a=np.asarray(x); need(a.shape==(256,3) and a.dtype==np.float64 and np.isfinite(a).all(),'finite float64 [256,3]')
 need(profile in ('cheap','full'),'profile')
 d=a-a[:1]; mu=d.sum(axis=0)/256; centered=d-mu; common=np.column_stack((a[0]+mu,np.sqrt((centered*centered).sum(axis=0)/256),a.min(axis=0),a.max(axis=0))).reshape(-1)
 if profile=='cheap': return dict(features=common,centered=None,power=None,hann=None)
 spectrum=(centered*HANN[:,None]).T@DFT.T; power=spectrum.real*spectrum.real+spectrum.imag*spectrum.imag
 total=power.sum(axis=1); bands=np.column_stack((power[:,:8].sum(1),power[:,8:16].sum(1),power[:,16:32].sum(1),power[:,32:128].sum(1)))
 bands=np.divide(bands,total[:,None],out=np.zeros_like(bands),where=total[:,None]>0)
 return dict(features=np.column_stack((common.reshape(3,4),bands)).reshape(-1),centered=centered,power=power,hann=HANN.copy())
def metrics_reference(y,p,node_ids):
 """Binary equal-node NLL and confusion, with p==.5 classified as class one."""
 y=np.asarray(y); p=np.asarray(p,dtype=np.float64); nodes=np.asarray(node_ids)
 need(y.ndim==p.ndim==nodes.ndim==1 and len(y)>0 and y.shape==p.shape==nodes.shape,'metric shapes')
 need(y.dtype.kind in 'iu' and np.isin(y,(0,1)).all() and np.isfinite(p).all() and np.all((0<=p)&(p<=1)),'metric values')
 need(nodes.dtype.kind in 'iu' and set(nodes.tolist())=={0,1,2},'three nodes')
 cms=[]; details={}; nlls=[]
 for node in range(3):
  ix=nodes==node; need(ix.any(),'node rows'); yy=y[ix].astype(np.int64); pp=p[ix]; pred=(pp>=.5).astype(np.int64)
  cm=np.zeros((2,2),dtype=np.float64); np.add.at(cm,(yy,pred),1); normalized=cm/len(yy); nll=float(-np.log(np.maximum(np.where(yy==1,pp,1-pp),1e-12)).mean())
  denominator=normalized.sum(0)+normalized.sum(1); node_f1=np.divide(2*np.diag(normalized),denominator,out=np.zeros(2),where=denominator>0)
  cms.append(normalized); nlls.append(nll); details[str(node)]=dict(NLL_nats=nll,macroF1=float(node_f1.mean()),rows=int(ix.sum()),confusion=normalized.tolist())
 need(len({x['rows'] for x in details.values()})==1,'equal node counts')
 confusion=np.mean(cms,axis=0); den=confusion.sum(0)+confusion.sum(1); f1=np.divide(2*np.diag(confusion),den,out=np.zeros(2),where=den>0)
 return dict(NLL_nats=float(np.mean(nlls)),macroF1=float(f1.mean()),confusion_equal_node=confusion.tolist(),per_node=details)
def cost_reference(profile,power=None):
 """Reference operation counts per one node/window; no cycle or RAM claim."""
 need(profile in ('cheap','full'),'profile')
 common=dict(first_difference_subtractions=768,mean_additions=765,mean_divisions=3,mean_restore_additions=3,centering_subtractions=768,square_multiplications=768,variance_additions=765,variance_divisions=3,square_roots=3,min_comparisons=765,max_comparisons=765,reference_total=5376)
 buffers=dict(raw_float64_bytes=6144,centered_float64_bytes=6144,is_peak_ram=False)
 zero=dict(hann_taper_multiplications=0,rfft_256_transforms=0,rfft_API_invocations=0,power_multiplications=0,power_additions=0,total_power_additions=0,band_sum_additions=0,normalization_divisions=0)
 if profile=='cheap': return dict(common=common,extra=zero,buffers=buffers,reference_counts_not_physical_cycles_or_peakRAM=True)
 if power is not None: need(np.asarray(power).shape==(3,128),'power [3,128]')
 positive=3 if power is None else int(np.count_nonzero(np.asarray(power).sum(axis=1)>0))
 extra=dict(hann_taper_multiplications=768,rfft_256_transforms=3,rfft_API_invocations=1,power_multiplications=768,power_additions=384,total_power_additions=381,band_sum_additions=372,normalization_divisions=4*positive)
 return dict(common=common,extra=extra,buffers={**buffers,'hann_float64_bytes':2048,'complex_fft_output_bytes':6192},reference_counts_not_physical_cycles_or_peakRAM=True)
