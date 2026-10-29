"""Pure frozen projection-window algebra for Widar source diagnostics."""
from __future__ import annotations
import numpy as np

HANN=.5*(1-np.cos(2*np.pi*np.arange(100)/99));FREQUENCY_INDICES=np.arange(-7,8)%128
UNIFORM_SCALE=1/np.sqrt(60.)
def _require(ok,message):
    if not ok:raise ValueError(message)
def _packet(value):
    v=np.asarray(value,np.float64);_require(v.shape==(3,30,2),'canonical packet')
    energy=float(np.sum(v[...,0]**2+v[...,1]**2));z=np.zeros(60,np.complex128)
    if energy:
        ar,ai,br,bi=v[1:,:,0],v[1:,:,1],v[:1,:,0],v[:1,:,1]
        z.real=((ar*br+ai*bi)/energy).reshape(60)
        z.imag=((ai*br-ar*bi)/energy).reshape(60)
    return z,bool(energy)
def window_samples(canonical_i8,elapsed_us,end_us):
    c=np.asarray(canonical_i8);t=np.asarray(elapsed_us);_require(c.ndim==4 and c.shape[1:]==(3,30,2) and c.dtype==np.int8 and t.shape==(len(c),) and t.dtype==np.int64 and np.all(t[1:]>=t[:-1]),'source arrays')
    _require(type(end_us) is int and end_us>0 and end_us%100000==0,'100ms end');start=end_us-100000;eligible=np.flatnonzero(t<=end_us);_require(len(eligible)>0,'no packet through end')
    seed=np.flatnonzero(t[:eligible[-1]+1]<=start);job=([int(seed[-1])] if len(seed) else [])+[int(i) for i in eligible if t[i]>start]
    _require(0<len(job)<=512,'bounded packet job');decoded={};nonzero=0
    for i in job:
        decoded[i]=_packet(c[i]);nonzero+=int(decoded[i][1])
    grid=end_us-99000+np.arange(100,dtype=np.int64)*1000;available=t[:eligible[-1]+1];hold=np.searchsorted(available,grid,side='right')-1;valid=np.zeros(100,bool);Z=np.zeros((100,60),np.complex128)
    for j,i in enumerate(hold):
        if i>=0 and grid[j]-t[i]<=5000:
            z,ok=decoded.get(int(i),(None,False))
            if ok:Z[j]=z;valid[j]=True
    if valid.any():
        v=Z[valid];difference=v-v[:1];Z[valid]=difference-difference.mean(axis=0)
    counts={'packet_decode_calls':len(job),'decoded_scalar_components':180*len(job),'positive_energy_packets':nonzero,'energy_real_multiplications':180*len(job),'energy_real_additions':179*len(job),'conjugate_real_multiplications':240*nonzero,'conjugate_real_addsubtract':120*nonzero,'normalization_real_divisions':120*nonzero}
    return {'centered':Z,'grid_valid':valid.astype(np.uint8),'grid_indices':np.where(valid,hold,-1).astype(np.int32),'packet_indices':np.asarray(job,np.int32),'counts':counts}
def operator(window,mode,vector=None):
    Z=np.asarray(window['centered'],np.complex128);valid=np.asarray(window['grid_valid'])
    _require(Z.shape==(100,60) and np.isfinite(Z).all() and valid.shape==(100,)
             and valid.dtype==np.uint8 and np.all((valid==0)|(valid==1)) and not Z[valid==0].any(),'window samples')
    if mode=='incoherent':
        spectrum=np.fft.fft(Z*HANN[:,None],n=128,axis=0);selected=spectrum[FREQUENCY_INDICES]
        power=np.sum(selected.real*selected.real+selected.imag*selected.imag,axis=1);projection={}
        taper=12000;power_counts={'power_real_multiplications':1800,'power_real_additions':1785}
    elif mode=='uniform':
        projected=Z.sum(1)*UNIFORM_SCALE;spectrum=np.fft.fft(projected*HANN,n=128);selected=spectrum[FREQUENCY_INDICES]
        power=selected.real*selected.real+selected.imag*selected.imag;projection={'uniform_projection_real_multiplications':200,'uniform_projection_real_additions':11800}
        taper=200;power_counts={'power_real_multiplications':30,'power_real_additions':15}
    elif mode=='pca':
        vector=np.asarray(vector,np.complex128);_require(vector.shape==(60,) and np.isfinite(vector).all() and abs(np.vdot(vector,vector)-1)<=1e-12,'PCA vector')
        projected=Z@vector;spectrum=np.fft.fft(projected*HANN,n=128);selected=spectrum[FREQUENCY_INDICES]
        power=selected.real*selected.real+selected.imag*selected.imag;projection={'PCA_projection_real_multiplications':24000,'PCA_projection_real_additions':23800}
        taper=200;power_counts={'power_real_multiplications':30,'power_real_additions':15}
    else:raise ValueError('projection mode')
    total=float(power.sum());q=np.zeros(16,np.int8)
    if total>0:q[:15]=np.rint(127*power/total).astype(np.int8)
    nvalid=int(valid.sum());q[15]=int(np.rint(127*nvalid/100))
    counts={**window['counts'],**projection,**power_counts,'FFT_length':128,'FFT_transforms':60 if mode=='incoherent' else 1,'FFT_API_invocations':1,'taper_real_multiplications':taper,
            'centering_real_addsubtract':120*(2*nvalid+max(nvalid-1,0)), 'centering_real_divisions':120 if nvalid else 0,
            'total_power_real_additions':14,'power_normalization_real_divisions':15 if total>0 else 0,
            'power_quantization_real_multiplications':15 if total>0 else 0,'power_RNE_calls':15 if total>0 else 0,'validity_RNE_calls':1}
    named={'centered':Z.nbytes,'tapered':(Z if mode=='incoherent' else projected).nbytes,'spectrum':spectrum.nbytes,'selected_spectrum':spectrum[FREQUENCY_INDICES].nbytes,'output_int8':q.nbytes,'power15':power.nbytes}
    return {'heavy_i8':q,'power15':power,'counts':counts,'named_working_array_bytes':named,
            'coefficient_payload_bytes':0 if mode=='incoherent' else 8 if mode=='uniform' else 960}
def covariance(windows):
    _require(len(windows)==10,'ten windows');C=np.zeros((60,60),np.complex128)
    for window in windows:
        Z=np.asarray(window['centered'],np.complex128);mask=np.asarray(window['grid_valid'])
        _require(Z.shape==(100,60) and np.isfinite(Z).all() and mask.shape==(100,) and mask.dtype==np.uint8
                 and np.all((mask==0)|(mask==1)) and not Z[mask==0].any(),'window shape')
        v=mask.astype(bool)
        if v.any():C+=Z[v].conj().T@Z[v]/int(v.sum())
    return C/10
def fit_projection(C):
    C=np.asarray(C,np.complex128);_require(C.shape==(60,60) and np.isfinite(C).all() and np.allclose(C,C.conj().T,atol=1e-12,rtol=1e-12),'Hermitian covariance')
    C=(C+C.conj().T)/2;trace=float(np.trace(C).real);_require(trace>0 and np.isfinite(trace),'positive trace');values,vectors=np.linalg.eigh(C);eps=np.finfo(np.float64).eps;bound=4096*eps*trace;_require(values[0]>=-bound and values[-1]-values[-2]>bound,'spectrum degeneracy')
    vector=vectors[:,-1];anchor=int(np.argmax(np.abs(vector)));vector*=np.exp(-1j*np.angle(vector[anchor]));
    if vector[anchor].real<0:vector=-vector
    residual=float(np.linalg.norm(C@vector-values[-1]*vector));_require(residual<=1e-10*trace and abs(np.vdot(vector,vector)-1)<=1e-12,'eigenvector certificate')
    return {'vector':vector,'eigenvalues':values.real,'gap':float(values[-1]-values[-2]),'gap_bound':bound,'anchor':anchor,'residual_norm':residual,'trace':trace}
