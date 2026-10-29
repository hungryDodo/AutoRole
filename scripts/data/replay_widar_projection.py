#!/usr/bin/env python3
"""Independent scalar/DFT/SVD replay of the frozen projection qualification."""
from __future__ import annotations
import argparse,json,math,resource,sys,time
from pathlib import Path
import numpy as np
import qualify_widar_projection as auth
from autorole.utils.provenance import verify_file_evidence,repository_state,write_exclusive_json
ROOT=auth.ROOT;BASE=auth.BASE;ENDS=np.arange(1,11,dtype=np.int64)*100000
MODES=('incoherent','uniform','f12_pca','f21_pca')
HANN=.5*(1-np.cos(2*np.pi*np.arange(100)/99))
BASIS=np.exp(-2j*np.pi*np.outer(np.arange(-7,8),np.arange(100))/128)
def req(x,m):
    if not x:raise ValueError(m)
def packet(x):
    a=np.asarray(x,np.int64);E=int((a*a).sum());z=np.zeros(60,np.complex128)
    if E:
        for antenna in range(1,3):
            for subcarrier in range(30):
                ar,ai=map(int,a[antenna,subcarrier]);br,bi=map(int,a[0,subcarrier])
                z[(antenna-1)*30+subcarrier]=complex((ar*br+ai*bi)/E,(ai*br-ar*bi)/E)
    return z,bool(E)
def window(c,t,end):
    lo=int(np.searchsorted(t,end-100000,side='right'));hi=int(np.searchsorted(t,end,side='right'))
    job=([lo-1] if lo else [])+list(range(lo,hi));req(0<len(job)<=512,'job')
    decoded={i:packet(c[i]) for i in job};grid=end-99000+1000*np.arange(100)
    hold=np.searchsorted(t,grid,side='right')-1;valid=np.zeros(100,np.uint8);Z=np.zeros((100,60),np.complex128)
    for j,i in enumerate(hold):
        if i>=0 and grid[j]-t[i]<=5000 and decoded[int(i)][1]:
            Z[j]=decoded[int(i)][0];valid[j]=1
    if valid.any():
        mask=valid.astype(bool);difference=Z[mask]-Z[mask][0]
        average=np.asarray([complex(math.fsum(float(v) for v in difference[:,k].real),
                                    math.fsum(float(v) for v in difference[:,k].imag))/len(difference) for k in range(60)])
        Z[mask]=difference-average
    return Z,valid,job,sum(int(v) for _,v in decoded.values())
def node_covariance(c,t):
    C=np.zeros((60,60),np.complex128);windows=[]
    for end in ENDS:
        Z,v,job,positive=window(c,t,int(end));windows.append((Z,v,job,positive))
        mask=v.astype(bool)
        if mask.any():C+=Z[mask].conj().T@Z[mask]/int(v.sum())
    return C/10,windows
def learn(data,fold):
    rep=1 if fold=='f12' else 2
    units=[u for u in data['units'] if u['meta']['repetition']==rep];req(len(units)==12,'exact training scope')
    values=[node_covariance(u['canonical_i8'],u['elapsed_us']) for u in units]
    C=sum(x[0] for x in values)/12;C=(C+C.conj().T)/2;trace=float(np.trace(C).real)
    eigenvalues=np.linalg.eigvalsh(C);U,s,_=np.linalg.svd(C,full_matrices=False)
    bound=4096*np.finfo(np.float64).eps*trace
    req(trace>0 and eigenvalues[0]>=-bound and s[0]-s[1]>bound,'frozen nondegenerate PSD')
    w=U[:,0];anchor=int(np.argmax(np.abs(w)));w=w*np.conj(w[anchor])/abs(w[anchor])
    residual=float(np.linalg.norm(C@w-s[0]*w));req(residual<=1e-10*trace and abs(np.vdot(w,w)-1)<=1e-12,'SVD certificate')
    return C,w,eigenvalues,trace,values,units
def direct(Z,valid,mode,w=None):
    if mode=='incoherent':
        S=BASIS@(Z*HANN[:,None]);power=(S.real*S.real+S.imag*S.imag).sum(1)
    else:
        if mode=='uniform':
            y=np.asarray([complex(math.fsum(map(float,row.real)),math.fsum(map(float,row.imag))) for row in Z])/math.sqrt(60)
        else:y=Z@w
        S=BASIS@(y*HANN);power=S.real*S.real+S.imag*S.imag
    q=np.zeros(16,np.int8);total=float(power.sum())
    if total>0:q[:15]=np.rint(127*power/total).astype(np.int8)
    q[15]=int(np.rint(127*int(valid.sum())/100))
    return q,power
def report(path):
    r=auth.load(path);req(r.get('complete') is True and r['config']['sha256']==auth.sha(auth.CONFIG),'bound complete primary')
    for a in r.get('input_bindings',[]):verify_file_evidence(a)
    verify_file_evidence(r['arrays'])
    with np.load(r['arrays']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    return r,arrays
def packet_counts(job,positive):
    n=len(job)
    return dict(packet_decode_calls=n,decoded_scalar_components=180*n,positive_energy_packets=positive,
        energy_real_multiplications=180*n,energy_real_additions=179*n,conjugate_real_multiplications=240*positive,
        conjugate_real_addsubtract=120*positive,normalization_real_divisions=120*positive)
def counts(job,positive,valid,power,mode):
    nvalid=int(valid.sum());nz=bool(power.sum()>0);coherent=mode!='incoherent'
    c=packet_counts(job,positive)
    c.update(power_real_multiplications=30 if coherent else 1800,power_real_additions=15 if coherent else 1785,
        FFT_length=128,FFT_transforms=1 if coherent else 60,FFT_API_invocations=1,taper_real_multiplications=200 if coherent else 12000,
        centering_real_addsubtract=120*(2*nvalid+max(nvalid-1,0)),centering_real_divisions=120 if nvalid else 0,
        total_power_real_additions=14,power_normalization_real_divisions=15 if nz else 0,
        power_quantization_real_multiplications=15 if nz else 0,power_RNE_calls=15 if nz else 0,validity_RNE_calls=1)
    if mode=='uniform':c.update(uniform_projection_real_multiplications=200,uniform_projection_real_additions=11800)
    elif coherent:c.update(PCA_projection_real_multiplications=24000,PCA_projection_real_additions=23800)
    return c
def calibration(data):
    records=[]
    for fold in ('f12','f21'):
        C,w,e,trace,values,units=learn(data,fold);r,s=report(BASE/f'calibration/{fold}/result.json')
        req(r['training_repetition']==(1 if fold=='f12' else 2),'correct training binding')
        covariance_error=float(np.linalg.norm(C-s['covariance']))
        projector_error=float(np.linalg.norm(np.outer(w,w.conj())-np.outer(s['vector'],s['vector'].conj())))
        req(covariance_error<=1e-10*trace and projector_error<=1e-8,'covariance/projector tolerance')
        req(s['vector'].dtype==np.complex128 and abs(np.vdot(s['vector'],s['vector'])-1)<=1e-12,'retained vector')
        req(np.linalg.norm(s['covariance']@s['vector']-s['eigenvalues'][-1]*s['vector'])<=1e-10*trace,'retained eigen residual')
        valid=np.asarray([[int(v.sum()) for _,v,_,_ in windows] for _,windows in values])
        n=int(valid.sum());nonempty=int((valid>0).sum());terms=int(np.maximum(valid-1,0).sum());work={}
        for _,windows in values:
            for Z,v,job,positive in windows:
                for k,val in packet_counts(job,positive).items():work[k]=work.get(k,0)+val
        cost=dict(training_node_trials=12,whole_trials=6,windows=120,valid_grid_contributions=n,
            complex_Gram_scalar_products=3600*n,complex_Gram_reduction_additions=3600*terms,
            Gram_reference_real_multiplications=4*3600*n,Gram_reference_real_additions=2*3600*(n+terms),
            window_covariance_real_divisions=7200*nonempty,empty_window_zero_terms=120-nonempty,
            node_covariance_complex_matrix_means_10terms=12,fold_covariance_complex_matrix_mean_12terms=1,
            Hermitian_eigendecompositions_60x60=1,eigensolver_primitive_operations_UNKNOWN=True,named_covariance_bytes=57600,
            coefficient_bytes=960,fit_uses_no_numeric_labels=True,prefix_records=sum(len(u['elapsed_us']) for u in units),
            window_packet_reference_work=work,centering_real_addsubtract=int(np.sum(120*(2*valid+np.maximum(valid-1,0)))),
            centering_real_divisions=120*nonempty,FFT_for_calibration=0)
        req(cost==r['calibration_cost'],'all calibration cost fields')
        records.append(dict(fold=fold,covariance_Frobenius_error=covariance_error,projector_Frobenius_error=projector_error,
            independent_SVD_residual=float(np.linalg.norm(C@w-np.linalg.svd(C,compute_uv=False)[0]*w)),
            covariance_projector_and_calibration_costs_passed=True))
    return dict(calibrations=records)
def operators(data,rep):
    r,s=report(BASE/f'operators/rep{rep}/result.json');units=[u for u in data['units'] if u['meta']['repetition']==rep]
    vs={f+'_pca':learn(data,f)[1] for f in ('f12','f21')}
    H=np.empty((4,12,10,16),np.int8);P=np.empty((4,12,10,15),np.float64);V=np.empty((12,10,100),np.uint8)
    costs={m:dict(legacy=dict(heavy_jobs=120,counts={}),static_endpoint=dict(heavy_jobs=48,counts={}),
        coefficient_payload_bytes=0 if m=='incoherent' else 8 if m=='uniform' else 960) for m in MODES}
    perwindow=[]
    for i,u in enumerate(units):
        for j,end in enumerate(ENDS):
            Z,v,job,positive=window(u['canonical_i8'],u['elapsed_us'],int(end));V[i,j]=v;mc={}
            for k,mode in enumerate(MODES):
                H[k,i,j],P[k,i,j]=direct(Z,v,mode,vs.get(mode));c=counts(job,positive,v,P[k,i,j],mode);mc[mode]=c
                for schedule in ('legacy','static_endpoint'):
                    if schedule=='static_endpoint' and j<6:continue
                    for key,val in c.items():
                        if key!='FFT_length':costs[mode][schedule]['counts'][key]=costs[mode][schedule]['counts'].get(key,0)+val
            perwindow.append(dict(unit=i,end_us=int(end),packet_counts=packet_counts(job,positive),mode_counts=mc))
    req(r['mode_order']==list(MODES),'all four modes')
    for key,a in [('heavy_i8',H),('grid_valid',V)]:
        req(a.shape==s[key].shape and a.dtype==s[key].dtype and np.array_equal(a,s[key]),'exact '+key)
    error=float(np.max(np.abs(P-s['power15'])))
    req(s['power15'].dtype==np.float64 and error<=1e-10,'direct DFT absolute power bound')
    req(costs==r['costs'] and perwindow==r['window_packet_work'],'all runtime/perwindow costs exact')
    total=sum(len(u['elapsed_us']) for u in units)
    common=dict(captured_prefix_records=total,logged_prefix_bytes_reference=215*total,cheap_header_numeric_fields_reference=6*total,
        named_reference_bytes=20,history_bytes_full=272,rawbuffer_capacity_bytes_reference=110080,fixed_tables_bytes=920,
        centering_order_is_unoptimized_reference_not_minimum_work=True,
        packet_decode_calls_are_required_bitcodec_charges_not_new_raw_bitdecode_benchmark=True)
    req(common==r['common_cost'],'all common costs exact')
    req(r['checks']==dict(prefix=480,uniform_compilation=120,linearity=360,static_suffix=48),'all primary qualification counts')
    return dict(repetition=rep,arrays_checked=3,mode_windows=480,max_power_abs_error=error,
        direct_DFT_and_SVD_quantized_features_exact=True,all_cost_maps_and_window_work_exact=True,common_cost_exact=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('calibration','rep1','rep2'));args=p.parse_args()
    out=BASE/'replay'/args.stage;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-projection-independent.v1',complete=False,all_required_proofs_complete=False,
        provenance=dict(commit=head,git_status=dirty.splitlines()),new_classifier_fits=0,new_network_requests=0)
    try:
        data=auth.load_sources();result['input_bindings']=data['input_bindings']
        result.update(calibration(data) if args.stage=='calibration' else operators(data,int(args.stage[-1])))
        result.update(complete=True,all_required_proofs_complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['elapsed_seconds']=time.monotonic()-start;result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    req(len(json.dumps(result))<=8<<20,'output cap');write_exclusive_json(out/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('complete','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
