"""Audit actual reduced-grid pairs and separate model from timestep effects."""
from compare import (np,json,read,compare,crossings,OUT,Path,argparse,GATES,HERE)
import hashlib

BANKS=('dev','challenge','archive')
DTS=(.025,.0125)


def time_sensitivity(x,y,meta):
    """Coarse & fine from the same template. No inference of convergence."""
    indices=[0,6]+list(range(8,21))
    errors=[]
    unmatched=[]
    for i,c in enumerate(meta['cases']):
        a,b=(crossings(np.array(z[:,i])[:,indices],dt,GATES['threshold_mV'])
             for z,dt in zip((x,y),DTS))
        for j,((_,ta),(_,tb)) in zip(indices,zip(a,b)):
            if len(ta)!=len(tb):
                unmatched.append([c['name'],meta['labels'][j],len(ta),len(tb)])
            elif len(ta):
                errors.extend(abs(ta-tb).tolist())
    return dict(n_case_site_count_mismatches=len(unmatched),first_mismatches=unmatched[:6],
                matched_count_events=len(errors),max_abs_ms=max(errors,default=None),
                p95_abs_ms=float(np.percentile(errors,95)) if errors else None)


def intervention(x,y,meta):
    # In the holdout the final 40 cases are 20 pairs with identical excitation.
    effects=[]
    for i in range(20,len(meta['cases']),2):
        a,b=meta['cases'][i:i+2]
        assert a['exc']==b['exc'] and a['burst']==b['burst'] and not a['inh'] and b['inh']
        def counts(z):
            r=z[:,i:i+2,:][:,:,[0,6,20]]
            return ((r[:-1]<-20.) & (r[1:]>=-20.)).sum(axis=0)
        left,right=counts(x),counts(y)
        effects.append([left[1]-left[0],right[1]-right[0]])
    res=np.array(effects)
    return dict(n_pairs=len(res),sites=['soma','AA63','PF250'],
        nonzero_reference_effects_by_site=(res[:,0]!=0).sum(axis=0).tolist(),
        max_abs_difference_spikes_by_site=abs(res[:,1]-res[:,0]).max(axis=0).tolist(),
        reference_delta_counts=res[:,0].tolist(),trial_delta_counts=res[:,1].tolist())


def cross_kernel(work,development):
    check={}
    for m in ('ref',):
        a,x=read(development,'dev_0.025_'+m)
        b,y=read(work,'dev_0.025_'+m)
        assert a['cases']==b['cases'] and a['device']==b['device']
        d=abs(x-y)
        diff=np.sum(((x[:-1,:,:21]<-20.)&(x[1:,:,:21]>=-20.))!=
                    ((y[:-1,:,:21]<-20.)&(y[1:,:,:21]>=-20.)))
        check[m]=dict(mismatched_voltage_threshold_ticks=int(diff),
                      max_voltage_mV=float(d[:,:,:21].max()),max_calcium_mM=float(d[:,:,21:].max()))
        assert not diff and d[:,:,:21].max()<1.e-5 and d[:,:,21:].max()<1.e-8
    return check


def confirm(work,model,dest,development):
    dest.mkdir(exist_ok=True,parents=True)
    report=dict(model=model,pairs={},time_step={},contrast={},timing={},
                cross_kernel=cross_kernel(work,development))
    for bank in BANKS:
        refs=[]
        tests=[]
        for dt in DTS:
            stem=f'{bank}_{dt}_'
            a,x=read(work,stem+'ref')
            b,y=read(work,stem+model)
            assert a['sources']==b['sources'] and a['total_cases']==b['total_cases']==235
            result=compare(a,b,x,y,stem+model,dest)
            refs.append(x)
            tests.append(y)
            report['pairs'][stem+model]=result
            if bank=='challenge':
                report['contrast'][dt]=intervention(x,y,a)
            if bank=='dev':
                report['timing'][dt]=dict(block_ms=10,exclude_initial=2,
                    ref_seconds=a['scan_seconds'],trial_seconds=b['scan_seconds'],
                    ratio_medians=result['warm_ratio'])
            for meta in (a,b):
                filename=stem+meta['model']+'.json'
                (dest/('protocol_'+filename)).write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        assert a['cases']==read(work,bank+'_0.025_ref')[0]['cases']
        report['time_step'][bank]=dict(ref=time_sensitivity(*refs,a),trial=time_sensitivity(*tests,b))
    report['passed']=all(r['passed'] for r in report['pairs'].values())
    report['timing_scope']='Joint 235 row scan. Single trajectory per grid. Not a full network benchmark.'
    report['analysis_sha256']={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
        for p in ('compare.py','confirm.py','gates.json')}
    (dest/'confirmation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('All criteria',report['passed'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--model',required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--development',type=Path,default=OUT/'raw')
    args=cli.parse_args()
    confirm(args.work,args.model,args.dest,args.development)
