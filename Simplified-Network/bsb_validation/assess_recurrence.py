"""Recheck all closed-loop GoC files against the same raw voltage samples."""
from pathlib import Path
import hashlib,itertools,json
import numpy as np
from protocol import DT,GOC
from streams import write_result
from go_trace import compare

BASE=Path(__file__).resolve().parent
FOLDER=BASE/'results/mechanism/solo'


def row(src):
    reference=json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as z:a,b=z['model'],z['author']
    assert a.shape==b.shape==(70,8001)
    values=compare(a,b)
    for k in ['model_events','reference_events','first_exact','same_tick','identical_counts']:
        if reference[k]!=values[k]:raise ValueError('Mismatch in '+k)
    def train(x):
        return [np.flatnonzero((y[:-1]<-20.)&(y[1:]>=-20.))+1 for y in x]
    t,u=train(a),train(b)
    offsets=[]
    unmatched=0
    for i,(left,right) in enumerate(zip(t,u)):
        for j,(x,y) in enumerate(itertools.zip_longest(left,right)):
            if x is None or y is None:
                unmatched+=1
            elif x!=y:
                offsets.append(dict(id=i,order=j+1,model_ms=x*DT,author_ms=y*DT,ticks=int(x-y)))
    ix=np.unravel_index(abs(a-b).argmax(),a.shape)
    obs=abs(a[:,1:]-b[:,1:])
    diffs=values['windows']['0_200']
    report=dict(model=values['model_events'],author=values['reference_events'],
        matching_count=values['identical_counts'],matching_first=values['first_exact'],exact_events=values['same_tick'],
        unmatched_count=unmatched,ordinal_nonzero=offsets,voltage=diffs,
        peak_error_id=ix[0],peak_error_time_ms=ix[1]*DT,errors_above_1mV=int((obs>1.).sum()),
        total_samples=obs.size,q99_mV=float(np.quantile(obs,.99)),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        author_voltage_sha256=hashlib.sha256(b.tobytes()).hexdigest())
    return report


def run():
    result={}
    for condition in ('center','none'):
        names=[f'coupled_{condition}_200',f'brain-go-{condition}-center-200-shared']
        if condition=='center':names.append('brain-go-lagged-center-200')
        found={name:row(FOLDER/(name+'.npz')) for name in names if (FOLDER/(name+'.npz')).is_file()}
        if len({x['author_voltage_sha256'] for x in found.values()})>1:raise ValueError('Inconsistent targets')
        if found:result[condition]=found
        for name,r in found.items():
            print(name,r['author'],r['model'],r['exact_events'],r['unmatched_count'],r['errors_above_1mV'],
                  round(r['q99_mV'],5),round(r['voltage']['mae_mV'],6))
    if not result:raise FileNotFoundError('Missing 200 ms voltage traces')
    write_result(FOLDER/'recurrent_checks.json',result)


if __name__=='__main__':run()
