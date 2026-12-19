"""Compare matching numbers of complete 500 ms bins, including silent units.

Interim output always states the covered interval. The four-second primary
readout additionally requires the completed, threshold-checked analysis.
"""
from pathlib import Path
import csv,json
import numpy as np
from protocol import MF,GRC,GOC,REST_BG,REST_END,ids_for
from streams import write_result

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
POP={MF:'MF',GRC:'GrC',GOC:'GoC'}
CONDITIONS={'control':'标准','no_gap':'关闭电耦合'}


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def stats(counts):
    if counts.ndim!=2 or not 1<=counts.shape[1]<=8:raise ValueError('Incomplete observation')
    if counts.dtype.kind not in 'ui' or np.any(counts<0):raise ValueError('Unrecognized counts')
    a=2*counts.mean(1)
    return dict(n=len(a),mean=float(a.mean()),SD=float(a.std()),silent=int((a==0).sum()),total=int(counts.sum()))


def check(a,b):
    for k in ('n','mean','SD','silent','total'):
        np.testing.assert_allclose(a[k],b[k],atol=1.e-11,rtol=1.e-12)


def files(arm,out):
    key='rest_windows_'+arm
    end=out/'full-v2'/(key+'.json')
    if end.exists():return end
    for i in range(7,0,-1):
        interim=out/'interim/rest'/(key+'_'+str(i)+'.json')
        if interim.exists():return interim


def compare(arm,path,out=OUT):
    info=read(path)
    s,t=info['time_ms']
    n=(t-s)//500
    if (info['arm']!=arm or info['bin_ms']!=500 or s!=REST_BG or n not in range(1,9)
        or t!=s+500*n or info['interim']!=(n<8)):raise ValueError('Misidentified window')
    ra=out/'archive'/('rest_windows_'+arm+'.json')
    ref=read(ra)
    source=read(out/'archive'/('rest_'+arm+'.json'))
    if (ref['arm']!=arm or ref['time_ms']!=[REST_BG,REST_END] or not source['verified_whole_file']
        or ref['interim']):raise ValueError('Unverified archive')
    full=None
    if not info['interim']:
        full=read(out/'full-v2'/('rest_'+arm+'.json'))
        if full['arm']!=arm or full['duration_ms']!=4000 or full['threshold_mV']!=-20 or (
              full['hashes']!=info['provenance']['hashes']):raise ValueError('Missing validation')
    result={}
    with np.load(path.with_suffix('.npz')) as current,np.load(ra.with_suffix('.npz')) as archived:
        for p in POP:
            count=len(ids_for(p))
            a,b=archived[p],current[p]
            if a.shape!=(count,8) or b.shape!=(count,n):raise ValueError('Population changed')
            check(stats(a),source['rate'][p])
            check(stats(a[:,:1]),source['initial500'][p])
            check(stats(b),info['by_population'][p]['whole'])
            if full:
                check(stats(b),full['rate'][p])
                check(stats(b[:,:1]),full['initial500'][p])
            for j in range(n):
                check(stats(a[:,j:j+1]),ref['by_population'][p]['window'][j])
                check(stats(b[:,j:j+1]),info['by_population'][p]['window'][j])
            def matched(x,y):
                refv,obs=stats(a[:,x:y]),stats(b[:,x:y])
                return dict(population=POP[p],from_ms=s+500*x,to_ms=s+500*y,bsb=refv,full_v2=obs,
                            delta_mean_Hz=obs['mean']-refv['mean'],delta_SD_Hz=obs['SD']-refv['SD'])
            result[p]=dict(whole=matched(0,n),windows=[matched(j,j+1) for j in range(n)])
    return dict(bins=n,arm=arm,provenance=info['provenance'],reference=ref['provenance'],
                interim=info['interim'],metrics=result)


def export(out=OUT,md=HERE/'REST.md'):
    runs={arm:compare(arm,p,out) for arm in CONDITIONS if (p:=files(arm,out))}
    if not runs:raise ValueError('No complete background bin')
    if len(runs)==2:
        a,b=[r['provenance'] for r in runs.values()]
        if a['hashes']!=b['hashes'] or a['mf_hash']!=b['mf_hash']:raise ValueError('Mismatched arms')
    complete=len(runs)==2 and not any(r['interim'] for r in runs.values())
    label='完整四秒' if complete else '阶段性记录'
    lines=['# 4 Hz 背景放电复核 · '+label,'',
        '所有频率均为 Hz。按 117 根 MF、28,615 个 GrC 和 70 个 GoC 分别计数，包括静默单位。标准差描述同一时窗内不同细胞或纤维之间的差异。MF 是实际送入的事件序列。','',
        'BSB 使用[作者的原始四秒振荡数据](https://doi.org/10.5281/zenodo.7231187)中相同的时间段。模型与作者各自使用独立随机实现。模型的两组使用相同的输入。论文正文取感觉记录中刺激前的半秒，另见[原始窗口核对](ARCHIVE.md)。','']
    if not complete:
        lines+=['**仅纳入已核对的完整半秒时段。** 统计从第 4000 毫秒开始，不以早期片段推算剩余时间的结果。两组只有在覆盖时长相同时才适合直接对比。','']
    rows=[]
    for arm,r in runs.items():
        n=r['bins']
        lines+=[f"## {CONDITIONS[arm]}组，{REST_BG} 至 {REST_BG+n*500} 毫秒",'',
               '|群体|full-v2 均值|标准差|BSB 均值|标准差|均值之差|full-v2 静默数|BSB 静默数|',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        for p,code in POP.items():
            block=r['metrics'][p]
            whole=block['whole']
            x,y=whole['full_v2'],whole['bsb']
            lines+=[f"|{code}|{x['mean']:.3f}|{x['SD']:.3f}|{y['mean']:.3f}|{y['SD']:.3f}|{whole['delta_mean_Hz']:+.3f}|{x['silent']:,}|{y['silent']:,}|"]
            for k,records in [('cumulative',[whole]),('bin',block['windows'])]:
                for obj in records:
                    rows.append(dict(condition=arm,window=k,population=code,start_ms=obj['from_ms'],stop_ms=obj['to_ms'],
                        **{member+'_'+key:v for member in ['full_v2','bsb'] for key,v in obj[member].items()}))
        lines+=['']
    lines+=['均值之差用 full-v2 减去 BSB。同一组内各半秒时间段按事件时间归箱，未将它们当作独立网络。','',
           '[逐窗数据](results/rest_comparison.csv) · [输入和版本](results/rest_comparison.json) · [判读方法](PROTOCOL.md) · [实验进度](STATUS.md)','']
    write_result(out/'rest_comparison.json',dict(complete=complete,conditions=runs))
    with (out/'rest_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md.with_suffix('.md.partial').write_text('\n'.join(lines),encoding='utf8')
    md.with_suffix('.md.partial').replace(md)
    print('\n'.join(x for x in lines if x.startswith(('##','|MF','|GrC','|GoC'))))


if __name__=='__main__':export()
