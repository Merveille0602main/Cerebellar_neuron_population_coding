"""Durable event-level evidence, including unmatched trains."""
from compare import Path,read,np,json,argparse,crossings


def export(folder,out,model):
    names=[]
    ticks=[]
    offsets=[0]
    times=[]
    ids=[]
    for path in sorted(folder.glob('*_'+model+'.json')):
        meta,v=read(folder,path.stem)
        names.append(path.stem)
        for i,row in enumerate(meta['cases']):
            xx=np.array(v[:,i,:21])
            seq=crossings(xx,meta['dt_ms'],-20.)
            for j,(step,tm) in enumerate(seq):
                ids.append([path.stem,row['name'],meta['labels'][j]])
                ticks.extend(step)
                times.extend(tm)
                offsets.append(len(times))
    if len(names)!=6 or len(ids)!=235*21*2:
        raise ValueError('Incomplete bank')
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/('events_'+model+'.npz'),index=np.array(ids),
                        ticks=np.asarray(ticks,dtype=np.int32),arrival_ms=np.array(times),
                        offsets=np.asarray(offsets,dtype=np.int64))
    print('events saved',model,len(times))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--model',required=True)
    a=cli.parse_args()
    export(a.work,a.dest,a.model)
