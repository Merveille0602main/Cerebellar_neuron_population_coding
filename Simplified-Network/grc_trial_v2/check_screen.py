"""Require the padded development screen to reproduce three standalone grids."""
from compare import Path, np, json, read, argparse, OUT
import csv


def check_screen(screen,development,out):
    out.mkdir(exist_ok=True,parents=True)
    data=json.loads((screen/'screen.json').read_text())['models']
    summary={}
    for m in ['ref','cut21','taper13x6']:
        meta,x=read(development,'dev_0.025_'+m)
        y=np.load(screen/('check_'+m+'.npy'),mmap_mode='r')
        assert meta['input_sha256']==data[m]['input_sha256']
        a,b=[(z[:-1,:,:21]<-20.)&(z[1:,:,:21]>=-20.) for z in (x,y)]
        diff=abs(x-y)
        summary[m]=dict(max_abs_mV=float(diff[:,:,:21].max()),max_abs_mM=float(diff[:,:,21:].max()),
                        event_tick_mismatch=int((a!=b).sum()))
    records=[]
    for m,res in data.items():
        ticks=res['detector_ticks_when_counts_match']
        records.append(dict(model=m,cv=res['cv'],passed=res['passed'],passing_cases=res['n_passed'],
                  max_abs_ms=res['maxima']['max_event_error_ms'],max_tick=ticks['worst'],
                  same_tick=ticks['same'],paired_events=ticks['total'],worst=res['worst_case']['max_event_error_ms']))
    with (out/'grid.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(sorted(records,key=lambda x:x['cv']))
    (out/'cross_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)
    for item in summary.values():
        if item['event_tick_mismatch'] or item['max_abs_mV']>1.e-4 or item['max_abs_mM']>1.e-7:
            raise ValueError('Screen differs from true grid. Use only direct validation.')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--screen',type=Path,required=True)
    cli.add_argument('--development',type=Path,default=OUT/'raw')
    cli.add_argument('--out',type=Path,default=OUT/'screen')
    args=cli.parse_args()
    check_screen(args.screen,args.development,args.out)
