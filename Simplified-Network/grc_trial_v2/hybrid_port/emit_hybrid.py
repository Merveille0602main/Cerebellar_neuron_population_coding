"""Generate the actual calibrated PF updates. A skip uses only a causal extrapolation and current readout."""
from pathlib import Path
import json,sys
from emit_step import digest,kernel

def generate(graph,folder,out):
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((folder/'layout.json').read_text())
    assert digest(graph)==meta['source_sha'] and digest(folder/'mechanisms.cuh')==meta['generated_sha']
    m=json.loads(graph.read_text())
    r=meta['regions']['pf'].copy()
    assert (r['offset'],r['lo'],r['hi'],len(r['fields']))==(410,14,64,30)
    r.update(offset=0,hi=15)
    tag={.025:'step25',.0125:'step125'}[meta['dt_ms']]
    full=kernel(m,'pf',14,r,tag)
    read=kernel(m,'pf',14,r,'initial')
    for k in range(15,64):
        assert kernel(m,'pf',k,r,tag)==full and kernel(m,'pf',k,r,'initial')==read
    # Reads on the predicted steps must use the new state, not the start of the interval.
    read=read.replace('x[','y[')
    text="""// Auto-generated calibrated ion equations.
__global__ void update_pf(int cells,const int* slots,const double* v,const double* w,
    const double* x,const double* x1,const double* x2,const double* skip,
    double* y,double* a,double* b) {
#ifdef __CUDA_ARCH__
  int j=blockIdx.x*blockDim.x+threadIdx.x, n=50*cells;
  if(j>=n)return;
  int p=slots[j], point=p<0?-p-1:p;
  bool approximate=(p<0 && skip[point%cells]>0.);
  p=point;
  if(approximate){
    #pragma unroll
    for(int q=0;q<30;++q){
        int t=q*n+j;
        // x_new = x + (x - x1) + (x - 2*x1 + x2).
        y[t]=x[t]+(x[t]-x1[t])+((x[t]-x1[t])-(x1[t]-x2[t]));
    }
"""+read+"""
  } else {
"""+full+"""
  }
#endif
}
static inline void front(cudaStream_t stream,int n,const double* v,const double* w,
                          const double* x,double* y,double* a,double* b) {
"""
    for key,info in meta['regions'].items():
        if key=='pf':continue
        width=info['hi']-info['lo']
        text+=f'  region_{key}<true><<<({width}*n+127)/128,128,0,stream>>>(n,v,w,x,y,a,b);\n'
    text+='}\n'
    (out/'hybrid.cuh').write_text(text)
    print('hybrid',meta['dt_ms'],digest(out/'hybrid.cuh'),flush=True)

if __name__=='__main__':generate(*[Path(x) for x in sys.argv[1:]])
