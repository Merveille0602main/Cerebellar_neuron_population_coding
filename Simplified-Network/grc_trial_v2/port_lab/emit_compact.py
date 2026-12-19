"""Change only the storage & launch index of PF update work items."""
import json
import argparse
from pathlib import Path
from emit_step import kernel,digest


def generate(graph,folder):
    m=json.loads((folder/'layout.json').read_text())
    assert m['source_sha']==digest(graph) and m['generated_sha']==digest(folder/'mechanisms.cuh')
    model=json.loads(graph.read_text())
    r=m['regions']['pf'].copy()
    assert r['offset']==410 and len(r['fields'])==30
    r.update(offset=0,hi=15)
    tag={.025:'step25',.0125:'step125'}[m['dt_ms']]
    code=kernel(model,'pf',14,r,tag)
    for k in range(15,64):assert kernel(model,'pf',k,r,tag)==code
    src='''
__global__ void indexed_pf(int n, const int* slots, const double *v, const double *w,
                           const double *x, double *y, double *a, double *b) {
#ifdef __CUDA_ARCH__
  const int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j>=n)return;
  const int p=slots[j];
  if(p<0) {
    for(int q=0;q<30;++q)y[q*n+j]=x[q*n+j];
    return;
  }
'''+code+'''
#endif
}
static inline void proximal(cudaStream_t stream,int n,const double* v,const double* w,
                          const double* x,double* y,double* a,double* b) {
'''
    for name,reg in m['regions'].items():
        if name=='pf':continue
        width=reg['hi']-reg['lo']
        src+=f'  region_{name}<true><<<({width}*n+127)/128,128,0,stream>>>(n,v,w,x,y,a,b);\n'
    src+='}\n'
    (folder/'compact.cuh').write_text(src)
    print('indexed',digest(folder/'compact.cuh'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('graph',type=Path)
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    generate(a.graph,a.folder)
