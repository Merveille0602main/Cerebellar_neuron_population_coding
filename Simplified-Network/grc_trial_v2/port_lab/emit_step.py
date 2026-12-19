"""Specialize recorded, elementwise BrainCell JAX equations at six CV types.

Only pointwise primitives and scalar constant lookups are accepted. Off-mask
states are opaque (not assumed zero). An output referencing one fails generation.
Inactive, initially empty Ca buffers and free Mg are omitted *only* after
checking that the update maps each to its initial value independently of all
remaining states. No spatial, temporal or voltage interpolation is used.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import math
import operator
import json
import argparse
import numpy as np

# Preserve even the one-ulp diameter differences in shell geometry on AA[5].
REGIONS={'soma':(0,1),'dend':(1,5),'hillock':(5,6),'ais':(6,7),'aa':(7,12),
         'aa5':(12,13),'aa6':(13,14),'pf':(14,64)}
STATIC={'ca.mg','ca.BTC','ca.BTC_ca','ca.DMNPE','ca.DMNPE_ca','ca.Buff1','ca.Buff1_ca'}
BIN={'add':('+',operator.add),'mul':('*',operator.mul),'sub':('-',operator.sub),'div':('/',operator.truediv),
     'lt':('<',operator.lt),'le':('<=',operator.le),'gt':('>',operator.gt),'eq':('==',operator.eq),'ne':('!=',operator.ne)}
FUNC={'expm1':math.expm1,'log':math.log,'exp':math.exp,'abs':abs,'max':max,'min':min,'pow':math.pow,'neg':operator.neg}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fmt(v):
    x=float(v)
    if not math.isfinite(x):raise ValueError(v)
    return repr(x)


class Graph:
    def __init__(self):
        self.items=[]
        self.key={}
    def entry(self,key):
        if key not in self.key:
            self.key[key]=len(self.items)
            self.items.append(key)
        return self.key[key]
    def var(self,x):
        return self.entry(('arg',x))
    def const(self,x):
        return self.entry(('const',float(x)))
    def constant(self,k):
        tag,arg=self.items[k]
        return arg if tag=='const' else None
    def eq(self,op,ids):
        c=[self.constant(i) for i in ids]
        if op=='add_any':op='add'
        if op=='select_n':
            if c[0] is not None:return ids[1+int(bool(c[0]))]
            if ids[1]==ids[2]:return ids[1]
        elif op not in BIN and op not in FUNC:raise ValueError(op)
        elif all(x is not None for x in c):
            try:
                y=BIN[op][1](*c) if op in BIN else FUNC[op](*c)
                if math.isfinite(y):return self.const(y)
            except (ArithmeticError,ValueError):pass
        if op in ('mul','div') and c[0]==0:return self.const(0)
        if op=='mul' and c[1]==0:return self.const(0)
        if op=='mul' and c[0]==1:return ids[1]
        if op in ('mul','div') and c[1]==1:return ids[0]
        if op in ('add','sub') and c[1]==0:return ids[0]
        if op=='add' and c[0]==0:return ids[1]
        if op in ('mul','add'):ids=sorted(ids)
        if op=='pow' and c[1] in (2,3,4):
            square=self.eq('mul',[ids[0],ids[0]])
            return square if c[1]==2 else self.eq('mul',[square,ids[0] if c[1]==3 else square])
        return self.entry((op,tuple(ids)))
    def emit(self,outputs):
        lines=[]
        defined={}
        def expr(i):
            if i in defined:return defined[i]
            op,src=self.items[i]
            if op=='const':return fmt(src)
            if op=='arg':
                if src.startswith('dead_'):raise RuntimeError(f'Off-support dependency: {src}')
                formula=src
            else:
                args=list(map(expr,src))
                if op in BIN:formula='('+args[0]+' '+BIN[op][0]+' '+args[1]+')'
                elif op=='neg':formula='(-'+args[0]+')'
                elif op=='select_n':formula=f'({args[0]} ? {args[2]} : {args[1]})'
                else:
                    f={'min':'fmin','max':'fmax','abs':'fabs'}.get(op,op)
                    formula=f+'('+', '.join(args)+')'
            name='t'+str(len(defined))
            defined[i]=name
            kind='bool' if op in ('lt','le','gt','eq','ne') else 'double'
            # CUDA's constexpr evaluation can revisit a shared expression once
            # per path. Plain local temporaries preserve SSA without that cost.
            lines.append(f'  {kind} {name} = {formula};')
            return name
        writes=[f'  {dest} = {expr(i)};' for dest,i in outputs.items()]
        return '\n'.join(lines+writes)


def evaluate(g,block,site,inputs):
    slots=[]
    for node in block['nodes']:
        op,x=node[:2]
        if op=='input':out=inputs[x]
        elif op=='const':out=g.const(x[site if len(x)>1 else 0])
        elif op=='slice':
            v=block['nodes'][x[0]]
            assert v[0]=='const' and node[2]['start_indices']=='(0, 0)' and node[2]['limit_indices']=='(1, 1)'
            out=g.const(v[1][0])
        elif op in ('reshape','broadcast_in_dim','squeeze','convert_element_type'):
            if op=='convert_element_type':assert node[2]['new_dtype']=='float64'
            out=slots[x[0]]
        elif op=='integer_pow':out=g.eq('pow',[slots[x[0]],g.const(int(node[2]['y']))])
        else:out=g.eq(op,[slots[i] for i in x])
        slots.append(out)
    return [slots[i] for i in block['outputs']]


def plan(states):
    out={}
    offset=0
    for region,(lo,hi) in REGIONS.items():
        names=[]
        for key,(unit,idx,vals) in states.items():
            if lo not in idx:continue
            assert set(range(lo,hi))<=set(idx)
            if key in STATIC:
                if key!='ca.mg':assert max(map(abs,vals))==0
                continue
            names.append(key)
        out[region]=dict(offset=offset,lo=lo,hi=hi,fields=names)
        offset+=len(names)*(hi-lo)
    return out,offset


def kernel(model,region,site,desc,tag):
    lo,hi=desc['lo'],desc['hi']
    width=hi-lo
    names=desc['fields']
    prefix=desc['offset']
    def addr(name):
        return f'{prefix+names.index(name)*width} * n + j'
    g=Graph()
    state={}
    for name,(_,idx,vals) in model['states'].items():
        if name in STATIC:state[name]=g.const(vals[idx.index(site)])
        elif name in names:state[name]=g.var(f'x[{addr(name)}]')
        else:state[name]=g.var('dead_'+name)
    v,w=g.var('v[p]'),g.var('w[p]')
    results={}
    if tag!='initial':
        nxt=evaluate(g,model[tag],site,[v,w,*state.values()])
        step=dict(zip(state,nxt,strict=True))
        for name in STATIC:
            assert step[name]==state[name],(name,g.items[step[name]],g.items[state[name]])
        for name in names:
            state[name]=step[name]
            results['y['+addr(name)+']']=step[name]
    slope,drive=evaluate(g,model['read'],site,[w,*state.values()])
    results['a[p]']=slope
    results['b[p]']=drive
    return g.emit(results)


def generate(source,folder,dt):
    folder.mkdir(parents=True,exist_ok=True)
    m=json.loads(source.read_text())
    regions,nstate=plan(m['states'])
    tag={.025:'step25',.0125:'step125'}[dt]
    chunks=[]
    launches=[]
    index=np.zeros(nstate,np.float64)
    for name,r in regions.items():
        lo,hi=r['lo'],r['hi']
        for j,key in enumerate(r['fields']):
            _,ix,z=m['states'][key]
            for k in range(lo,hi):index[r['offset']+j*(hi-lo)+k-lo]=z[ix.index(k)]
        # Group only after checking every single CV for the same local algebra.
        code=kernel(m,name,lo,r,tag)
        init=kernel(m,name,lo,r,'initial')
        for site in range(lo+1,hi):
            assert kernel(m,name,site,r,tag)==code,(name,site)
            assert kernel(m,name,site,r,'initial')==init
        print(name,lo,hi,len(r['fields']),'updates',len(code.splitlines()),'read',len(init.splitlines()),flush=True)
        chunks.append(f'''
template<bool advance>
__global__ void region_{name}(int n, const double *v, const double *w, const double *x,
                               double *y, double *a, double *b) {{
#ifdef __CUDA_ARCH__
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {hi-lo} * n) return;
  int p = {lo} * n + j;
  if constexpr (advance) {{
{code}
  }} else {{
{init}
  }}
#endif
}}
''')
        launches.append(f'  region_{name}<advance><<<({hi-lo}*n + 127)/128,128,0,stream>>>(n,v,w,x,y,a,b);')
    header=f'constexpr int nPacked = {nstate};\n'+''.join(chunks)
    header+='''
template<bool advance>
static inline void launch(cudaStream_t stream, int n, const double* v, const double* w,
                          const double* x, double* y, double* a, double* b) {
'''+'\n'.join(launches)+'\n}\n'
    hpath=folder/'mechanisms.cuh'
    hpath.write_text(header)
    meta=dict(dt_ms=dt,regions=regions,init=index.tolist(),packed=nstate,source_sha=digest(source),
              generator_sha=digest(Path(__file__)),generated_sha=digest(hpath),jax=m['jax'],braincell=m['braincell'],
              omitted=sorted(STATIC),active_fields=list(m['states']))
    (folder/'layout.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('packed',nstate,'header bytes',len(header))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('graph',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--dt',type=float,default=.025,choices=(.025,.0125))
    a=p.parse_args()
    generate(a.graph,a.out,a.dt)
