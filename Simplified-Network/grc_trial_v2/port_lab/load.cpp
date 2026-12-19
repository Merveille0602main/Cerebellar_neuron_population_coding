// Independent, causal voltage-clamp test of the distal folded PF one-port.
// At no time does the solver see the reference current or any distal trace.
#include <algorithm>
#include <cmath>
#include "single.h"

struct Tail {
    struct Site {
        double v, state[fields], a,b,lambda,eta;
    };
    Site s[50];
    int m;
    double left, internal, cap, dt;
    double Y, J;
    void reset(const double* init,double v) {
        for(int i=0;i<m;++i){
            Site& r=s[i];
            r.v=v;
            std::copy(init,init+fields,r.state);
            read_local(&r.v,r.state,&r.a,&r.b);
        }
    }
    // Absorb the sealed tip and every distal row into one boundary law.
    // mV, ms, pF, nS, pA. a,b linearize the inward membrane rate in mV/ms.
    void prepare() {
        const double mass=cap/dt;
        for(int i=m-1;i>=0;--i){
            Site& r=s[i];
            double gl=(i==0?left:internal);
            double gnext=(i+1<m?internal:0.);
            double d=mass-cap*r.a+gl+gnext;
            double h=mass*r.v+cap*r.b;
            if(i+1<m){
                d-=gnext*s[i+1].lambda;
                h+=gnext*s[i+1].eta;
            }
            r.lambda=gl/d;
            r.eta=h/d;
        }
        Y=left*(1.-s[0].lambda);
        J=-left*s[0].eta;
    }
    // Only the new *port* voltage is required, once, after solving the prefix.
    void commit(double port) {
        for(int i=0;i<m;++i){
            Site& r=s[i];
            double w=r.lambda*port+r.eta;
            advance_local(&r.v,&w,r.state,r.state,&r.a,&r.b);
            r.v=w;
            port=w;
        }
    }
};

extern "C" int run_load(int length,int ncases,int m,double g0,double g,double c,double dt,
        const double *init,const double *volts,double *out) {
    if(m<1 || m>50 || ncases<=0 || length<2 || !(dt>0. && g0>0. && g>0. && c>0.))return -1;
    int bad=0;
    #pragma omp parallel for schedule(static) reduction(|:bad)
    for(int j=0;j<ncases;++j) {
        Tail p;
        p.m=m; p.left=g0; p.internal=g; p.cap=c; p.dt=dt;
        p.reset(init,-65.);
        for(int t=1;t<length;++t){
            p.prepare();
            const int k=j*length+t;
            double v=volts[k];
            double i=p.Y*v+p.J;
            p.commit(v);
            double *z=out+5*(j*(length-1)+t-1);
            z[0]=i; z[1]=p.s[0].v; z[2]=p.s[m-1].v; z[3]=p.Y; z[4]=p.J;
            if(!std::isfinite(i) || !std::isfinite(z[2]))bad=1;
        }
    }
    return bad;
}
