// Experimental: approximate the two ionic rate coefficients, no cable truncation.
// No active buffer is inserted before the port. The next location always has
// interpolated coefficients. Reference voltages are allowed only inside train().
#include "load.cpp"
extern "C" int train(int cells,int nt,int nc,const double *init,const double *v,double *ab) {
    if(nc>51||nc<1||cells<1||nt<2)return -1;
    #pragma omp parallel for schedule(static)
    for(int c=0;c<cells;++c){
        for(int k=0;k<nc;++k){
            double state[fields];
            std::copy(init,init+fields,state);
            int p=c*nt*nc+k;
            read_local(v+p,state,ab+2*p,ab+2*p+1);
            for(int t=1;t<nt;++t){
                p+=nc;
                advance_local(v+p-nc,v+p,state,state,ab+2*p,ab+2*p+1);
            }
        }
    }
    return 0;
}
// Scatter samples from position 0 (directly driven boundary gate replica)
// and non-adjacent positions only. Slope and drive maps may differ.
extern "C" int sample_load(int nt,int count,int m,int rank,double g0,double g,double c,double dt,
        const double *init,const double *volts,const int *sites,const double *map,double *out) {
    if(m<1||m>50||rank<1||rank>m||count<1||nt<2||sites[0]!=0)return -1;
    for(int q=1;q<rank;++q)if(sites[q]<=1||sites[q]>m||sites[q]<=sites[q-1])return -1;
    #pragma omp parallel for schedule(static)
    for(int j=0;j<count;++j) {
        Tail p;
        p.m=m; p.left=g0; p.internal=g; p.cap=c; p.dt=dt;
        p.reset(init,-65.);
        double state[51][fields],a[51],b[51],old[51],v0=-65.;
        for(int q=0;q<rank;++q){
            std::copy(init,init+fields,state[q]);
            a[q]=p.s[0].a; b[q]=p.s[0].b; old[q]=v0;
        }
        for(int t=1;t<nt;++t){
            for(int i=0;i<m;++i){
                double A=0.,B=0.;
                for(int q=0;q<rank;++q){
                    A+=map[i*rank+q]*a[q];
                    B+=map[(i+m)*rank+q]*b[q];
                }
                p.s[i].a=A; p.s[i].b=B;
            }
            p.prepare();
            double v=volts[j*nt+t],current=p.Y*v+p.J,prev=v;
            for(int i=0;i<m;++i)prev=p.s[i].v=p.s[i].lambda*prev+p.s[i].eta;
            double *z=out+5*(j*(nt-1)+t-1);
            z[0]=current; z[1]=p.s[0].v; z[2]=p.s[m-1].v; z[3]=p.Y; z[4]=p.J;
            if(!std::isfinite(current)||!std::isfinite(prev)||fabs(prev)>400.)break;
            for(int q=0;q<rank;++q){
                double w=sites[q]==0?v:p.s[sites[q]-1].v;
                advance_local(old+q,&w,state[q],state[q],a+q,b+q);
                old[q]=w;
            }
        }
    }
    return 0;
}
