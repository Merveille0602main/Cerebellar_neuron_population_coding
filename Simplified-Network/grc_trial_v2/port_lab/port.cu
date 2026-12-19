// Fixed, folded GrC. Algebraically condense the entire distal PF before
// touching any retained row. No added CVs. Back-substitute into private
// state coordinates after the retained voltages have been solved.
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"
namespace ffi=xla::ffi;
using F=ffi::BufferR2<ffi::F64>;
using M=ffi::BufferR1<ffi::S32>;
using R=ffi::ResultBufferR2<ffi::F64>;
constexpr int n=124; // 123 real rows, one BrainCell sentinel
constexpr int live=n-1;
constexpr int core=4*n-4;

__global__ void port_hines(int batch,int stride,const int* __restrict__ meta,
      const double* __restrict__ d, const double* __restrict__ rhs,
      const double* __restrict__ lo,const double* __restrict__ up,
      double* __restrict__ f,double* __restrict__ z,double* __restrict__ law,
      const double* __restrict__ supplied) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=batch)return;
    const int *order=meta, *pa=order+live, *ptr=pa+live, *ch=ptr+n;
    const int length=meta[core+j];
    const int offset=stride==1?0:j;
    // Each tail row has precisely one parent and at most one child.
    // V_i = f_i * V_parent + z_i. fd and fv are its contributions
    // to the parent diagonal and right-hand side.
    double fd=0.,fv=0.,stamp=0.;
    const bool reduced=supplied!=nullptr && supplied[j]>0.;
    for(int t=0;!reduced && t<length;++t){
        int c=order[t], ix=c*batch+j, a=c*stride+offset;
        double inv=1./(d[ix]+fd);
        double w=-lo[a]*inv, b=(rhs[ix]+fv)*inv;
        f[ix]=w; z[ix]=b;
        stamp=up[a];
        fd=stamp*w;
        fv=-stamp*b;
    }
    // Law in the units of the endpoint equation. Multiplying both coefficients
    // by C_port/dt gives nS and pA. The original d already contains -stamp.
    if(reduced)stamp=up[order[length-1]*stride+offset];
    const double Y=reduced?supplied[batch+j]:fd-stamp;
    const double J=reduced?supplied[2*batch+j]:-fv;
    law[j]=Y;
    law[batch+j]=J;
    int last=order[length-1];
    // Proximal problem, including the port at t=length. Remove the bare
    // half-edge contribution from d and insert the condensed load once.
    for(int t=length;t<live;++t){
        int c=order[t], ix=c*batch+j, a=c*stride+offset;
        double D=d[ix], H=rhs[ix];
        if(t==length) {
            D=(D+stamp)+Y;
            H-=J;
        } else {
            for(int q=ptr[c];q<ptr[c+1];++q) {
                int child=ch[q], childix=child*batch+j;
                if(child==last){
                    D+=fd;
                    H+=fv;
                }else{
                    double edge=up[child*stride+offset];
                    D+=edge*f[childix];
                    H-=edge*z[childix];
                }
            }
        }
        const double inv=1./D, w=-lo[a]*inv, b=H*inv;
        z[ix]=b; f[ix]=w;
        fd=up[a]*w; fv=-up[a]*b;
        last=c;
    }
    double v=z[j];
    for(int t=live-2;t>=length;--t){
        int c=order[t], p=pa[c], ix=c*batch+j;
        v=z[ix]+f[ix]*(p==last?v:z[p*batch+j]);
        z[ix]=v;
        last=c;
    }
    // The proximal solve is complete. The recovered tail only affects the
    // next timestep via the original voltage and ionic state update.
    for(int t=length-1;t>=0;--t){
        int ix=order[t]*batch+j;
        if(reduced){ f[ix]=0.; v=-65.; }
        else v=z[ix]+f[ix]*v;
        z[ix]=v;
    }
    z[live*batch+j]=rhs[live*batch+j];
    f[live*batch+j]=0.;
}

static ffi::Error solve(cudaStream_t s,F d,F rhs,F lo,F up,M layout,F supplied,R f,R z,R law) {
    int batch=d.dimensions()[1],stride=lo.dimensions()[1];
    if(batch<=0||batch>100000||(stride!=1&&stride!=batch)||
       d.dimensions()[0]!=n || rhs.dimensions()[0]!=n || rhs.dimensions()[1]!=batch ||
       up.dimensions()[0]!=n || up.dimensions()[1]!=stride || lo.dimensions()[0]!=n ||
       layout.dimensions()[0]!=core+batch || f->dimensions()[0]!=n || f->dimensions()[1]!=batch ||
       supplied.dimensions()[0]!=3 || supplied.dimensions()[1]!=batch ||
       z->dimensions()[0]!=n || z->dimensions()[1]!=batch ||
       law->dimensions()[0]!=2 || law->dimensions()[1]!=batch)
       return ffi::Error::InvalidArgument("Unexpected GrC one-port layout");
    port_hines<<<(batch+127)/128,128,0,s>>>(batch,stride,layout.typed_data(),d.typed_data(),
        rhs.typed_data(),lo.typed_data(),up.typed_data(),f->typed_data(),z->typed_data(),law->typed_data(),
        supplied.typed_data());
    auto err=cudaGetLastError();
    return err==cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(err));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(GrCPort,solve,ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<M>().Arg<F>().Ret<F>().Ret<F>().Ret<F>(),
    {ffi::Traits::kCmdBufferCompatible});
