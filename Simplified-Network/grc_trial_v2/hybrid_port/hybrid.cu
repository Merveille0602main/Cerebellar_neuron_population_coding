// Fixed-profile forward dynamics. The terminal state is periodically approximated in time.
// Slots are signed indices into the physical voltage array. Negative encodes tail only.
#include <cuda_runtime.h>
#include <cmath>
#include "xla/ffi/api/ffi.h"
#include "mechanisms.cuh"
#include "hybrid.cuh"
namespace ffi=xla::ffi;
using F=ffi::BufferR2<ffi::F64>;
using S=ffi::BufferR1<ffi::F64>;
using L=ffi::BufferR1<ffi::S32>;
using R=ffi::ResultBufferR2<ffi::F64>;
static bool shape(F a,int m,int n){return a.dimensions()[0]==m && a.dimensions()[1]==n;}
static ffi::Error update(cudaStream_t s,F v,F w,F x,F x1,F x2,S skip,L keys,R y,R a,R b){
    int n=v.dimensions()[1];
    if(n<1||n>100000||!shape(v,64,n)||!shape(w,64,n)||!shape(x,1910,n)||
      !shape(x1,1910,n)||!shape(x2,1910,n)||skip.dimensions()[0]!=n||keys.dimensions()[0]!=50*n||
      !shape(*a,64,n)||!shape(*b,64,n)||!shape(*y,1910,n))
        return ffi::Error::InvalidArgument("Invalid adaptive port arrays");
    double *A=a->typed_data(),*B=b->typed_data(),*Y=y->typed_data();
    int offset=410*n;
    front(s,n,v.typed_data(),w.typed_data(),x.typed_data(),Y,A,B);
    update_pf<<<(50*n+127)/128,128,0,s>>>(n,keys.typed_data(),v.typed_data(),w.typed_data(),
        x.typed_data()+offset,x1.typed_data()+offset,x2.typed_data()+offset,skip.typed_data(),Y+offset,A,B);
    auto err=cudaGetLastError();
    return err==cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(err));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(GrCHybrid,update,ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<S>().Arg<L>().Ret<F>().Ret<F>().Ret<F>(),
    {ffi::Traits::kCmdBufferCompatible});
