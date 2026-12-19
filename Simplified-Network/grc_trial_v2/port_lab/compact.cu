// PF updates run only on retained sites. No distal ionic work for a history load.
#include <cuda_runtime.h>
#include <cmath>
#include "xla/ffi/api/ffi.h"
#include "mechanisms.cuh"
#include "compact.cuh"
namespace ffi=xla::ffi;
using F=ffi::BufferR2<ffi::F64>;
using L=ffi::BufferR1<ffi::S32>;
using R=ffi::ResultBufferR2<ffi::F64>;
static bool shape(F a,int ch,int n){
  return a.dimensions()[0]==ch && a.dimensions()[1]==n;
}
static ffi::Error update(cudaStream_t s,F v,F w,F x,F pf,L idx,R y,R next,R a,R b) {
  int n=v.dimensions()[1],count=idx.dimensions()[0];
  if(n<=0||n>100000||count<1||count>50*n||!shape(v,64,n)||!shape(w,64,n)||
      !shape(x,410,n)||!shape(pf,30,count)||!shape(*y,410,n)||!shape(*next,30,count)||
      !shape(*a,64,n)||!shape(*b,64,n))return ffi::Error::InvalidArgument("Bad active PF input");
  double *A=a->typed_data(),*B=b->typed_data();
  auto err=cudaMemsetAsync(A+n*14,0,50*n*sizeof(double),s);
  if(err==cudaSuccess)err=cudaMemsetAsync(B+n*14,0,50*n*sizeof(double),s);
  if(err!=cudaSuccess)return ffi::Error::Internal(cudaGetErrorString(err));
  proximal(s,n,v.typed_data(),w.typed_data(),x.typed_data(),y->typed_data(),A,B);
  indexed_pf<<<(count+127)/128,128,0,s>>>(count,idx.typed_data(),v.typed_data(),w.typed_data(),
                                      pf.typed_data(),next->typed_data(),A,B);
  err=cudaGetLastError();
  return err==cudaSuccess?ffi::Error::Success():ffi::Error::Internal(cudaGetErrorString(err));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(GrCActive,update,ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<L>().Ret<F>().Ret<F>().Ret<F>().Ret<F>(),
    {ffi::Traits::kCmdBufferCompatible});
