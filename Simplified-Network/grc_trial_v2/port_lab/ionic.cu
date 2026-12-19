// Algebraically specialized active-support updates for one immutable GrC layout.
#include <cuda_runtime.h>
#include <cmath>
#include "xla/ffi/api/ffi.h"
#include "mechanisms.cuh"
namespace ffi = xla::ffi;
using F2 = ffi::BufferR2<ffi::F64>;
using R2 = ffi::ResultBufferR2<ffi::F64>;
static inline bool ok(const F2& x, int dim, int n) {
  return x.dimensions()[0]==dim && x.dimensions()[1]==n;
}
static inline ffi::Error last_status() {
  auto code=cudaGetLastError();
  return code==cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(code));
}
static ffi::Error begin(cudaStream_t stream, F2 w, F2 x, R2 a, R2 b) {
  int n=w.dimensions()[1];
  if (n<1 || n>100000 || !ok(w,64,n)|| !ok(x,nPacked,n)||!ok(*a,64,n)||!ok(*b,64,n))
    return ffi::Error::InvalidArgument("Invalid calibrated GrC reset");
  launch<false>(stream,n,nullptr,w.typed_data(),x.typed_data(),nullptr,a->typed_data(),b->typed_data());
  return last_status();
}
static ffi::Error update(cudaStream_t stream, F2 v, F2 w, F2 x, R2 y, R2 a, R2 b) {
  int n=w.dimensions()[1];
  if(n<1 || n>100000 || !ok(v,64,n)||!ok(w,64,n)||!ok(x,nPacked,n)||
      !ok(*y,nPacked,n)||!ok(*a,64,n)||!ok(*b,64,n))
    return ffi::Error::InvalidArgument("Invalid calibrated GrC update");
  launch<true>(stream,n,v.typed_data(),w.typed_data(),x.typed_data(),y->typed_data(),a->typed_data(),b->typed_data());
  return last_status();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(GrCStart,begin,ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F2>().Arg<F2>().Ret<F2>().Ret<F2>(),
    {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(GrCStep,update,ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F2>().Arg<F2>().Arg<F2>().Ret<F2>().Ret<F2>().Ret<F2>(),
    {ffi::Traits::kCmdBufferCompatible});
