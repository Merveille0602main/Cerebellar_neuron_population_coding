// Forward-only Hines solve for a fixed tree with a batch of independent cells.
// Each warp owns one complete cable system. A parent is reduced by one lane,
// avoiding atomic updates when multiple branches share an attachment point.
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using F2 = ffi::BufferR2<ffi::F64>;
using I1 = ffi::BufferR1<ffi::S32>;
using R2 = ffi::ResultBufferR2<ffi::F64>;

__global__ void tree_solve(const double* __restrict__ diags, const double* __restrict__ rhs,
                           const double* __restrict__ lower, const double* __restrict__ upper,
                           const int* __restrict__ packed, double* __restrict__ y,
                           int count, int n, int coeff_stride) {
  extern __shared__ double scratch[];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= count) return;
  double* d = scratch + (2 * n) * warp;
  double* v = d + n;
  const int k = row * n;
  lower += row * coeff_stride;
  upper += row * coeff_stride;
  for (int i = lane; i < n; i += 32) {
    d[i] = diags[k+i];
    v[i] = rhs[k+i];
  }
  __syncwarp();
  const int levels = packed[0];
  const int groups = packed[1];
  const int* level = packed + 2;
  const int* parent = level + levels+1;
  const int* offsets = parent + groups;
  const int* children = offsets + groups+1;
  for (int t = 0; t < levels; ++t) {
    for (int j = level[t] + lane; j < level[t+1]; j += 32) {
      const int p = parent[j];
      double a = d[p], b = v[p];
      for (int h = offsets[j]; h < offsets[j+1]; ++h) {
        const int c = children[h];
        const double f = upper[c] / d[c];
        a -= lower[c]*f;
        b -= v[c]*f;
      }
      d[p] = a;
      v[p] = b;
    }
    __syncwarp();
  }
  // Reverse the same levels. All parents used here are solved.
  if (lane == 0) v[0] /= d[0];
  __syncwarp();
  for (int t = levels-1; t >= 0; --t) {
    for (int h = offsets[level[t]] + lane; h < offsets[level[t+1]]; h += 32) {
      const int c = children[h], p = children[n-2+h];
      v[c] = (v[c] - lower[c]*v[p]) / d[c];
    }
    __syncwarp();
  }
  for (int i = lane; i < n; i += 32) y[k+i] = v[i];
}

ffi::Error solve_tree(cudaStream_t stream, F2 diags, F2 rhs, F2 lower, F2 upper,
                      I1 packed, R2 result) {
  const auto shape = diags.dimensions();
  int rows = shape[0], n = shape[1], m = lower.dimensions()[0];
  if (rows < 1 || n < 3 || n > 2000 || (m != 1 && m != rows) ||
      rhs.dimensions()[0] != rows || rhs.dimensions()[1] != n ||
      lower.dimensions()[1] != n || upper.dimensions()[0] != m ||
      upper.dimensions()[1] != n || result->dimensions()[0] != rows ||
      result->dimensions()[1] != n || packed.dimensions()[0] < 2*(n-2)+6) {
    return ffi::Error::InvalidArgument("Unexpected dimensions for tree solve");
  }
  int warps = (n <= 256 && rows > 128) ? 4 : 1;
  const int sh_bytes = warps * n * 2 * sizeof(double);
  tree_solve<<<(rows+warps-1)/warps,warps*32,sh_bytes,stream>>>(
    diags.typed_data(),rhs.typed_data(),lower.typed_data(),upper.typed_data(),
    packed.typed_data(),result->typed_data(),rows,n,m==1 ? 0 : n);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(BsbTreeSolve, solve_tree, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F2>().Arg<F2>()
    .Arg<F2>().Arg<F2>().Arg<I1>().Ret<F2>(),
    {ffi::Traits::kCmdBufferCompatible});

// In the GrC almost every level consists of one long axon. Assign one cell
// per lane and use a transposed batch so adjacent lanes access adjacent data.
// Accumulate in registers through consecutive runs along a single cable.
__global__ void thin_tree(const double* __restrict__ d, const double* __restrict__ r,
                          const double* __restrict__ lower, const double* __restrict__ upper,
                          const int* __restrict__ layout, double* __restrict__ factor,
                          double* __restrict__ y, int rows, int n) {
  const int cell = blockIdx.x*blockDim.x + threadIdx.x;
  if (cell >= rows) return;
  const int* nodes = layout;
  const int* parent = nodes + (n-1);
  const int* other = parent + (n-1);
  const int* list = other + n;
  double fd = 0.0, fv = 0.0;
  int prev = -1;
  for (int t=0; t<n-1; ++t) {
    const int c=nodes[t], k=c*rows+cell;
    double a=d[k], b=r[k];
    for (int q=other[c]; q<other[c+1]; ++q) {
      int j=list[q], s=j*rows+cell;
      if (j == prev) {
        a+=fd;
        b+=fv;
      } else {
        a+=upper[j]*factor[s];
        b-=upper[j]*y[s];
      }
    }
    const double inv=1.0/a;
    const double z=b*inv;
    const double w=-lower[c]*inv;
    factor[k]=w;
    y[k]=z;
    fd=upper[c]*w;
    fv=-upper[c]*z;
    prev=c;
  }
  double last=y[cell];
  for (int t=n-3; t>=0; --t) {
    const int c=nodes[t], p=parent[c], k=c*rows+cell;
    const double z=y[k]+factor[k]*(p==prev ? last : y[p*rows+cell]);
    y[k]=z;
    prev=c;
    last=z;
  }
  y[(n-1)*rows+cell]=r[(n-1)*rows+cell];
  factor[(n-1)*rows+cell]=0.0;
}

ffi::Error solve_thin(cudaStream_t stream, F2 diags, F2 rhs, F2 lower, F2 upper,
                      I1 packed, R2 factor, R2 result) {
  const auto shape = diags.dimensions();
  int n = shape[0], rows = shape[1];
  if (rows<1 || n<3 || n>2000 || lower.dimensions()[0]!=1 || upper.dimensions()[0]!=1 ||
      rhs.dimensions()[0]!=n || rhs.dimensions()[1]!=rows ||
      lower.dimensions()[1]!=n || upper.dimensions()[1]!=n ||
      factor->dimensions()[0]!=n || factor->dimensions()[1]!=rows ||
      result->dimensions()[0]!=n || result->dimensions()[1]!=rows ||
      packed.dimensions()[0]!=4*n-4) return ffi::Error::InvalidArgument("Thin cable shape");
  thin_tree<<<(rows+127)/128,128,0,stream>>>(diags.typed_data(),rhs.typed_data(),
    lower.typed_data(),upper.typed_data(),packed.typed_data(),factor->typed_data(),
    result->typed_data(),rows,n);
  cudaError_t status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(BsbThinSolve, solve_thin, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F2>().Arg<F2>()
    .Arg<F2>().Arg<F2>().Arg<I1>().Ret<F2>().Ret<F2>(),
    {ffi::Traits::kCmdBufferCompatible});
