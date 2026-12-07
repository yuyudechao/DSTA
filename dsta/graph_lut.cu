#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

template <typename T>
__global__ void bilinear(int rows, int tables, int nx, int ny,
                         const T *xs, const T *ys, const T *values, const int64_t *sizes,
                         const int64_t *ids, const T *slew, const T *cap,
                         T *out, T *ds, T *dc) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= rows) return;
  const int64_t id = ids[k];
  if (id < 0 || id >= tables) {
    out[k] = NAN;
    if (ds) ds[k] = dc[k] = NAN;
    return;
  }
  const T *x = xs + id * nx, *y = ys + id * ny;
  int i = 0, j = 0;
  while (i < sizes[2*id] && slew[k] >= x[i+1]) ++i;
  while (j < sizes[2*id+1] && cap[k] >= y[j+1]) ++j;
  const T hx = x[i+1] - x[i], hy = y[j+1] - y[j];
  const T u = (slew[k] - x[i]) / hx, v = (cap[k] - y[j]) / hy;
  const T *z = values + (id * nx + i) * ny + j;
  const T left = z[0] + (z[1] - z[0]) * v;
  const T right = z[ny] + (z[ny+1] - z[ny]) * v;
  const T value = left + (right-left) * u;
  out[k] = value > 0 ? value : T(0);
  if (ds) {
    ds[k] = value > 0 ? (right-left)/hx : T(0);
    dc[k] = value > 0 ? ((1-u)*(z[1]-z[0]) + u*(z[ny+1]-z[ny]))/hy : T(0);
  }
}

template<typename T>
void launch(int n, int nt, int nx, int ny, const void *xs, const void *ys, const void *z,
            const int64_t *sizes, const int64_t *ids, const void *x, const void *y,
            void *out, void *ds, void *dc, cudaStream_t stream) {
  bilinear<<<(n+255)/256,256,0,stream>>>(n,nt,nx,ny,static_cast<const T*>(xs),
      static_cast<const T*>(ys),static_cast<const T*>(z),sizes,ids,static_cast<const T*>(x),
      static_cast<const T*>(y),static_cast<T*>(out),static_cast<T*>(ds),static_cast<T*>(dc));
}

extern "C" int graph_lut(int fp64, int n, int nt, int nx, int ny, const void *xs,
                        const void *ys, const void *z, const int64_t *sizes, const int64_t *ids,
                        const void *x, const void *y, void *out, void *ds, void *dc, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  if (fp64) launch<double>(n,nt,nx,ny,xs,ys,z,sizes,ids,x,y,out,ds,dc,stream);
  else launch<float>(n,nt,nx,ny,xs,ys,z,sizes,ids,x,y,out,ds,dc,stream);
  return cudaGetLastError();
}
