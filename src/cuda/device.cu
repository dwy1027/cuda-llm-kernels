#include "clk/cuda_kernels.h"

#include <cuda_runtime.h>
#include <stdio.h>

extern "C" int clk_cuda_available(void) {
  int n = 0;
  cudaError_t err = cudaGetDeviceCount(&n);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n > 0 ? 1 : 0;
}

extern "C" const char *clk_cuda_device_name(void) {
  static char name[256];
  name[0] = '\0';
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
    cudaGetLastError();
    return name;
  }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    cudaGetLastError();
    return name;
  }
  snprintf(name, sizeof(name), "%s", prop.name);
  return name;
}
