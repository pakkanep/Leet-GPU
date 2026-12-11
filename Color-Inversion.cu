#include <cuda_runtime.h>
#include <stdio.h>

__global__ void invert_kernel(unsigned char* image, int width, int height)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int id = idx * 4;

    if (idx >= width * height)
    {
        return;
    }

    image[id]   = 255-image[id];
    image[id+1] = 255-image[id+1];
    image[id+2] = 255-image[id+2];
}
// image is a device pointer (i.e. pointer to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
