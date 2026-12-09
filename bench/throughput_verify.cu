// Register-resident native Tensor Core MMA (FP8/FP16/BF16/TF32) and CUDA Core
// FP32 FMA instruction throughput + exact accumulation verifier.
// Note: FP8 MMA requires SM89+ (Ada Lovelace / Hopper / Blackwell).

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                             \
    do {                                                                  \
        auto errcode = (x);                                               \
        if (errcode) {                                                    \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(errcode)); \
            exit(2);                                                      \
        }                                                                 \
    } while (0)

constexpr int kLoops = 4096;
constexpr int kFp8Loops = 256;
constexpr int kThreads = 256;

#define MMA(op)                                                                                  \
    asm volatile(op " {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"                     \
                 : "+f"(q[j][0]), "+f"(q[j][1]), "+f"(q[j][2]), "+f"(q[j][3])                    \
                 : "r"(a))

template <int K, unsigned a>
__global__ void tensor_kernel(unsigned *err) {
    constexpr int n = (K == 32) ? kFp8Loops : kLoops;
    float q[8][4] = {};
    for (int i = 0; i < n; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (K == 32) {
                MMA("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32");
            } else if constexpr (K == 8) {
                MMA("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32");
            } else if constexpr (a == 0x3c003c00u) {
                MMA("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32");
            } else {
                MMA("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32");
            }
        }
    }
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        for (int k = 0; k < 4; k++) {
            bad |= (q[j][k] != float(n * K));
        }
    }
    if (bad) atomicAdd(err, 1u);
}

__global__ void scalar_kernel(unsigned *err) {
    float q[32] = {};
    const float one = 1.0f;
    for (int i = 0; i < kLoops; i++) {
#pragma unroll
        for (int j = 0; j < 32; j++) {
            asm volatile("fma.rn.f32 %0, %1, %1, %0;" : "+f"(q[j]) : "f"(one));
        }
    }
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        bad |= (q[j] != float(kLoops));
    }
    if (bad) atomicAdd(err, 1u);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <fp8|fp16|bf16|tf32|fp32> <seconds>\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    const int seconds = atoi(argv[2]);
    if (seconds < 2 || seconds > 3600) {
        fprintf(stderr, "seconds must be in [2, 3600]\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int blocks = prop.multiProcessorCount * 12;

    unsigned *err = nullptr;
    CK(cudaMalloc(&err, sizeof(*err)));
    CK(cudaMemset(err, 0, sizeof(*err)));

    double ops_per_launch = 0.0;
    auto launch = [&]() {
        if (!strcmp(mode, "fp8")) {
            tensor_kernel<32, 0x38383838u><<<blocks, kThreads>>>(err);
            ops_per_launch = 2.0 * 16 * 8 * 32 * 8 * (kThreads / 32) * blocks * kFp8Loops;
        } else if (!strcmp(mode, "fp16")) {
            tensor_kernel<16, 0x3c003c00u><<<blocks, kThreads>>>(err);
            ops_per_launch = 2.0 * 16 * 8 * 16 * 8 * (kThreads / 32) * blocks * kLoops;
        } else if (!strcmp(mode, "bf16")) {
            tensor_kernel<16, 0x3f803f80u><<<blocks, kThreads>>>(err);
            ops_per_launch = 2.0 * 16 * 8 * 16 * 8 * (kThreads / 32) * blocks * kLoops;
        } else if (!strcmp(mode, "tf32")) {
            tensor_kernel<8, 0x3f800000u><<<blocks, kThreads>>>(err);
            ops_per_launch = 2.0 * 16 * 8 * 8 * 8 * (kThreads / 32) * blocks * kLoops;
        } else if (!strcmp(mode, "fp32")) {
            scalar_kernel<<<blocks, kThreads>>>(err);
            ops_per_launch = 2.0 * 32 * kThreads * blocks * kLoops;
        } else {
            fprintf(stderr, "Unknown precision mode: %s\n", mode);
            exit(1);
        }
        CK(cudaGetLastError());
    };

    cudaEvent_t ev_start, ev_end;
    CK(cudaEventCreate(&ev_start));
    CK(cudaEventCreate(&ev_end));

    for (int i = 0; i < 8; i++) launch();
    CK(cudaDeviceSynchronize());

    int total_launches = 0;
    int steady_launches = 0;
    double total_ms = 0.0;
    double steady_ms = 0.0;

    while (total_ms < 1000.0 * seconds) {
        CK(cudaEventRecord(ev_start));
        for (int j = 0; j < 8; j++) launch();
        CK(cudaEventRecord(ev_end));
        CK(cudaEventSynchronize(ev_end));

        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev_start, ev_end));
        if (total_ms >= 2500.0) {
            steady_ms += ms;
            steady_launches += 8;
        }
        total_ms += ms;
        total_launches += 8;

        unsigned bad = 0;
        CK(cudaMemcpy(&bad, err, sizeof(bad), cudaMemcpyDeviceToHost));
        if (bad) {
            fprintf(stderr, "SDC detected: bad_results=%u mode=%s at %.1f ms\n", bad, mode,
                    total_ms);
            return 3;
        }
    }

    if (!steady_launches) {
        steady_launches = total_launches;
        steady_ms = total_ms;
    }
    printf("mode=%s TFLOPS=%.5f total_ms=%.2f steady_ms=%.2f launches=%d CHECK=OK\n", mode,
           ops_per_launch * steady_launches / (steady_ms * 1e9), total_ms, steady_ms,
           total_launches);
    return 0;
}
