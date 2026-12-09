// Dense 8192^3 multi-precision GEMM stability & throughput verifier.
// Supports fp8 (E4M3, cuBLASLt), fp16, bf16, tf32, and fp32 (cuBLAS).
// Checks 16 deterministic matrix entries against exact CPU reference values
// before, periodically during, and after the timed run to catch silent data
// corruption (SDC) caused by unstable undervolting/overclocking.

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                             \
    do {                                                                  \
        int s = (x);                                                      \
        if (s) {                                                          \
            fprintf(stderr, "%s failed with code %d\n", #x, s);           \
            exit(2);                                                      \
        }                                                                 \
    } while (0)

constexpr int kDim = 8192;
constexpr int kCount = kDim * kDim;

__host__ __device__ int deterministic_val(unsigned i, unsigned seed) {
    unsigned z = (i ^ seed) * 2654435761u;
    z = (z ^ (z >> 16)) * 2246822519u;
    return int(z % 9) - 4;
}

template <class T>
__global__ void init_matrix(T *x, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = T(float(deterministic_val(i, seed)) / 4.f);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <fp8|fp16|bf16|tf32|fp32> <seconds>\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    const int secs = atoi(argv[2]);
    if (secs < 2 || secs > 3600) {
        fprintf(stderr, "seconds must be in [2, 3600]\n");
        return 1;
    }

    const bool fp8 = !strcmp(mode, "fp8");
    const bool fp16 = !strcmp(mode, "fp16");
    const bool bf16 = !strcmp(mode, "bf16");
    const bool tf32 = !strcmp(mode, "tf32");
    const bool fp32 = !strcmp(mode, "fp32");
    if (!fp8 && !fp16 && !bf16 && !tf32 && !fp32) {
        fprintf(stderr, "Unknown precision mode: %s\n", mode);
        return 1;
    }

    const cudaDataType_t dtype = fp8    ? CUDA_R_8F_E4M3
                                 : fp16 ? CUDA_R_16F
                                 : bf16 ? CUDA_R_16BF
                                        : CUDA_R_32F;
    const size_t elem_bytes = fp8 ? 1 : (fp16 || bf16) ? 2 : 4;

    void *a = nullptr, *b = nullptr, *c = nullptr;
    CK(cudaMalloc(&a, static_cast<size_t>(kCount) * elem_bytes));
    CK(cudaMalloc(&b, static_cast<size_t>(kCount) * elem_bytes));
    CK(cudaMalloc(&c, static_cast<size_t>(kCount) * sizeof(float)));

    auto fill = [&](void *x, unsigned seed) {
        if (fp8)
            init_matrix<<<kCount / 256, 256>>>(static_cast<__nv_fp8_e4m3 *>(x), seed);
        else if (fp16)
            init_matrix<<<kCount / 256, 256>>>(static_cast<__half *>(x), seed);
        else if (bf16)
            init_matrix<<<kCount / 256, 256>>>(static_cast<__nv_bfloat16 *>(x), seed);
        else
            init_matrix<<<kCount / 256, 256>>>(static_cast<float *>(x), seed);
        CK(cudaGetLastError());
    };
    fill(a, 11);
    fill(b, 53);

    cublasHandle_t handle{};
    cublasLtHandle_t lt_handle{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t ab_layout{}, out_layout{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t heur{};
    void *workspace = nullptr;
    const size_t ws_bytes = 64u << 20;
    const cublasOperation_t op_a = fp8 ? CUBLAS_OP_T : CUBLAS_OP_N;
    const float alpha = 1.0f, beta = 0.0f;

    if (fp8) {
        CK(cublasLtCreate(&lt_handle));
        CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
        CK(cublasLtMatrixLayoutCreate(&ab_layout, dtype, kDim, kDim, kDim));
        CK(cublasLtMatrixLayoutCreate(&out_layout, CUDA_R_32F, kDim, kDim, kDim));
        CK(cublasLtMatmulPreferenceCreate(&pref));
        CK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        int found = 0;
        CK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle, desc, ab_layout, ab_layout, out_layout, out_layout, pref, 1, &heur, &found));
        if (!found) {
            fprintf(stderr, "No cuBLASLt FP8 algorithm available on this GPU\n");
            return 2;
        }
        CK(cudaMalloc(&workspace, ws_bytes));
    } else {
        CK(cublasCreate(&handle));
    }

    auto run_once = [&]() {
        if (fp8) {
            CK(cublasLtMatmul(lt_handle, desc, &alpha, a, ab_layout, b, ab_layout, &beta, c,
                              out_layout, c, out_layout, &heur.algo, workspace, ws_bytes, 0));
        } else if (fp32) {
            CK(cublasSgemm(handle, op_a, CUBLAS_OP_N, kDim, kDim, kDim, &alpha,
                           static_cast<float *>(a), kDim, static_cast<float *>(b), kDim, &beta,
                           static_cast<float *>(c), kDim));
        } else {
            CK(cublasGemmEx(handle, op_a, CUBLAS_OP_N, kDim, kDim, kDim, &alpha, a, dtype, kDim, b,
                            dtype, kDim, &beta, c, CUDA_R_32F, kDim,
                            tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    };

    constexpr int kPoints = 16;
    int row[kPoints], col[kPoints], want[kPoints];
    for (int i = 0; i < kPoints; i++) {
        row[i] = (11 + i * 2111) % kDim;
        col[i] = (29 + i * 4759) % kDim;
        want[i] = 0;
        for (int j = 0; j < kDim; j++) {
            const unsigned a_idx = fp8 ? (j + row[i] * kDim) : (row[i] + j * kDim);
            want[i] += deterministic_val(a_idx, 11) * deterministic_val(j + col[i] * kDim, 53);
        }
    }

    auto verify = [&]() {
        for (int i = 0; i < kPoints; i++) {
            float got = 0.0f;
            CK(cudaMemcpy(&got, static_cast<float *>(c) + row[i] + col[i] * kDim, sizeof(float),
                          cudaMemcpyDeviceToHost));
            const float expected = want[i] / 16.0f;
            if (got != expected) {
                fprintf(stderr, "SDC mismatch at point %d: got %f expected %f\n", i, got, expected);
                exit(3);
            }
        }
    };

    for (int i = 0; i < 10; i++) run_once();
    CK(cudaDeviceSynchronize());
    verify();

    cudaEvent_t ev_start, ev_stop;
    CK(cudaEventCreate(&ev_start));
    CK(cudaEventCreate(&ev_stop));

    double total_ms = 0.0;
    double steady_ms = 0.0;
    double next_check_ms = 4500.0;
    int measured_iters = 0;
    int checks = 1;
    constexpr int kBatch = 12;

    while (total_ms < secs * 1000.0) {
        CK(cudaEventRecord(ev_start));
        for (int i = 0; i < kBatch; i++) run_once();
        CK(cudaEventRecord(ev_stop));
        CK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        if (total_ms >= 2500.0) {
            steady_ms += ms;
            measured_iters += kBatch;
        }
        total_ms += ms;
        if (total_ms >= next_check_ms) {
            verify();
            ++checks;
            next_check_ms += 4500.0;
        }
    }
    verify();
    ++checks;

    const double flops = 2.0 * kDim * kDim * kDim * (measured_iters ? measured_iters : kBatch);
    const double denom_ms = steady_ms > 0.0 ? steady_ms : total_ms;
    printf("mode=%s TFLOPS=%.5f total_ms=%.2f steady_ms=%.2f checks=%d CHECK=OK\n", mode,
           flops / (denom_ms * 1e9), total_ms, steady_ms, checks);
    return 0;
}
