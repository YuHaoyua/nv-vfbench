// Full-bandwidth SplitMix64 VRAM write/read integrity verifier.
// Usage: vram_verify <seconds> [gib]
// If [gib] is omitted, automatically allocates ~85% of currently free VRAM.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                             \
    do {                                                                  \
        auto e = (x);                                                     \
        if (e != cudaSuccess) {                                           \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));       \
            return 2;                                                     \
        }                                                                 \
    } while (0)

__device__ uint64_t mix64(uint64_t i, uint64_t key) {
    i ^= key;
    i ^= i >> 30;
    i *= 0xbf58476d1ce4e5b9ull;
    i ^= i >> 27;
    i *= 0x94d049bb133111ebull;
    return i ^ (i >> 31);
}

template <bool Check>
__global__ void pattern_kernel(uint64_t *p, uint64_t n, uint64_t key, unsigned long long *errors) {
    unsigned local = 0;
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const auto v = mix64(i, key);
        if constexpr (Check) {
            local += (p[i] != v);
        } else {
            p[i] = v;
        }
    }
    if (local) atomicAdd(errors, local);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <seconds> [gib]\n", argv[0]);
        return 1;
    }
    const int secs = atoi(argv[1]);
    if (secs < 5 || secs > 3600) {
        fprintf(stderr, "seconds must be in [5, 3600]\n");
        return 1;
    }

    uint64_t gib = 0;
    if (argc == 3) {
        long parsed = atol(argv[2]);
        if (parsed < 1 || parsed > 1024) {
            fprintf(stderr, "gib must be in [1, 1024]\n");
            return 1;
        }
        gib = static_cast<uint64_t>(parsed);
    } else {
        size_t free_bytes = 0, total_bytes = 0;
        CK(cudaMemGetInfo(&free_bytes, &total_bytes));
        gib = static_cast<uint64_t>((static_cast<double>(free_bytes) * 0.85) / (1024.0 * 1024.0 * 1024.0));
        if (gib < 1) gib = 1;
    }

    const uint64_t bytes = gib << 30;
    const uint64_t count = bytes / sizeof(uint64_t);

    uint64_t *buf = nullptr;
    unsigned long long *errors = nullptr, host_err = 0;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMalloc(&errors, sizeof(*errors)));

    const auto start = std::chrono::steady_clock::now();
    unsigned cycles = 0;
    do {
        CK(cudaMemset(errors, 0, sizeof(*errors)));
        const uint64_t key = (0x9e3779b97f4a7c15ull * (cycles + 1)) ^ (cycles % 2 ? ~0ull : 0ull);
        pattern_kernel<false><<<8192, 256>>>(buf, count, key, errors);
        CK(cudaGetLastError());
        pattern_kernel<true><<<8192, 256>>>(buf, count, key, errors);
        CK(cudaGetLastError());
        CK(cudaMemcpy(&host_err, errors, sizeof(host_err), cudaMemcpyDeviceToHost));
        if (host_err) {
            fprintf(stderr, "VRAM mismatch detected: mismatches=%llu cycle=%u\n", host_err, cycles);
            return 3;
        }
        ++cycles;
    } while (std::chrono::steady_clock::now() - start < std::chrono::seconds(secs));

    printf("VRAM_GIB=%llu CYCLES=%u CHECK=OK\n", static_cast<unsigned long long>(gib), cycles);
    CK(cudaFree(buf));
    CK(cudaFree(errors));
    return 0;
}
