NVCC ?= nvcc
CUDA_ARCH ?= native
CXXFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH)

ALL := matmul_verify throughput_verify vram_verify

.PHONY: all clean

all: $(ALL)

matmul_verify: matmul_verify.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcublas -lcublasLt

throughput_verify: throughput_verify.cu
	$(NVCC) $(CXXFLAGS) $< -o $@

vram_verify: vram_verify.cu
	$(NVCC) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(ALL)
