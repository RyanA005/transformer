CC = gcc
MPICC ?= mpicc
NVCC ?= nvcc
CFLAGS = -Wall -Wextra -O2 -Iinclude
LDFLAGS = -lm
# GPU architecture for nvcc: read from the first GPU's compute capability
# (7.5 -> sm_75), falling back to sm_75 when nvidia-smi is missing or finds
# no GPU. Override with `make CUDA_ARCH=sm_XX ...`. Only the CUDA targets
# expand this, so CPU-only builds never run nvidia-smi.
DETECT_CUDA_ARCH = $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .\r' | grep -E '^[0-9]+$$' | sed 's/^/sm_/')
CUDA_ARCH ?= $(eval CUDA_ARCH := $(or $(DETECT_CUDA_ARCH),sm_75))$(CUDA_ARCH)

SRC = src/main.c src/helpers.c src/model.c src/normalization.c src/train.c src/tokenizer.c src/dataset.c
LIB_SRC = src/helpers.c src/model.c src/normalization.c src/train.c src/tokenizer.c
PIPELINE_SRC = $(LIB_SRC) src/dataset.c
BIN = transformer
MPI_BIN = transformer_mpi
CUDA_BIN = transformer_cuda_matmul
HEADERS = include/helpers.h include/model.h include/train.h include/tokenizer.h include/hashmap.h include/normalization.h include/dataset.h

CUDA_BUILD = build/cuda
CUDA_C_OBJS = $(patsubst src/%.c,$(CUDA_BUILD)/%.o,$(SRC))
CUDA_KERNEL_OBJ = $(CUDA_BUILD)/gpu_matmul.o
CUDA_PIPELINE_OBJ = $(CUDA_BUILD)/gpu_pipeline.o
CUDA_TEST_OBJ = $(CUDA_BUILD)/gpu_matmul_test.o
CUDA_TEST_HELPERS_OBJ = $(CUDA_BUILD)/test_helpers.o
CUDA_TEST_BIN = test/gpu_matmul_test
CUDA_STEP_TEST_OBJ = $(CUDA_BUILD)/gpu_step_test.o
CUDA_STEP_TEST_BIN = test/gpu_step_test

# combined build: MPI ranks + on-device pipeline (needs nvcc and mpicc)
MPI_CUDA_BIN = transformer_mpi_cuda
MPI_CUDA_BUILD = build/mpi_cuda
MPI_CUDA_C_OBJS = $(patsubst src/%.c,$(MPI_CUDA_BUILD)/%.o,$(SRC))
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC)))

TEST_BINS = test/tokenizer_test test/math_test test/overfit_test test/pipeline_test test/adam_resume_test

.PHONY: all mpi cuda-matmul mpi-cuda cuda-test cuda-step-test clean run test

all: $(BIN)

mpi: $(MPI_BIN)

cuda-matmul: $(CUDA_BIN)

mpi-cuda: $(MPI_CUDA_BIN)

cuda-test: $(CUDA_TEST_BIN)
	./$(CUDA_TEST_BIN)

cuda-step-test: $(CUDA_STEP_TEST_BIN)
	./$(CUDA_STEP_TEST_BIN)

$(BIN): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

$(MPI_BIN): $(SRC) $(HEADERS)
	$(MPICC) $(CFLAGS) -DUSE_MPI -o $@ $(SRC) $(LDFLAGS)

$(MPI_CUDA_C_OBJS): $(HEADERS) include/gpu_matmul.h include/gpu_pipeline.h
$(MPI_CUDA_BUILD)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(MPICC) $(CFLAGS) -DUSE_MPI -DUSE_GPU_MATMUL -c $< -o $@

$(MPI_CUDA_BIN): $(MPI_CUDA_C_OBJS) $(CUDA_KERNEL_OBJ) $(CUDA_PIPELINE_OBJ)
	$(MPICC) -o $@ $^ -L$(CUDA_HOME)/lib64 -lcudart $(LDFLAGS)

$(CUDA_BIN): $(CUDA_C_OBJS) $(CUDA_KERNEL_OBJ) $(CUDA_PIPELINE_OBJ)
	$(NVCC) -o $@ $^ $(LDFLAGS)

$(CUDA_BUILD)/%.o: src/%.c $(HEADERS) include/gpu_matmul.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DUSE_GPU_MATMUL -c $< -o $@

$(CUDA_KERNEL_OBJ): src/gpu_matmul.cu include/gpu_matmul.h
	@mkdir -p $(dir $@)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -Iinclude -c $< -o $@

$(CUDA_PIPELINE_OBJ): src/gpu_pipeline.cu include/gpu_pipeline.h include/gpu_matmul.h include/model.h
	@mkdir -p $(dir $@)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -Iinclude -c $< -o $@

$(CUDA_TEST_OBJ): test/gpu_matmul_test.c include/gpu_matmul.h include/helpers.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(CUDA_TEST_HELPERS_OBJ): src/helpers.c include/helpers.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(CUDA_TEST_BIN): $(CUDA_TEST_OBJ) $(CUDA_TEST_HELPERS_OBJ) $(CUDA_KERNEL_OBJ)
	$(NVCC) -o $@ $^ $(LDFLAGS)

$(CUDA_STEP_TEST_OBJ): test/gpu_step_test.c include/model.h include/train.h include/gpu_pipeline.h include/gpu_matmul.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DUSE_GPU_MATMUL -c $< -o $@

# one train step on CPU vs the device pipeline, starting from identical weights
$(CUDA_STEP_TEST_BIN): $(CUDA_STEP_TEST_OBJ) $(CUDA_TEST_HELPERS_OBJ) \
                       $(CUDA_BUILD)/model.o $(CUDA_BUILD)/normalization.o \
                       $(CUDA_BUILD)/train.o $(CUDA_KERNEL_OBJ) $(CUDA_PIPELINE_OBJ)
	$(NVCC) -o $@ $^ $(LDFLAGS)

run: $(BIN)
	./$(BIN)

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do echo "== $$t =="; ./$$t || exit 1; done

test/tokenizer_test: test/tokenizer_test.c src/tokenizer.c include/tokenizer.h include/hashmap.h
	$(CC) $(CFLAGS) -o $@ test/tokenizer_test.c src/tokenizer.c $(LDFLAGS)

test/math_test: test/math_test.c src/helpers.c include/helpers.h
	$(CC) $(CFLAGS) -o $@ test/math_test.c src/helpers.c $(LDFLAGS)

test/overfit_test: test/overfit_test.c $(LIB_SRC) include/helpers.h include/model.h include/train.h include/normalization.h
	$(CC) $(CFLAGS) -o $@ test/overfit_test.c $(LIB_SRC) $(LDFLAGS)

test/adam_resume_test: test/adam_resume_test.c $(LIB_SRC) include/helpers.h include/model.h include/train.h include/normalization.h
	$(CC) $(CFLAGS) -o $@ test/adam_resume_test.c $(LIB_SRC) $(LDFLAGS)

test/pipeline_test: test/pipeline_test.c $(PIPELINE_SRC) include/dataset.h include/helpers.h include/model.h include/train.h include/normalization.h
	$(CC) $(CFLAGS) -o $@ test/pipeline_test.c $(PIPELINE_SRC) $(LDFLAGS)

clean:
	rm -f $(BIN) $(MPI_BIN) $(MPI_CUDA_BIN) $(CUDA_BIN) $(TEST_BINS) $(CUDA_TEST_BIN) $(CUDA_STEP_TEST_BIN)
	rm -rf $(CUDA_BUILD) $(MPI_CUDA_BUILD)
