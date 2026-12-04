CC = gcc
MPICC ?= mpicc
CFLAGS = -Wall -Wextra -O2 -Iinclude
LDFLAGS = -lm

SRC = src/main.c src/helpers.c src/model.c src/normalization.c src/train.c src/tokenizer.c src/dataset.c
LIB_SRC = src/helpers.c src/model.c src/normalization.c src/train.c src/tokenizer.c
PIPELINE_SRC = $(LIB_SRC) src/dataset.c
BIN = transformer
MPI_BIN = transformer_mpi
HEADERS = include/helpers.h include/model.h include/train.h include/tokenizer.h include/hashmap.h include/normalization.h include/dataset.h

TEST_BINS = test/tokenizer_test test/math_test test/overfit_test test/pipeline_test

.PHONY: all mpi clean run test

all: $(BIN)

mpi: $(MPI_BIN)

$(BIN): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

$(MPI_BIN): $(SRC) $(HEADERS)
	$(MPICC) $(CFLAGS) -DUSE_MPI -o $@ $(SRC) $(LDFLAGS)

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

test/pipeline_test: test/pipeline_test.c $(PIPELINE_SRC) include/dataset.h include/helpers.h include/model.h include/train.h include/normalization.h
	$(CC) $(CFLAGS) -o $@ test/pipeline_test.c $(PIPELINE_SRC) $(LDFLAGS)

clean:
	rm -f $(BIN) $(MPI_BIN) $(TEST_BINS)
