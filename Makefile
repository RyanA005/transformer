CC = gcc
CFLAGS = -Wall -Wextra -O2 -Iinclude
LDFLAGS = -lm

SRC = src/main.c src/helpers.c src/model.c src/normalization.c src/train.c src/tokenizer.c
BIN = transformer
TEST_BIN = test/tokenizer_test

.PHONY: all clean run test

all: $(BIN)

$(BIN): $(SRC) include/helpers.h include/model.h include/train.h include/tokenizer.h include/hashmap.h include/normalization.h
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

run: $(BIN)
	./$(BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

$(TEST_BIN): test/tokenizer_test.c src/tokenizer.c include/tokenizer.h include/hashmap.h
	$(CC) $(CFLAGS) -o $@ test/tokenizer_test.c src/tokenizer.c $(LDFLAGS)

clean:
	rm -f $(BIN) $(TEST_BIN)
