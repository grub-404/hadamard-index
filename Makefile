UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  EXT := dylib
  ARCH_FLAG := -mcpu=native
else
  EXT := so
  ARCH_FLAG := -march=native
endif

CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Werror -Wshadow -Wformat=2 -fno-strict-overflow -fstack-protector-strong -shared -fPIC $(ARCH_FLAG)

.PHONY: lib clean

lib:
	cc $(CFLAGS) src/hadamard_index/_fastscan.c -o libhadamard_index.$(EXT) -lm

clean:
	rm -f libhadamard_index.dylib libhadamard_index.so
