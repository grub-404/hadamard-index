UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  EXT := dylib
else
  EXT := so
endif

ifeq ($(UNAME_S)$(UNAME_M),Darwinarm64)
  ARCH_FLAG := -mcpu=native
else
  ARCH_FLAG := -march=native
endif

WARN_FLAGS := -Wall -Wextra -Werror -Wshadow -Wformat=2 -fno-strict-overflow

CFLAGS ?= -O3 -std=c99 $(WARN_FLAGS) -fstack-protector-strong -shared -fPIC $(ARCH_FLAG)

.PHONY: lib clean

lib:
	cc $(CFLAGS) src/hadamard_index/_fastscan.c -o libhadamard_index.$(EXT) -lm

clean:
	rm -f libhadamard_index.dylib libhadamard_index.so
