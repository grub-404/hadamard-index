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
WASM_CC ?= clang --target=wasm32
WASM_FLAGS ?= -msimd128 -O3 -std=c99 $(WARN_FLAGS) -nostdlib -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-debug -Wl,-z,stack-size=262144

.PHONY: lib wasm clean

lib:
	cc $(CFLAGS) src/hadamard_index/_fastscan.c -o libhadamard_index.$(EXT) -lm

wasm:
	mkdir -p js
	$(WASM_CC) $(WASM_FLAGS) src/hadamard_index/_fastscan.c -o js/hadamard_index.wasm

clean:
	rm -f libhadamard_index.dylib libhadamard_index.so
