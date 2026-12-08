# Build the loam INT8 C backend shared library (Linux, single-threaded).
# Prefer the real GCC; command-line `make CC=...` still overrides this.
ifeq ($(origin CC),default)
CC = gcc
endif
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CFLAGS += -fPIC -ffp-contract=off
LDFLAGS ?=

LIB := libloam_cbackend.so
SRC := loam_c.c
HDR := loam_c.h

.PHONY: all clean test

all: $(LIB)

$(LIB): $(SRC) $(HDR)
	$(CC) $(CFLAGS) -shared -o $@ $(SRC) $(LDFLAGS) -lm

# Tiny host-side smoke test of the ABI (not part of the Python runtime).
test: $(LIB)
	$(CC) $(CFLAGS) -DLOAM_C_SMOKE loam_c_smoke.c -o loam_c_smoke $(LDFLAGS) -lm
	./loam_c_smoke

clean:
	rm -f $(LIB) loam_c_smoke *.o
