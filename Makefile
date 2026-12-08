# Convenience entry points for the loam INT8 library and its optional C backend.
# The library itself is pure Python (standard library only); the C backend is
# optional and falls back to the Python kernels when unavailable.

PYTHON ?= python3
C_BACKEND_DIR := loam_int8_kernels/c_backend

.PHONY: help c-backend c-smoke compile test verify report workflows clean

help:
	@echo "Targets:"
	@echo "  make c-backend  Build libloam_cbackend.so (needs gcc/cc + make)"
	@echo "  make c-smoke    Build and run the C ABI smoke test"
	@echo "  make compile    Byte-compile all Python sources"
	@echo "  make test       Run the stdlib unittest suite"
	@echo "  make verify     Run C-vs-Python correctness and edge checks"
	@echo "  make report     Full correctness + timing + memory gate report"
	@echo "  make workflows  Run the four shipped demo workflows"
	@echo "  make clean      Remove C build artifacts and bytecode caches"

c-backend:
	bash build_c_backend.sh

c-smoke:
	$(MAKE) -C $(C_BACKEND_DIR) test

compile:
	$(PYTHON) -m compileall -q loam_int8_kernels examples tests

test: compile
	$(PYTHON) -m unittest discover -s tests -v

verify:
	$(PYTHON) -m examples.c_backend_bench verify

report:
	$(PYTHON) -m examples.c_backend_bench report

workflows:
	$(PYTHON) -m examples.demo infer >/dev/null
	$(PYTHON) -m examples.demo audit >/dev/null
	$(PYTHON) -m examples.demo conformance >/dev/null
	$(PYTHON) -m examples.demo release >/dev/null
	@echo "all four demo workflows completed"

clean:
	$(MAKE) -C $(C_BACKEND_DIR) clean
	rm -rf __pycache__ loam_int8_kernels/__pycache__ examples/__pycache__ tests/__pycache__ \
	       loam_int8_kernels/c_backend/__pycache__
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
