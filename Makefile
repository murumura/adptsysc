cur_dir    := $(CURDIR)
dep_dir    := ./dependencies
src_dir    := ./src/adptsysc
src_files  := $(wildcard $(src_dir)/*.cc) $(wildcard $(src_dir)/*.hh)
docker_dir := ./scripts

PositiveWords := 1 true yes on ON TRUE YES

define normalize_onoff
$(if $(filter $(strip $1),$(PositiveWords)),ON,OFF)
endef

dbg ?= OFF
dbg := $(call normalize_onoff,$(dbg))

test-utils ?= OFF
test-utils := $(call normalize_onoff,$(test-utils))

test-dsplib ?= OFF
test-dsplib := $(call normalize_onoff,$(test-dsplib))

test-only ?= OFF
test-only := $(call normalize_onoff,$(test-only))

sysc-ams-en ?= ON
sysc-ams-en := $(call normalize_onoff,$(sysc-ams-en))

asan-en ?= OFF
asan-en := $(call normalize_onoff,$(asan-en))

tsan-en ?= OFF
tsan-en := $(call normalize_onoff,$(tsan-en))

njob ?= 1
NUM_CMAKE_JOBS ?= $(njob)

CMAKE ?= cmake
CTEST ?= ctest
CMAKE_ARGS ?=
ADAPTIVE_BUILD_DIR ?= ./build/adaptive
ADAPTIVE_CTEST_ARGS ?=

FFT_FX_TOL ?= 1e-2
FFT_TRACE_OUT ?= $(cur_dir)/build/r2sdf_fft_traces
WBCIC_FX_TOL ?= 1e-2
WBCIC_OUT ?= $(cur_dir)/build/wbcic_testvectors
WBCIC_OUT_FX ?= $(WBCIC_OUT)/fixed
WBCIC_TLM_OUT ?= $(WBCIC_OUT)/tlm
WBCIC_CYCLE_OUT ?= $(WBCIC_OUT)/cycle
WBCIC_TRACE ?= --trace
WBCIC_PYTHON ?= python3
WBCIC_M ?= 16
WBCIC_K ?= 4
WBCIC_B ?= 0
SRRC_OUT ?= $(cur_dir)/build/srrc_testvectors
SRRC_TRACE ?= --trace
SRRC_WAVEFORM ?= --waveform
SRRC_LOAD_DESIGN ?=
SRRC_LOAD_TRACE ?=

.PHONY: build-srrc-engine run-srrc-model run-srrc-fixed run-srrc-all

.PHONY: \
	build \
	build-test \
	build-dsp-test \
	build-adaptive-test \
	run-test \
	run-dsp-test \
	run-adaptive-test \
	run-mem-sim \
	run-mem-hex \
	run-mem-raw \
	run-mem-all \
	run-r2sdffft-sim \
	run-r2sdffft-fx \
	run-r2sdffft-ifft \
	run-r2sdffft-ifft-fx \
	run-r2sdffft-all \
	run-mem-cycle \
	run-r2sdffft-cycle \
	run-r2sdffft-cycle-ifft \
	plot-r2sdffft-traces \
	run-fdaf-cycle \
	run-cycle-all \
	build-wbcic-engine \
	run-wbcic-engine \
	run-wbcic-engine-fx \
	run-wbcic-interpolator \
	run-wbcic-interpolator-fx \
	run-wbcic-decimator-tlm \
	run-wbcic-interpolator-tlm \
	run-wbcic-decimator-cycle \
	run-wbcic-interpolator-cycle \
	plot-wbcic-tlm \
	plot-wbcic-cycle \
	plot-wbcic-engine \
	plot-wbcic-engine-fx \
	plot-wbcic-response \
	cmake-format \
	format \
	docker-run \
	clean

# ============================================================================================
# Build
# ============================================================================================

build:
	$(CMAKE) \
		-DADPT_TEST=OFF \
		-DADPT_TESTONLY=OFF \
		-DADPT_TEST_UTILS=OFF \
		-DADPT_TEST_DSPLIB=OFF \
		-DADPT_ADAPTIVE_ONLY=OFF \
		-DADPT_DBUG=$(dbg) \
		-DADPT_USE_SYSTEMC_AMS=$(sysc-ams-en) \
		-DADPT_USE_ASAN=$(asan-en) \
		-DADPT_USE_TSAN=$(tsan-en) \
		$(CMAKE_ARGS) \
		-B ./build -S .
	$(CMAKE) --build ./build --parallel $(NUM_CMAKE_JOBS)

build-test:
	$(CMAKE) \
		-DADPT_TEST=ON \
		-DADPT_ADAPTIVE_ONLY=OFF \
		-DADPT_DBUG=$(dbg) \
		-DADPT_TEST_UTILS=$(test-utils) \
		-DADPT_TESTONLY=$(test-only) \
		-DADPT_TEST_DSPLIB=$(test-dsplib) \
		-DADPT_USE_SYSTEMC_AMS=$(sysc-ams-en) \
		-DADPT_USE_ASAN=$(asan-en) \
		-DADPT_USE_TSAN=$(tsan-en) \
		$(CMAKE_ARGS) \
		-B ./build -S .
	$(CMAKE) --build ./build --parallel $(NUM_CMAKE_JOBS)

build-dsp-test:
	$(CMAKE) \
		-DADPT_TEST=ON \
		-DADPT_ADAPTIVE_ONLY=OFF \
		-DADPT_DBUG=$(dbg) \
		-DADPT_TEST_UTILS=OFF \
		-DADPT_TESTONLY=ON \
		-DADPT_TEST_DSPLIB=ON \
		-DADPT_USE_SYSTEMC_AMS=$(sysc-ams-en) \
		-DADPT_USE_ASAN=OFF \
		-DADPT_USE_TSAN=OFF \
		$(CMAKE_ARGS) \
		-B ./build -S .
	$(CMAKE) --build ./build --parallel $(NUM_CMAKE_JOBS)

build-adaptive-test:
	$(CMAKE) \
		-DADPT_ADAPTIVE_ONLY=ON \
		-DADPT_TEST=ON \
		-DADPT_TESTONLY=ON \
		-DADPT_TEST_UTILS=OFF \
		-DADPT_TEST_DSPLIB=OFF \
		-DADPT_DBUG=$(dbg) \
		-DADPT_USE_SYSTEMC_AMS=OFF \
		-DADPT_USE_ASAN=$(asan-en) \
		-DADPT_USE_TSAN=$(tsan-en) \
		$(CMAKE_ARGS) \
		-B "$(ADAPTIVE_BUILD_DIR)" -S .
	$(CMAKE) --build "$(ADAPTIVE_BUILD_DIR)" --target adptsysc-adaptive-test --parallel $(NUM_CMAKE_JOBS)

run-test: build-test
	./build/bin/adptsysc-test

run-dsp-test: build-dsp-test
	./build/bin/adptsysc-test

run-adaptive-test: build-adaptive-test
	$(CTEST) --test-dir "$(ADAPTIVE_BUILD_DIR)" --output-on-failure $(ADAPTIVE_CTEST_ARGS)

# ============================================================================================
# SyscMemory TLM tests
# ============================================================================================

run-mem-sim: build
	./build/bin/adptsysc \
		--run-testbench \
		-e syscmem \
		--verbose \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1

run-mem-hex: build
	./build/bin/adptsysc \
		--run-testbench \
		-e syscmem \
		--verbose \
		--fixedpoint-eval \
		--output=$(cur_dir)/fixed_dump_hex.mem \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1
	@echo "---- fixed_dump_hex.mem head ----"
	@head -25 $(cur_dir)/fixed_dump_hex.mem
	@echo "---- fixed_dump_hex.mem tail ----"
	@tail -5 $(cur_dir)/fixed_dump_hex.mem

run-mem-raw: build
	./build/bin/adptsysc \
		--run-testbench \
		-e syscmem \
		--verbose \
		--output=$(cur_dir)/raw_dump.bin \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1
	@echo "---- raw_dump.bin ----"
	@ls -lh $(cur_dir)/raw_dump.bin

run-mem-all: \
	run-mem-sim \
	run-mem-hex \
	run-mem-raw

# ============================================================================================
# R2SDF FFT TLM tests
# ============================================================================================

run-r2sdffft-sim: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_tlm \
		--verbose \
		--trace \
		--output=$(FFT_TRACE_OUT)/tlm_fft \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1

run-r2sdffft-fx: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_tlm \
		--verbose \
		--fixedpoint-eval \
		--fixedpoint-tol=$(FFT_FX_TOL) \
		--trace \
		--output=$(FFT_TRACE_OUT)/tlm_fft_fx \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1

run-r2sdffft-ifft: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_tlm \
		--ifft \
		--verbose \
		--trace \
		--output=$(FFT_TRACE_OUT)/tlm_ifft \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1

run-r2sdffft-ifft-fx: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_tlm \
		--ifft \
		--verbose \
		--fixedpoint-eval \
		--fixedpoint-tol=$(FFT_FX_TOL) \
		--trace \
		--output=$(FFT_TRACE_OUT)/tlm_ifft_fx \
		--mem-write-delay-cycles=1 \
		--mem-read-delay-cycles=1

run-r2sdffft-all: \
	run-r2sdffft-sim \
	run-r2sdffft-fx \
	run-r2sdffft-ifft \
	run-r2sdffft-ifft-fx

# ============================================================================================
# Cycle-accurate SystemC tests
# ============================================================================================

run-mem-cycle: build
	./build/bin/adptsysc \
		--run-testbench \
		-e syscmem_cycle \
		--verbose

run-r2sdffft-cycle: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_cycle \
		--verbose \
		--trace \
		--waveform \
		--output=$(FFT_TRACE_OUT)/cycle_fft

run-r2sdffft-cycle-ifft: build
	./build/bin/adptsysc \
		--run-testbench \
		-e r2sdf_fft_cycle \
		--ifft \
		--verbose \
		--trace \
		--waveform \
		--output=$(FFT_TRACE_OUT)/cycle_ifft

plot-r2sdffft-traces: build
	./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --trace --output=$(FFT_TRACE_OUT)/tlm_fft
	./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --ifft --trace --output=$(FFT_TRACE_OUT)/tlm_ifft
	./build/bin/adptsysc --run-testbench -e r2sdf_fft_cycle --trace --waveform --output=$(FFT_TRACE_OUT)/cycle_fft
	./build/bin/adptsysc --run-testbench -e r2sdf_fft_cycle --ifft --trace --waveform --output=$(FFT_TRACE_OUT)/cycle_ifft
	python3 ./build/adptplot.py fft --directory $(FFT_TRACE_OUT)

run-fdaf-cycle: build
	./build/bin/adptsysc \
		--run-testbench \
		-e overlap_save_fdaf_cycle \
		--verbose

run-cycle-all: \
	run-mem-cycle \
	run-r2sdffft-cycle \
	run-r2sdffft-cycle-ifft \
	run-fdaf-cycle

# ============================================================================================
# WBCIC M:1 and 1:M engine testbenches; all builds use the project CMake target.
# The decimator testbench exercises both directions and writes both CSV sets.
# ============================================================================================

build-wbcic-engine:
	$(CMAKE) \
		-DADPT_TEST=OFF \
		-DADPT_TESTONLY=OFF \
		-DADPT_ADAPTIVE_ONLY=OFF \
		-DADPT_DBUG=$(dbg) \
		-DADPT_USE_SYSTEMC_AMS=OFF \
		-DADPT_USE_ASAN=$(asan-en) \
		-DADPT_USE_TSAN=$(tsan-en) \
		$(CMAKE_ARGS) \
		-B ./build -S .
	$(CMAKE) --build ./build --parallel $(NUM_CMAKE_JOBS)

run-wbcic-engine: build-wbcic-engine
	./build/bin/adptsysc \
		--run-testbench \
		-e wideband_cic_decimator_engine \
		$(WBCIC_TRACE) \
		--output="$(WBCIC_OUT)" \
		--verbose

run-wbcic-engine-fx: build-wbcic-engine
	./build/bin/adptsysc \
		--run-testbench \
		-e wideband_cic_decimator_engine \
		--fixedpoint-eval \
		--fixedpoint-tol=$(WBCIC_FX_TOL) \
		$(WBCIC_TRACE) \
		--output="$(WBCIC_OUT_FX)" \
		--verbose

run-wbcic-interpolator: build-wbcic-engine
	./build/bin/adptsysc \
		--run-testbench \
		-e wideband_cic_interpolator_engine \
		$(WBCIC_TRACE) \
		--output="$(WBCIC_OUT)" \
		--verbose

run-wbcic-interpolator-fx: build-wbcic-engine
	./build/bin/adptsysc \
		--run-testbench \
		-e wideband_cic_interpolator_engine \
		--fixedpoint-eval \
		--fixedpoint-tol=$(WBCIC_FX_TOL) \
		$(WBCIC_TRACE) \
		--output="$(WBCIC_OUT_FX)" \
		--verbose

run-wbcic-decimator-tlm: build-wbcic-engine
	./build/bin/adptsysc --run-testbench -e wideband_cic_decimator_tlm \
		$(WBCIC_TRACE) --output="$(WBCIC_TLM_OUT)" --verbose

run-wbcic-interpolator-tlm: build-wbcic-engine
	./build/bin/adptsysc --run-testbench -e wideband_cic_interpolator_tlm \
		$(WBCIC_TRACE) --output="$(WBCIC_TLM_OUT)" --verbose

run-wbcic-decimator-cycle: build-wbcic-engine
	./build/bin/adptsysc --run-testbench -e wideband_cic_decimator_cycle \
		$(WBCIC_TRACE) --waveform --output="$(WBCIC_CYCLE_OUT)" --verbose

run-wbcic-interpolator-cycle: build-wbcic-engine
	./build/bin/adptsysc --run-testbench -e wideband_cic_interpolator_cycle \
		$(WBCIC_TRACE) --waveform --output="$(WBCIC_CYCLE_OUT)" --verbose

plot-wbcic-tlm: run-wbcic-decimator-tlm run-wbcic-interpolator-tlm
	$(WBCIC_PYTHON) ./build/adptplot.py wbcic --directory="$(WBCIC_TLM_OUT)" \
		--m=$(WBCIC_M) --k=$(WBCIC_K) --b=$(WBCIC_B)

plot-wbcic-cycle: run-wbcic-decimator-cycle run-wbcic-interpolator-cycle
	$(WBCIC_PYTHON) ./build/adptplot.py wbcic --directory="$(WBCIC_CYCLE_OUT)" \
		--m=$(WBCIC_M) --k=$(WBCIC_K) --b=$(WBCIC_B)

plot-wbcic-engine: run-wbcic-engine
	$(WBCIC_PYTHON) ./build/adptplot.py wbcic --directory="$(WBCIC_OUT)" \
		--m=$(WBCIC_M) --k=$(WBCIC_K) --b=$(WBCIC_B)

plot-wbcic-engine-fx: run-wbcic-engine-fx
	$(WBCIC_PYTHON) ./build/adptplot.py wbcic --directory="$(WBCIC_OUT_FX)" \
		--m=$(WBCIC_M) --k=$(WBCIC_K) --b=$(WBCIC_B)

plot-wbcic-response: build-wbcic-engine
	$(WBCIC_PYTHON) ./build/adptplot.py wbcic --response-only --directory="$(WBCIC_OUT)" \
		--m=$(WBCIC_M) --k=$(WBCIC_K) --b=$(WBCIC_B)

# ============================================================================================
# Formatting / Docker / cleanup
# ============================================================================================

cmake-format:
	@echo "CMake format: ./CMakeLists.txt"
	cmake-format -i ./CMakeLists.txt

format:
	@echo "Format: $(src_files)"
	clang-format -i $(src_files)

docker-run:
	-@sh $(docker_dir)/docker-run.sh

clean:
	-@rm -rvf \
		*.log \
		*.vcd \
		*.hex \
		*.mem \
		*.bin \
		svtrace \
		./build/
# SRRC accepted-stream golden engine testbenches (61.2 MHz default).
build-srrc-engine: build-wbcic-engine

run-srrc-model: build-srrc-engine
	./build/bin/adptsysc --run-testbench -e pulse_shaping_srrc_model \
		$(SRRC_TRACE) $(SRRC_WAVEFORM) $(SRRC_LOAD_DESIGN) $(SRRC_LOAD_TRACE) \
		--output="$(SRRC_OUT)/floating" --verbose

run-srrc-fixed: build-srrc-engine
	./build/bin/adptsysc --run-testbench -e pulse_shaping_srrc_fixed_model \
		--fixedpoint-eval $(SRRC_TRACE) $(SRRC_WAVEFORM) $(SRRC_LOAD_DESIGN) $(SRRC_LOAD_TRACE) \
		--output="$(SRRC_OUT)/fixed" --verbose

run-srrc-all: run-srrc-model run-srrc-fixed
