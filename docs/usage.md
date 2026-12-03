# Build and runtime usage

Run these commands from the project root. Architecture and wrapper ownership are described in [design.md](design.md);
file formats and sampling contracts are in [trace_api.md](trace_api.md). Development rules are in [agent.md](agent.md).

## Build

Requirements are CMake 3.27+, a C++20 compiler, Eigen and nlohmann/json. Tests also require GoogleTest. Runtime models and
native fixed-point utility tests require a compatible SystemC 3.0+ SDK. SystemC AMS is optional.

```bash
cmake -S . -B build -DADPT_USE_SYSTEMC_AMS=OFF
cmake --build build --parallel 2
./build/bin/adptsysc --help
```

Supply an SDK prefix with `-DSystemC_ROOT=/path/to/systemc`, or use `SYSTEMC_HOME` / `SYSTEMC_ROOT` in the environment.
`CMAKE_PREFIX_PATH` and the dependency-specific source/include hints support dependencies installed elsewhere.
Headers, library and C++ build settings must be compatible. The project does not silently disable SystemC's API version check.

Use separate build directories for different configurations. Generated configuration is
`<build>/include/adptsysc/config.hh`; configure does not update the source-tree snapshot.

### Unit tests

All DSP/adaptive and native fixed-point utility tests:

```bash
cmake -S . -B build/unit -DADPT_TEST=ON -DADPT_TESTONLY=ON \
  -DADPT_TEST_DSPLIB=ON -DADPT_TEST_UTILS=ON -DADPT_USE_SYSTEMC_AMS=OFF
cmake --build build/unit --parallel 2
ctest --test-dir build/unit --output-on-failure
```

Set `ADPT_TEST_UTILS=OFF` for DSP/adaptive tests without the native fixed-point utility suite; that test-only mode does not
discover or link SystemC. For runtime models and tests in one build, use `ADPT_TESTONLY=OFF` with `ADPT_TEST=ON`.
Suite selectors are explicit: `ADPT_TEST_DSPLIB` includes the adaptive tests, while `ADPT_TEST_UTILS` adds SystemC utilities.

Adaptive-only build:

```bash
cmake -S . -B build/adaptive -DADPT_ADAPTIVE_ONLY=ON -DADPT_TEST=ON -DADPT_TESTONLY=ON
cmake --build build/adaptive --parallel 2
ctest --test-dir build/adaptive --output-on-failure
```

The adaptive-only executable is `bin/adptsysc-adaptive-test`. Other unit modes use `bin/adptsysc-test`.
`ADPT_USE_ASAN=ON` enables address/undefined sanitizers; `ADPT_USE_TSAN=ON` selects thread sanitizer. Choose one.
`ADPT_DBUG` controls the project's debug definition; `CMAKE_BUILD_TYPE` controls compiler build settings.

### Make frontend

The supplied Makefile invokes CMake. For example:

```bash
make build sysc-ams-en=OFF njob=2
make run-test test-only=ON test-utils=ON test-dsplib=ON sysc-ams-en=OFF njob=2
make run-adaptive-test njob=2
```

`CMAKE_ARGS` supplies additional configure arguments. `ADAPTIVE_BUILD_DIR` selects the adaptive build directory.
The Makefile defaults `sysc-ams-en` to ON, while CMake's standalone default is OFF; pass the desired value explicitly.

## Command-line form

```bash
./build/bin/adptsysc --run-testbench -e TARGET [options]
```

Use `--input` for memory images. Positional filenames are collected by the parser but are not a substitute for that option.
Options with values accept `--name=value` or `--name value`; short forms include `-e`, `-o` and `-C`.
Color choices use the explicit `--color-diagnostics=...` spellings listed below.

## Runtime targets

| CLI target | Model / numeric behavior | `--output` meaning |
| --- | --- | --- |
| `syscmem` | TLM memory; raw numeric or fixed-point image mode | File. |
| `syscmem_cycle` | Cycle memory with fixed-point storage | Hex image file. |
| `r2sdf_fft_tlm` | FFT/IFFT TLM; optional fixed-point evaluation | Trace directory. |
| `r2sdf_fft_cycle` | FFT/IFFT cycle model with architecture fixed-point datapath | Trace/VCD directory. |
| `overlap_save_fdaf_cycle` | Cycle FDAF using the FFT datapath | Current runner does not export to this path. |
| `wideband_cic_decimator_engine` | M:1 engine runner, also checking 1:M; supports fixed-point mode | Directory. |
| `wideband_cic_interpolator_engine` | 1:M engine runner; supports fixed-point mode | Directory. |
| `wideband_cic_decimator_tlm` | M:1 floating-point timing model | Directory. |
| `wideband_cic_interpolator_tlm` | 1:M floating-point timing model | Directory. |
| `wideband_cic_decimator_cycle` | M:1 floating-point cycle arithmetic | Directory. |
| `wideband_cic_interpolator_cycle` | 1:M floating-point cycle arithmetic | Directory. |
| `pulse_shaping_srrc_model` | Floating accepted-stream reference with fixed-reference checks | Directory. |
| `pulse_shaping_srrc_fixed_model` | Native fixed-point accepted-stream reference | Directory. |

The WBCIC TLM/cycle runners explicitly reject `--fixedpoint-eval`; fixed-point WBCIC evaluation belongs to the engine.
SRRC runners check mathematical and fixed-point behavior but do not implement a clocked scheduler or DUT latency.

## Options implemented by the parser

| Option | Meaning / scope |
| --- | --- |
| `--help` | Show CLI help and exit. |
| `-e TARGET`, `--emulation TARGET` | Select an architecture from the table above. |
| `--run-testbench` | Invoke the selected implementation's testbench. |
| `--fft`, `--ifft` | Select transform direction for FFT runners; the later option wins. Default is FFT. |
| `--fixedpoint-eval` | Model-specific fixed-point evaluation or memory image encoding; see target capabilities. |
| `--fixedpoint-tol VALUE` | Comparison tolerance where supported. Validation and effective minimum are model-specific. |
| `-o PATH`, `--output PATH` | File or directory according to the selected target. |
| `--input FILE` | Standalone TLM memory image input. |
| `--load-tap-json FILE` | WBCIC coefficient/configuration JSON or SRRC design parameters. |
| `--trace` | Request exports implemented by the selected runner. |
| `--load-trace DIR` | Enable tracing and supply a reference directory; comparison is currently implemented by WBCIC. |
| `--waveform` | Request implemented VCD instrumentation; it does not create a scheduler or tracing support. |
| `--mem-read-delay-cycles N` | TLM memory read-delay setting; use a nonnegative count. |
| `--mem-write-delay-cycles N` | TLM memory write-delay setting; use a nonnegative count. |
| `-C DIR`, `--directory DIR` | Change working directory before running the testbench. |
| `--chroot DIR` | Prefix absolute paths in project MappedFile/OutputFile helpers; this is not an OS chroot or a rule for all direct file streams. |
| `--quick-exit`, `--no-quick-exit` | Default quick exit or normal C++ teardown. Use normal teardown for diagnostics. |
| `--verbose` | Set verbose mode; the current Context default is already true. |
| `--color-diagnostics`, `--color-diagnostics=auto` | Use color when stderr is a terminal. |
| `--color-diagnostics=always`, `--color-diagnostics=never` | Explicit color choice. |
| `--out-shared` | Record sharing intent in Context; the current output writer does not implement a shared-writer policy. |

The old documentation's `--no-color-diagnostics`, `--fatal-warnings` and `--no-fatal-warnings` are not parser options in
this snapshot. Use `--color-diagnostics=never` to disable color. The CLI does not provide a thread-count option.

## Memory images

The standalone `syscmem` testbench loads exactly 128 elements when `--input` is given. Raw mode uses `Eval_T` bytes;
fixed-point mode uses one architecture hex word per line. Extra or incomplete input is rejected. File extensions do not
select encoding. `syscmem_cycle` always exports its fixed-point storage as hex words.

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e syscmem --output build/memory.bin
./build/bin/adptsysc --no-quick-exit --run-testbench -e syscmem \
  --fixedpoint-eval --output build/memory.mem
./build/bin/adptsysc --no-quick-exit --run-testbench -e syscmem \
  --fixedpoint-eval --input build/memory.mem --output build/memory_roundtrip.mem
```

Hex image data can be loaded with `$readmemh` using matching RTL word widths. Do not interpret a raw C++ fixed-point object
dump as that format.

## FFT and IFFT

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e r2sdf_fft_tlm --trace --output build/fft
./build/bin/adptsysc --no-quick-exit --run-testbench -e r2sdf_fft_tlm --ifft --trace --output build/ifft
./build/bin/adptsysc --no-quick-exit --run-testbench -e r2sdf_fft_cycle --trace --output build/fft_cycle
python3 build/adptplot.py fft --directory build/fft --out-dir build/fft_plots
```

FFT and IFFT share an architecture. Scaling follows its `scale_each_stage` trait: the supplied TLM architecture uses final
IFFT `1/N` scaling when that trait is false; FFT remains unscaled. Memory-delay options affect timing rather than selecting
another transform definition. Fixed-point comparison and VCD limitations are recorded below.

## WBCIC exports and replay

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_engine \
  --trace --output build/wbcic_reference
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_engine \
  --load-trace build/wbcic_reference --output build/wbcic_current
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_engine \
  --fixedpoint-eval --trace --output build/wbcic_fixed
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_cycle \
  --trace --waveform --output build/wbcic_cycle
python3 build/adptplot.py wbcic --directory build/wbcic_current --m 16 --k 4 --b 0
```

Use separate, clean output and reference directories. `--load-tap-json` accepts a direction document or a bundle containing
`decimator` / `interpolator`. Topology taps must match the architecture's M/K/b; FIR references have their own replacement
rules. The engine skips an absent bundle direction, while a direction-specific TLM/cycle test reports it as an error.
Exported internal fixed-stage MEM data is an I/O-format numerical view, not a wider-register bit dump.

## SRRC design and accepted-stream reference

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e pulse_shaping_srrc_model \
  --trace --output build/srrc_float
./build/bin/adptsysc --no-quick-exit --run-testbench -e pulse_shaping_srrc_fixed_model \
  --trace --output build/srrc_fixed
```

`--load-tap-json` supplies SRRC design parameters, for example:

```json
{"alpha": 0.35, "rho": 15, "ntaps": 301, "fs": 61200000}
```

Pass that file as `--load-tap-json design.json`. The current testbench uses 61.2 MHz. Interpolation factor `L` is an
architecture constraint; coefficients and their scale are derived internally. Direct `taps` / `coeff` replacement is not
the SRRC design interface.

MEM files are phase-aligned reference rows with raw fixed integer codes, including when exported by the floating runner.
Read `metadata.json` for signal widths and the distinction between repeated input and zero-inserted input. Latency is
metadata (`latency_applied=false`); `--waveform` does not produce an SRRC cycle waveform, and `--load-trace` does not perform
SRRC replay comparison. The Python plot utility currently has no SRRC subcommand.

## Known limitations

The previous numerical refactor passed 232 unit tests and the 13 default model testbenches with GCC 14.2 / SystemC 3.0.1.
Two additional FFT cases reproduced the same failures in the reference build:

| Case | Observed result |
| --- | --- |
| TLM FFT with `--fixedpoint-eval` and default tolerance | A complex bin had error 0.125 with effective tolerance 0.0625. |
| Cycle FFT with `--waveform` | Native fixed-point tracing reported `E307 index out of range`. |

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e r2sdf_fft_tlm --fixedpoint-eval
./build/bin/adptsysc --no-quick-exit --run-testbench -e r2sdf_fft_cycle \
  --waveform --trace --output build/fft_vcd
```

These are recorded observations in that environment, not a claim about every SystemC SDK. A passing default testbench
does not establish either of those optional paths as verified. Current regression details and reproduction scripts are
provided with the delivery notes; use matching architecture and Q-format settings when comparing exports.
