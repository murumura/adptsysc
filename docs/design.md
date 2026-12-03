# Architecture and build design

Development rules: [agent.md](agent.md). Runtime commands: [usage.md](usage.md).
Export formats and sample alignment: [trace_api.md](trace_api.md).

## Repository responsibilities

| Location | Responsibility |
| --- | --- |
| `src/adptsysc/common.hh` | Shared validation, bit/integer/string tools and optional SystemC fixed-point export helpers. |
| `src/adptsysc/object.hh` | Object and mutable-hyperparameter interfaces. |
| `src/adptsysc/arch.hh` | Compile-time architecture traits, numeric types and implementation aliases. |
| `src/adptsysc/adpt-*.hh` | Adaptive-filter algorithms, state, quantization, factories and stream interfaces. |
| `src/adptsysc/*-common.hh`, `*-engine.*` | Domain-specific shared arithmetic and numerical engines. |
| `src/adptsysc/*-tlm.*`, `*-cycle.*` | Transactions, timing, processes and hardware-facing interfaces. |
| `src/adptsysc/*-test.cc`, `*-testbench.hh` | Stimulus, reference comparisons and test exports. |
| `CMakeLists.txt`, `cmake/` | Dependency discovery, build modes, source registration and generated translation units. |
| `doc/` | Development rules, architecture, usage and trace contracts. |

Production arithmetic and generic helpers remain independent of test utilities. Testbench implementations can consume
the production interfaces. A numerical engine does not acquire cycle behavior merely because it exposes latency metadata.

## Model layers

| Layer | Advances when | Owns |
| --- | --- | --- |
| Numerical engine | A sample/block is accepted by its API | Arithmetic, histories, multirate phase and sample counters. |
| TLM model | A transaction is accepted | Payload validation, response, modeled delay and calls into arithmetic. |
| Cycle model | Clock/process rules and handshakes permit progress | Registers, scheduling, reset and valid/ready behavior. |
| Testbench | Its stimulus/checking schedule advances | Input generation, independent reference, assertions and output files. |

Reset and accepted-stream semantics are part of each interface. A stalled input does not advance the numerical phase or
sample counters; observational trace state can describe the unaccepted call. Hyperparameter updates validate before
commit. Models that require reset before retuning enforce that state restriction.

The current WBCIC TLM/cycle implementations are floating-point timing models and reject `--fixedpoint-eval`.
The WBCIC engine supports its fixed-point mode. SRRC's two CLI models are accepted-stream references: one input returns
`L` high-rate samples, and the fixed model uses native `sc_fix` arithmetic with integer-code transport. SRRC's `rho`
describes pulse sampling, while `L` is the architecture interpolation factor. Its latency field is metadata, not a pipeline.

## Shared tools and definition ownership

Generic checks use `require_arg`, `require_runtime`, or `require<ExceptionT>` according to the error contract.
`ceil_log2`, `is_pow2`, wrapping and case conversion have one implementation in the shared layer. Domain-specific JSON
selection remains with WBCIC. Complex multiplication specifies operand order, including `conj(a) * b` where required.

Header definitions must obey ODR. In particular, moving a non-template function into a `.cc` file instantiated for many
architectures would create multiple definitions. Inline shared helpers or a single owning translation unit avoid that.
WBCIC and SRRC engine sources each own non-template helpers and therefore compile once, even though they provide more
than one public runner.

## Build modes and dependencies

CMake requires version 3.27 or newer and requests C++20 without compiler language extensions. The code uses an available
128-bit compiler integer where explicitly guarded. SystemC models require SystemC 3.0 or newer.

| Mode | Main options | Products | SystemC |
| --- | --- | --- | --- |
| Runtime models | `ADPT_TESTONLY=OFF` | `adptsysc_lib`, `bin/adptsysc`, plotting scripts | Required. |
| Runtime plus tests | Above plus `ADPT_TEST=ON` | Runtime products and `bin/adptsysc-test` | Required. |
| DSP/adaptive unit tests | `ADPT_TEST=ON`, `ADPT_TESTONLY=ON`, `ADPT_TEST_DSPLIB=ON` | Test library and executable | Not required unless utility tests are also enabled. |
| Native fixed-point utility tests | `ADPT_TEST=ON`, `ADPT_TESTONLY=ON`, `ADPT_TEST_UTILS=ON` | Test library and executable | Required and linked to the test dependency chain. |
| Adaptive-only | `ADPT_ADAPTIVE_ONLY=ON` | `adpt_adaptive_filters`, `bin/adptsysc-adaptive-test` | Not discovered or linked. |

`ADPT_TESTONLY=ON` requires `ADPT_TEST=ON`. `ADPT_TEST_DSPLIB` includes adaptive tests as well as DSP/design tests.
`ADPT_TEST_UTILS` selects native SystemC utility tests. Adaptive-only uses its own early-return path and test registration.

`cmake/Dependencies.cmake` resolves Eigen, nlohmann/json and, for test modes, GoogleTest. It prefers installed package
targets or supplied/existing source directories, then uses its pinned FetchContent declarations when necessary.
`cmake/FindSystemC.cmake` honors `SystemC_ROOT`, `SYSTEMC_ROOT` and `SYSTEMC_HOME`, detects the version from SDK headers,
and supplies `SystemC::systemc` with its include and thread requirements. Legacy result variables remain available.
SystemC AMS remains optional for runtime builds. ASan/UBSan and TSan are mutually exclusive options.

`adptsysc-test.cc` supplies the main unit runner's `main()`; the adaptive-only executable uses `GTest::gtest_main`.
When tests link SystemC, CMake uses `src/adptsysc/gtest-sc-main.cc` if
present, or generates a small `generated/gtest-sc-main.cc` stub. The runtime executable separately uses
`src/adptsysc/adptsysc-entry.cc`; the test stub is not a runtime entry point.

## Per-architecture wrapper workflow

![Template instantiation workflow](cmaketemplate.png)

The figure describes the mechanism. Some illustrative source names in it are historical; the current source/target
mapping below is authoritative for this snapshot.

1. `adpt_register_template_source(SOURCE TARGETS ... [FEATURE_DEFINE ...])` records valid combinations.
2. For each architecture, `adpt_instantiate_templates` writes one wrapper under the build tree.
3. A wrapper defines `ADPT_TARGET`, optionally a feature macro, and includes the original implementation `.cc`.
4. The generated-file list reaches the caller through `PARENT_SCOPE` and is added to `adptsysc_lib`.

An actual wrapper has this form, with a configure-time absolute source path:

```cpp
#define ADPT_TARGET R2SdfFFTTLMArch
#define ADPT_ENABLE_R2SDF 1
#include "/path/to/sysc/src/adptsysc/sysc-r2sdffft-tlm.cc"
```

Its generated path is `build/src/adptsysc/sysc-r2sdffft-tlm.cc.R2SdfFFTTLMArch.cc`.
The original file is compiled through this wrapper, rather than being added directly as another translation unit.

| Source under `src/adptsysc/` | Wrapper architecture(s) | Feature define |
| --- | --- | --- |
| `cmdline.cc`, `common.cc`, `adptsysc-main.cc` | Every entry in `ADPT_TARGETS` | None. |
| `sysc-mem-tlm.cc` | `SyscMemArch`, `R2SdfFFTTLMArch` | `ADPT_ENABLE_SYSC_MEM` |
| `sysc-r2sdffft-tlm.cc` | `R2SdfFFTTLMArch` | `ADPT_ENABLE_R2SDF` |
| `sysc-mem-cycle.cc` | `SyscMemoryCycleArch` | `ADPT_ENABLE_SYSC_MEM_CYCLE` |
| `sysc-r2sdffft-cycle.cc` | `R2SdfFFTCycleArch`, `OverlapSaveFdafCycleArch` | `ADPT_ENABLE_R2SDF_CYCLE` |
| `ovsfdaft-cycle.cc` | `OverlapSaveFdafCycleArch` | `ADPT_ENABLE_FDAF_CYCLE` |
| `sysc-psSrrc-engine.cc` | `PulseShapeSrrcSharedArch` once | `ADPT_ENABLE_SRRC_ENGINE` |
| `sysc-wbcic-engine.cc` | `WbCicDeciArch` once | `ADPT_ENABLE_WBCIC_ENGINE` |
| `sysc-wbcic-tlm.cc` | `WidebandCicDecimatorTLMArch` | `ADPT_ENABLE_WBCIC_TLM` |
| `sysc-wbcic-tlm.cc` | `WidebandCicInterpolatorTLMArch` | `ADPT_ENABLE_WBCIC_INTERP_TLM` |
| `sysc-wbcic-cycle.cc` | `WidebandCicDecimatorCycleArch` | `ADPT_ENABLE_WBCIC_CYCLE` |
| `sysc-wbcic-cycle.cc` | `WidebandCicInterpolatorCycleArch` | `ADPT_ENABLE_WBCIC_INTERP_CYCLE` |

The SRRC owner explicitly instantiates the floating and fixed runner entry points. The WBCIC owner explicitly provides
both engine architecture runners. Registering either owner again for the second architecture would duplicate its shared
non-template definitions. Header-only adaptive algorithms are selected through their optimizer factory, not by adding
each algorithm to the runtime architecture wrapper list.

## Configuration and runtime dispatch

`src/adptsysc/config.h.in` is the maintained configuration template. CMake writes its result to
`<build>/include/adptsysc/config.hh`; this include directory precedes the source include directory. The checked-in source
`config.hh` is a snapshot/fallback, not the generated header used by a configured build.

This keeps test-only and runtime builds independent: configuring one build does not overwrite the other build's feature
macros or write into the source tree. Wrapper files, the optional GoogleTest stub, and copied plotting scripts also belong
to the build tree.

Build-time `HAVE_<Architecture>` macros describe available implementations. Runtime `-e` selects one of those architecture
names. `--fft`/`--ifft` selects a transform mode within an FFT architecture; it does not create another architecture.
The first architecture is used for initial argument parsing, then `redo_main` dispatches to the selected implementation.

## Adding or changing a model

For a new runtime model, keep these pieces consistent:

1. Architecture traits and `Impl_T` in `arch.hh`.
2. Model declaration, implementation and explicit instantiation ownership.
3. `ADPT_TARGETS` and valid source/target registrations in CMake.
4. Any new `HAVE_<Architecture>` entry in `config.h.in`.
5. Accepted CLI name/help in `cmdline.cc` and dispatch in `adptsysc-main.cc`.
6. Tests, capability documentation, and export/plot support where applicable.

For an adaptive-only algorithm, update its algorithm/factory interface and adaptive tests instead of assuming it needs
all runtime-model steps. Non-dependent template names must be declared before use; dependent base members may require
`this->` or explicit qualification.

When diagnosing a build failure, inspect the generated wrapper and compile command first. An undefined template symbol
suggests a missing owning instantiation or source registration. A duplicate symbol suggests multiple owners. A missing
trait can indicate an invalid source/architecture combination. SystemC headers and libraries must belong to a compatible
SDK and C++ build configuration.

## Verification boundary

Use the relevant CMake mode and CTest, then run affected model testbenches. Numerical refactoring also compares accepted
outputs, phase/counters and exported words against an independent reference or a recorded compatible baseline.
The current snapshot retains two separately recorded FFT limitations observed with SystemC 3.0.1: default-tolerance TLM
fixed-point FFT comparison, and cycle FFT VCD index access. See [usage.md](usage.md#known-limitations) for reproduction.
