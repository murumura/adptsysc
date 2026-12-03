# Trace API and export contracts

Architecture: [design.md](design.md). Commands: [usage.md](usage.md).
This document distinguishes accepted samples, numerical views and stored-bit words.

## Writer ownership

`OutputFile<E>` owns project model exports. `open(ctx, path)` creates parent directories; callers close files with
`close(ctx)` before comparison or returning from a testbench. This matters because the CLI defaults to quick exit.
The shared writer helpers are in `common.hh`; numerical modules do not define competing trace writer classes.

| API | Contract |
| --- | --- |
| `write_line(text)` | Append the supplied row and its newline. The caller defines its format. |
| `write_kvstr(key, value)` | Human-readable key/value metadata. |
| `write_syscfx_hexword<E>(out, value)` | Quantize through `E::Fxpt_T` and append its word representation. |
| `write_signal_mem(ctx, dir, files, model, signal, value, bit_width=0)` | Lazily open `<model>.<signal>.mem` in the supplied file map and append one value. |
| `write_valid_mem(ctx, dir, files, model, valid)` | Append literal `0` or `1` to `<model>.output_valid.mem`. |
| `close_signal_mem(ctx, files)` | Close the opened signal files before comparison or exit. |

For `write_signal_mem`, an explicit `bit_width` selects a signed integer-code path with integer width equal to word width.
Use it for raw integer codes, coefficients, counters or phases, rather than assuming it supplies a fractional Q format.
Without an explicit width, integral values use architecture input/output/accumulator widths according to the signal name,
with a 64-bit fallback. Native fixed-point values use their native word formatter; other numeric values are converted
through the architecture fixed-point type.

## File formats

| File | Meaning | Comparison use |
| --- | --- | --- |
| Signal `*.mem` | One hex word per declared sampling event; validity files contain `0`/`1`. | Exact word comparison or RTL `$readmemh`, using the declared format. |
| Tap `*.taps.mem` | A coefficient ROM word per row, with model-specific Q-format metadata. | RTL ROM loading and coefficient checks. |
| SRRC `*.float.mem` | Legacy decimal floating reference coefficients. | Numerical inspection; this is not hexadecimal `$readmemh` data. |
| `*.trace` | Calls, phases, validity, indexes and intermediate numerical values. | Human diagnostics. |
| `*.csv` | Named columns of indexes and numerical views for plotting. | Numerical analysis, with the precision of the exported values. |
| `*.json` | Design/configuration, coefficients, export metadata or case summaries. | Parse and validate the documented fields. |
| `*.vcd` | Signals from implemented cycle-model instrumentation. | Timing inspection. A cycle-model name alone does not guarantee VCD support. |

Signal/ROM MEM rows contain no indexes or comments. Filename extensions do not independently select a format: the
standalone SyscMemory TLM image uses raw `Eval_T` bytes by default and hex words with `--fixedpoint-eval`.

## Fixed-point representation

The interpretation of a word requires signedness, word width, fractional width, rounding and overflow policy.
For a signed integer code `q` with `F` fractional bits, the numerical value is `q * 2^(-F)`.
Do not serialize the C++ object representation of `sc_fixed` as a portable numeric format.

`syscfx_to_binword` / `syscfx_to_hexword` strip the native radix prefix and decimal point by default. Keeping a prefix is
an explicit option. The native hex formatter can pad around the radix point, so stripping it is not a general stored-bit
encoder for arbitrary non-nibble-aligned Q formats. Signed architecture exports retain that existing representation.
Unsigned architecture word helpers remove the display sign bit; their hex output is grouped from stored binary bits and
supports non-nibble-aligned fractional widths.

`parse_word_u64(text, base)` validates binary/hex digits and removes a prefix only for its actual radix. Thus `0b00` is a
valid hexadecimal word when `base=16`. Architecture import checks the format and applies sign extension and fractional
scaling. Its current word-import helpers support at most 64 bits.

## Model capability matrix

| Family | Export behavior | `--load-trace` | VCD |
| --- | --- | --- | --- |
| SyscMemory TLM | `--output` is an image file; raw or fixed-point hex according to the mode. | No implementation. | No implementation. |
| SyscMemory cycle | `--output` is a fixed-point hex image file. | No implementation. | No implementation in its current runner. |
| R2SDF FFT TLM | `--trace` enables model/case trace files under an output directory. | No comparison implementation. | Not a VCD runner. |
| R2SDF FFT cycle | `--trace` exports reference/observed vectors and CSV. | No comparison implementation. | Instrumented; see the known VCD limitation in usage. |
| FDAF cycle | Testbench checks the cycle datapath. | No implementation. | No export implementation in its current runner. |
| WBCIC engines | Per-case signal MEM, CSV, human TRACE and tap exports. | Implemented. | No cycle scheduler. |
| WBCIC TLM/cycle | Per-case accepted-output MEM/CSV/TRACE and tap exports. | Implemented. | Implemented by the two cycle runners. |
| SRRC models | Phase-aligned MEM/CSV/TRACE, design metadata and tap exports. | No comparison implementation. | Accepted-stream references, without a VCD scheduler. |

The CLI parses `--load-trace DIR` and enables `trace` for every target; only the WBCIC runners currently consume that
reference directory. For other families, use an external comparison of compatible exported files. Likewise, `--waveform`
does not add instrumentation to a runner that has none.

## WBCIC sampling and numeric views

Case directories preserve model/signal names, for example
`wbcic_decimate_impulse/WbCicDeciMathEngine.upper_comb.mem`.

| Direction / signal | Rows |
| --- | --- |
| M:1 high-rate signal | One per accepted high-rate input. |
| M:1 low-rate signal | One per output-valid result. |
| M:1 `output_valid.mem` | One `0`/`1` aligned with each accepted input. |
| 1:M low-rate signal | One per accepted low-rate input. |
| 1:M high-rate signal | M consecutive rows per accepted input, in phase order 0 through M-1. |
| TLM/cycle `output.mem` | Accepted outputs, rather than an entry for every clock or transaction attempt. |

Stalls do not append a signal sample merely because time or a testbench call advances. CSV/TRACE retain indexes or phases
for inspection. A numerical engine trace is not itself a clock-level waveform.

Current WBCIC signal exports are architecture-I/O-format views through `E::Fxpt_T` (SC_TRN / SC_WRAP for the supplied
architectures). Wider internal fixed-point stages are not exported as bit-exact register dumps: trace fields first become
numerical views, and MEM narrows those views to I/O format. CSV uses floating values and can also lose wide-register
precision. A future register-level dump needs an explicit width, binary point and sampling contract.

Tap ROM exports use a separate signed Q2.30 encoding: 32 word bits, 2 integer bits, convergent rounding and saturation
settings recorded in the JSON `rom` object. Their encoder writes the exact 32 stored bits independently of the I/O format.

## SRRC phase-aligned exports

SRRC fixed-model transport uses signed integer codes. Input, coefficient, accumulator and output widths come from the
resolved `SrrcConfig` and are recorded in each case's `metadata.json`. The floating CLI runner also exports fixed-reference
MEM data for comparison; numerical floating results are available in CSV/TRACE.

Each signal file is aligned to a high-rate reference row, including the full mathematical tail. In those rows, `input`
repeats the accepted input across its phases, while `inserted` describes the actual zero-inserted high-rate sequence.
Read `input_mem_semantics`, `signal_widths`, `input_samples` and `output_samples` in metadata before using the files as
stimulus. They are not all low-rate accepted-input streams.

The recorded full-tail length is `Ninput * L + ntaps - 1`, with up to `L-1` padding zeros. `latency_applied=false` documents
that no DUT register latency is inserted by this reference. `output_valid` marks exported reference rows, not hardware
clock cycles. SRRC exports both full coefficient words and per-phase coefficient words where the runner requests them.

## JSON configuration

WBCIC accepts a flat direction document or a bundle such as
`{"decimator": {...}, "interpolator": {...}}`. The domain-owned `load_tap_config` performs file reading and direction
selection; `load_tap_hyperparams` is the testbench wrapper.

| Selection | Missing bundle direction | Flat document |
| --- | --- | --- |
| Engine sweep (`TapSelection::matching`) | Skip that direction. | Load only when its `direction` matches. |
| Direction-specific test (`TapSelection::required`) | Report an error. | Pass to model validation. |

Topology models verify taps against the M/K/b architecture. FIR references can accept custom finite coefficients of the
expected length. Update at the allowed reset/start state; successful updates reset histories. Failed updates retain the
previous valid configuration.

SRRC uses `--load-tap-json` for design parameters such as alpha, rho, tap count, sample rate and quantization settings.
Coefficients are derived internally; externally supplied `taps`, `coeff` or coefficient scale are not writable design
inputs. The interpolation factor remains an architecture constraint.

## Regression procedure

1. Use separate clean reference and output directories with compatible architecture, coefficients and numeric settings.
2. Generate exports, explicitly close writers, then compare the files required by that model's contract.
3. For WBCIC replay, preserve the relative case directory and class filenames expected by `--load-trace`.
4. Interpret row counts using acceptance, rate and phase; align any DUT latency outside a mathematical reference.
5. Compare stored words for bit-level checks and CSV values for numerical analysis. VCD dates are metadata, not timing data.

```bash
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_engine \
  --trace --output build/reference/wbcic
./build/bin/adptsysc --no-quick-exit --run-testbench -e wideband_cic_decimator_engine \
  --load-trace build/reference/wbcic --output build/current/wbcic
```

WBCIC rejects comparing a case with its own output directory. Keep output directories clean so old MEM files do not enter
a directory-based comparison. A changed word width, row policy or filename is an export-contract change and needs matching
RTL, comparison and plotting updates.
