# ADPT Command-Line Options

This document summarizes the command-line options supported by `adptsysc`.

Basic form:

```bash
./build/bin/adptsysc [options] file...
```

---

## General Options

### `--help`

Show usage information and exit.

Example:

```bash
./build/bin/adptsysc --help
```

---

### `--verbose`

Enable detailed diagnostic output.

Example:

```bash
./build/bin/adptsysc --verbose
```

---

### `--directory=<dir>`, `-C <dir>`

Change working directory to `<dir>` before running.

Examples:

```bash
./build/bin/adptsysc --directory=work
```

```bash
./build/bin/adptsysc -C work
```

---

### `--chroot=<dir>`

Treat `<dir>` as the virtual root directory when resolving paths.

Example:

```bash
./build/bin/adptsysc --chroot=/tmp/adpt_root
```

---

## Color & Diagnostics

### `--color-diagnostics`

Enable automatic colored diagnostics when stderr is a terminal.

Equivalent to:

```bash
--color-diagnostics=auto
```

---

### `--color-diagnostics=auto`

Use colored diagnostics only when stderr is a terminal.

Example:

```bash
./build/bin/adptsysc --color-diagnostics=auto
```

---

### `--color-diagnostics=always`

Always enable colored diagnostics.

Example:

```bash
./build/bin/adptsysc --color-diagnostics=always
```

---

### `--color-diagnostics=never`

Disable colored diagnostics.

Example:

```bash
./build/bin/adptsysc --color-diagnostics=never
```

---

### `--no-color-diagnostics`

Disable colored diagnostics.

Equivalent to:

```bash
--color-diagnostics=never
```

---

### `--fatal-warnings`

Treat warnings as errors.

Example:

```bash
./build/bin/adptsysc --fatal-warnings
```

---

### `--no-fatal-warnings`

Do not treat warnings as errors.

Example:

```bash
./build/bin/adptsysc --no-fatal-warnings
```

---

## Execution & Threading

### `--quick-exit`

Use quick-exit behavior for faster shutdown.

Example:

```bash
./build/bin/adptsysc --quick-exit
```

---

### `--no-quick-exit`

Disable quick-exit behavior and use normal C++ teardown.

Example:

```bash
./build/bin/adptsysc --no-quick-exit
```

---

## Input / Output Options

### `-o <file>`, `--output=<file>`

Set the output image path. The `syscmem` TLM target writes raw `Eval_T` bytes by default and hex fixed-point `.mem` with `--fixedpoint-eval`. The `syscmem_cycle` target always stores fixed-point values and writes hex `.mem`. WBCIC uses this path as an output directory.

Examples:

```bash
./build/bin/adptsysc -o out.bin
```

```bash
./build/bin/adptsysc --output=out.bin
```

---

### `--out-shared`

Allow shared output behavior.

Example:

```bash
./build/bin/adptsysc --out-shared
```

---

## File I/O Options

### `--input=<file>`

Load exactly 128 `syscmem` TLM elements before the testbench starts. Without `--fixedpoint-eval`, the file is raw `Eval_T` bytes. With `--fixedpoint-eval`, the file contains one `E::Fxpt_T` hex word per line and is compatible with `$readmemh`. Incomplete or extra data is rejected.

```bash
./build/bin/adptsysc --run-testbench -e syscmem --input=init.bin --output=out.bin
./build/bin/adptsysc --run-testbench -e syscmem --fixedpoint-eval --input=init.mem --output=out.mem
```

---

### `--load-tap-json=<file>`

Load WBCIC decimator/interpolator FIR coefficients from JSON through `update_hyperparams`.

```bash
./build/bin/adptsysc --run-testbench -e wideband_cic_decimator_engine --load-tap-json=taps.json
```

---

## Target / Architecture Options

### `-e <target>`, `--emulation=<target>`

Select emulation target.

Supported targets:

| Target | Description |
|---|---|
| `syscmem` | SystemC memory model |
| `r2sdf_fft_tlm` | Radix-2 SDF FFT/IFFT TLM model |

Examples:

```bash
./build/bin/adptsysc -e syscmem
```

```bash
./build/bin/adptsysc --emulation=r2sdf_fft_tlm
```

---

## FFT / IFFT Options

### `--fft`

Run the R2SDF FFT TLM testbench in FFT mode.

This is the default mode when `--ifft` is not specified.

Example:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --fft --verbose
```

---

### `--ifft`

Run the R2SDF FFT TLM testbench in IFFT mode.

This option is mainly used with:

```bash
-e r2sdf_fft_tlm --run-testbench
```

Example:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --ifft --verbose
```

Behavior:

```text
Without --ifft:
  verify_cmplxfft()
  verify_realfft()

With --ifft:
  verify_cmplxifft()
```

The same `r2sdf_fft_tlm` architecture is used for both FFT and IFFT.  
IFFT is selected as a runtime/testbench mode, not as a separate architecture.

---

## Numeric Options

### `--fixedpoint-eval`

Enable fixed-point-style evaluation.

When enabled, testbench input and golden output are quantized through the architecture fixed-point type, for example:

```cpp
using Fxpt_T = sc_dt::sc_fixed<16, 12>;
```

Example:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --fixedpoint-eval --verbose
```

---

### `--fixedpoint-tol=<value>`

Set comparison tolerance when fixed-point evaluation is enabled.

Example:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm \
  --fixedpoint-eval \
  --fixedpoint-tol=1e-2 \
  --verbose
```

---

## Simulation & Debug Options

### `--run-testbench`

Run the SystemC testbench for the selected emulation target.

Example:

```bash
./build/bin/adptsysc --run-testbench -e syscmem
```

---

### `--trace`, `--load-trace DIR`, `--waveform`

`--trace` writes WBCIC `.trace` for manual debug, one `.mem` per signal for comparison, and `.csv` for Python plots. Tap ROM exports use `.mem` plus tap hyperparameters in `.json`. `--load-trace DIR` compares each new MEM word with files under `DIR` and enables tracing automatically. `--waveform` reserves VCD capture for cycle models. See [Trace and JSON interface](../README.md) for paths, naming, and Q formats.

```bash
./build/bin/adptsysc --run-testbench -e wideband_cic_decimator_engine --trace -o build/wbcic_testvectors
./build/bin/adptsysc --run-testbench -e wideband_cic_decimator_engine --load-trace prior/wbcic_testvectors
```

---

## Memory Timing Options

### `--mem-read-delay-cycles=<n>`

Set memory read delay in cycles.

`<n>` must be non-negative.

Example:

```bash
./build/bin/adptsysc --mem-read-delay-cycles=1
```

---

### `--mem-write-delay-cycles=<n>`

Set memory write delay in cycles.

`<n>` must be non-negative.

Example:

```bash
./build/bin/adptsysc --mem-write-delay-cycles=1
```

---

## Examples

### Show help

```bash
./build/bin/adptsysc --help
```

---

### Run SystemC memory testbench

```bash
./build/bin/adptsysc --run-testbench -e syscmem --verbose
```

---

### Run R2SDF FFT TLM testbench

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --verbose
```

---

### Run R2SDF IFFT TLM testbench

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --ifft --verbose
```

---

### Run R2SDF FFT TLM testbench with fixed-point-style comparison

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm \
  --fixedpoint-eval \
  --fixedpoint-tol=1e-2 \
  --verbose
```

---

### Run R2SDF IFFT TLM testbench with fixed-point-style comparison

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm \
  --ifft \
  --fixedpoint-eval \
  --fixedpoint-tol=1e-2 \
  --verbose
```

---

### Run R2SDF IFFT TLM testbench with memory delays

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --ifft --verbose \
  --mem-write-delay-cycles=1 \
  --mem-read-delay-cycles=1
```

---

### Run R2SDF FFT TLM testbench with internal trace enabled

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --trace --verbose
```

---

### Load a raw binary memory image

```bash
./build/bin/adptsysc --run-testbench -e syscmem --input=init.bin --output=final.bin
```

---

### Save SystemC fixed-point memory as `$readmemh` text

```bash
./build/bin/adptsysc --run-testbench -e syscmem --fixedpoint-eval --output=fixed_dump.mem
```

SystemVerilog:

```systemverilog
$readmemh("fixed_dump.mem", mem);
```

---

### Load SystemC fixed-point memory from `$readmemh` text

```bash
./build/bin/adptsysc --run-testbench -e syscmem --fixedpoint-eval \
  --input=initial.mem --output=final.mem
```

SystemVerilog:

```systemverilog
$readmemh("final.mem", mem);
```

---

## Notes

### FFT and IFFT share the same architecture

The R2SDF TLM model uses one architecture name:

```text
r2sdf_fft_tlm
```

Both FFT and IFFT are handled inside the same model.

FFT mode:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm
```

IFFT mode:

```bash
./build/bin/adptsysc --run-testbench -e r2sdf_fft_tlm --ifft
```

---

### IFFT scaling convention

The current R2SDF FFT TLM architecture uses:

```cpp
static constexpr bool scale_each_stage = false;
```

Therefore IFFT uses final output scaling:

```text
IFFT output = inverse transform result / N
```

The FFT path remains unscaled.

---

### Fixed-point export convention

The architecture defines the fixed-point type and word format:

```cpp
using Fxpt_T = sc_dt::sc_fixed<16, 12>;

static constexpr int fx_word_bits = 16;
static constexpr int fx_integer_bits = 12;
static constexpr int fx_frac_bits = fx_word_bits - fx_integer_bits;
static constexpr bool fx_signed = true;
```

For `syscmem` TLM, `--fixedpoint-eval --output=image.mem` writes Q-format hexadecimal words for `$readmemh`.
The same flag selects hex `.mem` for `--input`; otherwise these paths use raw `Eval_T` bytes.

Do not use raw C++ object bytes for `sc_fixed` regression comparison.

---

### Memory delay options

The memory delay options only affect the timing model:

```bash
--mem-read-delay-cycles=<n>
--mem-write-delay-cycles=<n>
```

They do not change FFT/IFFT numerical behavior.
