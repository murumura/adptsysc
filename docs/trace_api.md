# Trace API and file contract

`OutputFile<E>` is the sole writer for model exports. `open(ctx, path)` creates parent directories, and every caller explicitly calls `close(ctx)` before comparison or process exit. `write_line` writes human `.trace`, CSV rows, or a hexadecimal MEM word; `write_syscfx_hexword<E>` converts a value through `E::Fxpt_T` and writes one Q-format word. `write_kvstr` provides compact human-readable metadata. Do not add a parallel trace writer class.

| Extension | Owner / layout | Purpose |
| --- | --- | --- |
| `.json` | `WbCicDeciFirRef.taps.json` or `WbCicInterpFirRef.taps.json` | Tap input and ideal tap output; `update_hyperparams` validates M/K/b and direction. |
| `.mem` | `<Class>.<signal>.mem`; tap ROM uses `<Class>.taps.mem` | One hexadecimal word per valid sample, no comments or indexes; `$readmemh` and exact word comparison. |
| `.trace` | `<Class>.trace` | Human-readable calls, phases, valid flags, intermediate values; never parsed as a golden reference. |
| `.csv` | `<Class>.csv` | Floating numerical values and output indexes for Python analysis and plots. |
| `.vcd` | Cycle model, activated by `--waveform` | Timing waveform; the math engine does not produce VCD. |

Each WBCIC test case has its own directory, so class and signal names stay stable: `wbcic_decimate_impulse/WbCicDeciMathEngine.upper_comb.mem`. M:1 high-rate signals contain one word per accepted input; M:1 low-rate signals contain one word per output-valid result. `WbCicDeciMathEngine.output_valid.mem` aligns with accepted inputs and uses literal `0`/`1`. In 1:M, low-rate signals contain one word per accepted input; high-rate signals contain M consecutive words per input, in phase order 0 through M−1. Stalls never append a MEM word. The CSV and TRACE retain explicit index/phase context for inspection.

For existing architecture traits, signal words use `E::Fxpt_T` (SC_TRN / SC_WRAP), including the FIR output that RTL testbenches can load directly. For internal fixed stages with a wider format, the current MEM is a quantized view in the architecture I/O format; it is not a bit-exact wider register dump. The numeric CSV remains available to determine whether narrowing lost information. Tap ROM words have their own signed Q2.30, `SC_RND_CONV` / `SC_SAT` format recorded in the tap JSON.

The topology engines validate any JSON taps against the coefficients implied by M/K/b, then reset. This prevents a tap file from silently changing an independent FIR reference while leaving the CIC topology unchanged. The FIR reference classes accept coefficient replacements of the expected length and reset their history. CLI `--load-tap-json file.json` loads a single `direction` document, or `{"decimator": {...}, "interpolator": {...}}`; `--load-trace DIR` compares all newly generated case MEM files to those under `DIR`.
