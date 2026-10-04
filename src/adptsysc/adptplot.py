#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wbcic_models import (WbCicParams, compensated_cic_taps, decimate_m_to_1, decimator_taps,
                          frequency_response, interpolate_1_to_m, interpolator_taps)

def apply_style():
  """Apply ZepolA-like gray theme styling."""
  plt.rcParams.update({
    "figure.facecolor": "#ada6a6",
    "savefig.facecolor": "#ada6a6",

    "axes.facecolor": "#ada6a6",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 1.0,
    "axes.labelcolor": "#000000",
    "axes.titlecolor": "#000000",

    "axes.grid": True,
    "grid.color": "#888888",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "grid.linestyle": "--",

    "font.size": 10,
    "font.family": "sans-serif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,

    "xtick.color": "#000000",
    "ytick.color": "#000000",

    "lines.linewidth": 1.5,
    "lines.antialiased": True,

    "legend.frameon": False,
  })


# PSD PLOT
def plot_psd(freqs, psd,
             fs,
             title="PSD",
             out=None,
             log_freq=False,
             linear=False):

  apply_style()

  freqs = np.asarray(freqs)
  psd = np.asarray(psd)

  if not linear:
    psd = 10.0 * np.log10(np.maximum(psd, 1e-20))

  fig = plt.figure(figsize=(9.6, 4.0), facecolor="#ada6a6")
  ax = fig.add_axes([0.08, 0.12, 0.90, 0.80])
  ax.set_facecolor("none")

  ax.plot(freqs, psd, color="#000000", linewidth=2.0, zorder=5)

  if log_freq:
    ax.set_xscale("log")
    ax.set_xlim([max(1.0, freqs[1]), fs / 2])
  else:
    ax.set_xlim([0, fs / 2])

  ax.set_ylim([-160, 0])
  ax.set_yticks(np.arange(-160, 20, 20))

  x_max = fs / 2
  if x_max >= 500:
    ax.set_xticks(np.arange(0, 501, 100))

  ax.set_xlabel("Frequency (Hz)")
  ax.set_ylabel("PSD (dB/Hz)")
  ax.set_title(title, pad=12)

  for s in ax.spines.values():
    s.set_color("#000000")
    s.set_linewidth(1.0)

  if out:
    plt.savefig(out, dpi=150,
                facecolor=fig.get_facecolor(),
                bbox_inches="tight")
  else:
    plt.show()

  plt.close(fig)


# ZPK PLOT
def plot_zpk(zeros, poles, k, title="ZPK", out=None):
  apply_style()

  fig = plt.figure(figsize=(5.2, 5.2), facecolor="#ada6a6")
  ax = fig.add_axes([0.10, 0.10, 0.85, 0.85])
  ax.set_facecolor("none")

  # Unit circle
  th = np.linspace(0, 2*np.pi, 512)
  ax.plot(np.cos(th), np.sin(th),
          color="black", linewidth=1.2)

  # Real / Imag axes
  ax.axhline(0, color="#666666", linestyle="--", linewidth=0.6)
  ax.axvline(0, color="#666666", linestyle="--", linewidth=0.6)

  if len(zeros):
    ax.scatter(zeros[:, 0], zeros[:, 1],
               facecolors="none",
               edgecolors="black",
               s=80,
               linewidths=1.6,
               label="Zeros")

  if len(poles):
    ax.scatter(poles[:, 0], poles[:, 1],
               marker="x",
               color="black",
               s=110,
               linewidths=2.2,
               label="Poles")

  ax.set_aspect("equal", adjustable="box")
  ax.set_xlim([-1.8, 1.8])
  ax.set_ylim([-1.8, 1.8])

  ax.set_xlabel("Real")
  ax.set_ylabel("Imag")
  ax.set_title(f"{title}  (k={k:.3f})", pad=10)

  for s in ax.spines.values():
    s.set_color("#000000")
    s.set_linewidth(1.0)

  ax.legend(loc="upper right")

  if out:
    plt.savefig(out, dpi=150,
                facecolor=fig.get_facecolor(),
                bbox_inches="tight")
  else:
    plt.show()

  plt.close(fig)

def zpk_read_meta(path):
  meta = {}
  with open(path) as f:
    for line in f:
      if "=" in line:
        k, v = line.strip().split("=", 1)
        meta[k] = v
  return meta


def plot_fft_trace(csv_path, out_path):
  """Plot complex frame input, SystemC output, independent reference, and their residual."""
  with csv_path.open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
  if not rows:
    raise ValueError(f"Empty FFT trace: {csv_path}")

  names = ("index", "in_re", "in_im", "out_re", "out_im", "ref_re", "ref_im")
  if any(name not in rows[0] for name in names):
    raise ValueError(f"FFT trace columns missing in {csv_path}")
  index = np.array([int(row["index"]) for row in rows])
  if not np.array_equal(index, np.arange(len(rows))):
    raise ValueError(f"FFT sample indices are not consecutive in {csv_path}")
  values = {name: np.array([float(row[name]) for row in rows]) for name in names[1:]}
  error_re = values["out_re"] - values["ref_re"]
  error_im = values["out_im"] - values["ref_im"]
  max_error = np.max(np.hypot(error_re, error_im))

  apply_style()
  fig, (input_ax, output_ax, error_ax) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
  input_ax.plot(index, values["in_re"], label="Input real", color="tab:blue")
  input_ax.plot(index, values["in_im"], label="Input imag", color="tab:orange")
  input_ax.set(ylabel="Input", title=csv_path.stem)
  input_ax.legend()
  for component, color in (("re", "tab:blue"), ("im", "tab:orange")):
    output_ax.plot(index, values[f"out_{component}"], label=f"SystemC {component}", color=color)
    output_ax.plot(index, values[f"ref_{component}"], "--", label=f"Reference {component}", color=color)
  output_ax.set(ylabel="FFT output")
  output_ax.legend(ncol=2)
  error_ax.plot(index, error_re, label="Real error", color="tab:red")
  error_ax.plot(index, error_im, label="Imag error", color="tab:purple")
  error_ax.set(xlabel="Sample index", ylabel="Output - reference",
               title=f"Maximum complex error: {max_error:.3e}")
  error_ax.legend()
  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=160)
  plt.close(fig)
  return max_error


def plot_fft_directory(directory, out_dir):
  paths = sorted(directory.rglob("R2SdfFFT*.csv"))
  if not paths:
    raise FileNotFoundError(f"No FFT CSV traces in {directory}; run with --trace first")
  for path in paths:
    image_path = out_dir / path.relative_to(directory).with_suffix(".png")
    max_error = plot_fft_trace(path, image_path)
    print(f"Saved {image_path}; max complex error={max_error:.3e}")


def plot_wbcic_trace(csv_path, out_path, params, direction, mode):
  """Compare an engine CSV with an independent FIR model, preserving output sample indices."""
  with csv_path.open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
  if not rows:
    raise ValueError(f"Empty WBCIC trace: {csv_path}")

  if direction == "decimate":
    inputs = np.asarray([float(row["input"]) for row in rows])
    valid_rows = [row for row in rows if row["output_valid"] == "1"]
    reference = decimate_m_to_1(inputs, params)
  else:
    inputs = np.asarray([float(row["input"]) for row in rows[::params.m]])
    valid_rows = rows
    reference = interpolate_1_to_m(inputs, params)

  indices = np.asarray([int(row["output_index"]) for row in valid_rows])
  actual = np.asarray([float(row["math_output"]) for row in valid_rows])
  if len(reference) != len(actual) or not np.array_equal(indices, np.arange(len(actual))):
    raise ValueError(f"WBCIC output count or indices disagree with Python: {csv_path}")

  error = actual - reference
  max_error = float(np.max(np.abs(error)))
  if not np.isfinite(max_error) or max_error > 2e-6:
    raise ValueError(f"WBCIC math/Python mismatch in {csv_path}: max error={max_error:.3e}")

  apply_style()
  fig, (signal, residual) = plt.subplots(2, 1, figsize=(10, 6),
                                        gridspec_kw={"height_ratios": [2.2, 1]})
  signal.plot(indices, actual, label="SystemC math", color="black")
  signal.plot(indices, reference, "--", label="Python FIR", color="tab:blue")
  if all(row.get("fixed_output") for row in valid_rows):
    fixed = np.asarray([float(row["fixed_output"]) for row in valid_rows])
    signal.plot(indices, fixed, ":", label="SystemC fixed", color="tab:orange")
  signal.set(title=f"WBCIC {direction} / {mode}  (M={params.m}, K={params.k}, b={params.b})",
             ylabel="Output amplitude")
  signal.legend()
  residual.plot(indices, error, color="tab:red")
  residual.set(title=f"SystemC math - Python FIR, max |error|={max_error:.3e}",
               xlabel="Output sample index", ylabel="Error")
  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=160)
  plt.close(fig)
  return max_error


def plot_wbcic_timing_trace(csv_path, out_path, params):
  """Plot accepted TLM/cycle outputs against the math engine at the output rate."""
  with csv_path.open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
  if not rows:
    raise ValueError(f"Empty WBCIC trace: {csv_path}")
  required = ("output_index", "actual", "math_reference", "error")
  if any(column not in rows[0] for column in required):
    raise ValueError(f"WBCIC timing trace columns missing in {csv_path}")

  indices = np.asarray([int(row["output_index"]) for row in rows])
  actual = np.asarray([float(row["actual"]) for row in rows])
  reference = np.asarray([float(row["math_reference"]) for row in rows])
  reported_error = np.asarray([float(row["error"]) for row in rows])
  error = actual - reference
  if not np.array_equal(indices, np.arange(len(rows))):
    raise ValueError(f"WBCIC output indices are not consecutive in {csv_path}")
  if not all(np.all(np.isfinite(values)) for values in (actual, reference, reported_error)):
    raise ValueError(f"Non-finite WBCIC timing trace value in {csv_path}")
  if not np.allclose(reported_error, error, rtol=1e-10, atol=1e-10):
    raise ValueError(f"WBCIC CSV residual disagrees with output and reference: {csv_path}")
  max_error = float(np.max(np.abs(error)))
  tolerance = 1e-7 * np.maximum(1.0, np.maximum(np.abs(actual), np.abs(reference)))
  if np.any(np.abs(error) > tolerance):
    raise ValueError(f"WBCIC timing/math mismatch in {csv_path}: max error={max_error:.3e}")

  apply_style()
  fig, (signal, residual) = plt.subplots(2, 1, figsize=(10, 6),
                                        gridspec_kw={"height_ratios": [2.2, 1]})
  signal.plot(indices, actual, label=csv_path.stem, color="black")
  signal.plot(indices, reference, "--", label="SystemC math", color="tab:blue")
  signal.set(title=f"{csv_path.stem}  (M={params.m}, K={params.k}, b={params.b})",
             ylabel="Output amplitude")
  signal.legend()
  residual.plot(indices, error, color="tab:red")
  residual.set(title=f"Timing model - math engine, max |error|={max_error:.3e}",
               xlabel="Output sample index", ylabel="Error")
  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=160)
  plt.close(fig)
  return max_error


def plot_wbcic_response(direction, out_path, params, nfft=131072, frequency_max=2.0):
  """Plot the high-rate pre-conversion FIR against frequency divided by the low sample rate."""
  if nfft < len(decimator_taps(params)):
    raise ValueError("--fft-size must be at least the WBCIC FIR length")
  if frequency_max <= 0:
    raise ValueError("--frequency-max must be positive")

  cic = np.ones(1)
  for _ in range(params.k):
    cic = np.convolve(cic, np.ones(params.m))
  cic /= float(params.m ** params.k)
  compensated = compensated_cic_taps(params)
  final = decimator_taps(params) if direction == "decimate" else interpolator_taps(params)
  axis, _ = frequency_response(final, nfft)
  axis *= params.m  # Decimator: f/fs_out; interpolator: f/fs_in (both low-rate axes).

  apply_style()
  fig, ax = plt.subplots(figsize=(10, 5.2))
  for taps, label, color in ((cic, "CIC", "tab:blue"),
                             (compensated, "Compensated", "tab:orange"),
                             (final, "Sharpened output", "tab:green")):
    _, response = frequency_response(taps, nfft)
    gain = abs(response[0])
    magnitude_db = 20 * np.log10(np.maximum(abs(response) / gain, 1e-8))
    ax.plot(axis, magnitude_db, label=label, color=color)

  limit = min(frequency_max, params.m / 2)
  for image_center in range(1, int(limit) + 1):
    ax.axvline(image_center, color="gray", linestyle=":", linewidth=0.8)
  dc_gain_db = 20 * np.log10(abs(np.sum(final)))
  rate = "fs,out" if direction == "decimate" else "fs,in"
  band = "alias" if direction == "decimate" else "image"
  ax.set(xlim=(0, limit), ylim=(-140, 6), xlabel=f"f / {rate} (low-rate frequency axis)",
         ylabel="Magnitude relative to DC (dB)",
         title=f"WBCIC {direction} {band} bands: M={params.m}, K={params.k}, b={params.b}; "
               f"raw DC gain={dc_gain_db:.2f} dB")
  ax.legend()
  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=160)
  plt.close(fig)


def plot_wbcic(directory, out_dir, params, response_only, nfft, frequency_max):
  if not response_only:
    plotted = 0
    for direction in ("decimate", "interpolate"):
      for mode in ("impulse", "constant", "multitone", "random"):
        name = f"wbcic_{direction}_{mode}"
        engine = "WbCicDeciMathEngine" if direction == "decimate" else "WbCicInterpMathEngine"
        csv_path = directory / name / f"{engine}.csv"
        if csv_path.is_file():
          max_error = plot_wbcic_trace(csv_path, out_dir / f"{name}.png", params, direction, mode)
          print(f"PASS {direction}/{mode}: max |SystemC - Python FIR|={max_error:.3e}")
          plotted += 1
    timing_names = {f"{prefix}{direction}{style}.csv"
                    for prefix in ("WbCic", "Wbcic")
                    for direction in ("Decimator", "Interpolator")
                    for style in ("TLM", "Cycle")}
    for csv_path in sorted(path for path in directory.rglob("*.csv") if path.name in timing_names):
      out_path = out_dir / csv_path.relative_to(directory).with_suffix(".png")
      max_error = plot_wbcic_timing_trace(csv_path, out_path, params)
      print(f"PASS {csv_path.relative_to(directory)}: max |timing - math|={max_error:.3e}; saved {out_path}")
      plotted += 1
    if not plotted:
      raise FileNotFoundError(f"No WBCIC CSV traces in {directory}; run a WBCIC testbench or use --response-only")
  for direction in ("decimate", "interpolate"):
    path = out_dir / f"wbcic_{direction}_frequency.png"
    plot_wbcic_response(direction, path, params, nfft, frequency_max)
    print(f"Saved {path}")

def main():
  parser = argparse.ArgumentParser(
    description="DSP plotting tool",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
  )

  sub = parser.add_subparsers(dest="cmd", required=True)

  # PSD
  p_psd = sub.add_parser("psd")
  p_psd.add_argument("--freqs", required=True)
  p_psd.add_argument("--psd", required=True)
  p_psd.add_argument("--fs", type=float, required=True)
  p_psd.add_argument("--title", default="PSD")
  p_psd.add_argument("--log-freq", action="store_true")
  p_psd.add_argument("--linear", action="store_true")
  p_psd.add_argument("--out", required=True)

  # ZPK
  p_zpk = sub.add_parser("zpk")
  p_zpk.add_argument("--zeros", required=True)
  p_zpk.add_argument("--poles", required=True)
  p_zpk.add_argument("--meta", required=True)
  p_zpk.add_argument("--title", default="ZPK")
  p_zpk.add_argument("--out", required=True)

  # WBCIC CSV/FIR comparison and high-rate filter response for both rate directions.
  p_wbcic = sub.add_parser("wbcic")
  p_wbcic.add_argument("--directory", type=Path, default=Path("build/wbcic_testvectors"))
  p_wbcic.add_argument("--out-dir", type=Path)
  p_wbcic.add_argument("--response-only", action="store_true")
  p_wbcic.add_argument("--m", type=int, default=16)
  p_wbcic.add_argument("--k", type=int, default=4)
  p_wbcic.add_argument("--b", type=int, default=0)
  p_wbcic.add_argument("--fft-size", type=int, default=131072)
  p_wbcic.add_argument("--frequency-max", type=float, default=2.0)

  p_fft = sub.add_parser("fft", help="Plot R2SDF FFT/IFFT CSV traces")
  p_fft.add_argument("--directory", type=Path, default=Path("r2sdf_fft_traces"))
  p_fft.add_argument("--out-dir", type=Path)

  args = parser.parse_args()

  if args.cmd == "psd":
    freqs = np.loadtxt(args.freqs)
    psd = np.loadtxt(args.psd)
    plot_psd(freqs, psd,
             fs=args.fs,
             title=args.title,
             log_freq=args.log_freq,
             linear=args.linear,
             out=args.out)
  elif args.cmd == "zpk":
    zeros = np.loadtxt(args.zeros, delimiter=",", skiprows=1)
    poles = np.loadtxt(args.poles, delimiter=",", skiprows=1)

    meta = zpk_read_meta(args.meta)
    k = float(meta.get("k", 1.0))
    title = meta.get("title", "ZPK")

    zeros = zeros.reshape(-1, 3) if zeros.size else np.empty((0, 3))
    poles = poles.reshape(-1, 3) if poles.size else np.empty((0, 3))

    plot_zpk(
        zeros[:, :2],
        poles[:, :2],
        k,
        title=title,
        out=args.out
    )
  elif args.cmd == "wbcic":
    params = WbCicParams(args.m, args.k, args.b)
    out_dir = args.out_dir or args.directory / "plots"
    plot_wbcic(args.directory, out_dir, params, args.response_only,
               args.fft_size, args.frequency_max)
  elif args.cmd == "fft":
    plot_fft_directory(args.directory, args.out_dir or args.directory / "plots")


if __name__ == "__main__":
  main()
