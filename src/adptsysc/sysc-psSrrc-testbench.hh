#pragma once

#include <adptsysc/adptsysc.hh>
#include <adptsysc/common.hh>
#include <adptsysc/sysc-psSrrc-engine.hh>

#include <algorithm>
#include <complex>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace adptsysc::srrc_detail {
namespace fs = std::filesystem;

using Wide = WideInt;

// Exact 128-bit dot product + integer quantizer
inline std::int64_t integer_output(Wide dot, const SrrcConfig &c) {
  Wide value = wrap_to_width(dot, c.acc_w);

  // 2. Rounding
  if (c.shift < 0) {
    value <<= -c.shift;
  } else if (c.shift > 0) {
    const Wide divisor = static_cast<Wide>(1) << c.shift;
    Wide quotient = value / divisor;
    Wide remainder = value % divisor;
    const bool negative = (value < 0);
    if (remainder < 0)
      remainder = -remainder;

    bool increment = false;
    switch (c.rounding) {
    case SrrcRounding::floor:
      increment = negative && (remainder != 0);
      break;
    case SrrcRounding::ceil:
      increment = !negative && (remainder != 0);
      break;
    case SrrcRounding::truncate:
      break;
    case SrrcRounding::nearest_even:
      increment = (remainder > divisor / 2) || (remainder == divisor / 2 && ((quotient & 1) != 0));
      break;
    }
    if (increment)
      quotient += negative ? -1 : 1;
    value = quotient;
  }

  // Saturation
  if (c.saturate && c.out_w > 0 && c.out_w < 128) {
    const Wide limit = static_cast<Wide>(1) << (c.out_w - 1);
    const Wide maximum = limit - 1;
    if (value < -limit)
      value = -limit;
    if (value > maximum)
      value = maximum;
  }

  // truncate output wordlength
  return static_cast<std::int64_t>(wrap_to_width(value, c.out_w));
}

inline json frequency_info(const SrrcConfig &c) {
  const double rate = c.fs / c.rho;
  std::complex<long double> response(0, 0);
  long double dc = 0;
  for (std::size_t k = 0; k < c.ntaps; ++k) {
    dc += c.taps[k];
    const long double angle = -std::acos(-1.0L) * static_cast<long double>(k) / c.rho;
    response += static_cast<long double>(c.taps[k]) * std::complex<long double>(std::cos(angle), std::sin(angle));
  }
  return {{"chip_rate_hz", rate},
          {"flat_band_edge_hz", (1.0 - c.alpha) * rate / 2.0},
          {"ideal_srrc_3db_hz", rate / 2.0},
          {"ideal_stopband_edge_hz", (1.0 + c.alpha) * rate / 2.0},
          {"ideal_two_sided_support_hz", (1.0 + c.alpha) * rate},
          {"measured_float_db_at_half_chip_rate",
           static_cast<double>(20.0 * std::log10(std::abs(response) / std::abs(dc)))}};
}

// Test Data Structures
struct SampleRow {
  std::size_t n{};
  std::size_t phase{};
  std::size_t m{};
  std::int64_t input{}, source_input{}, inserted{}, accumulator{}, fixed{}, fixed_reference{};
  double floating{};
  double floating_reference{};
};

struct CaseData {
  std::string name;
  SrrcConfig config;
  json hyperparams;
  std::vector<SampleRow> rows;
  std::size_t input_samples{};
  double max_float_error{};
  double max_quantization_error{};
  bool quantization_error_valid{false};
};

// Unit Sanity Checks
template <typename E>
void check_configuration() {
  PulseShapingSrrcFixedModel<E> model;
  const auto before = model.get_hyperparams();

  auto rejected = [&](const json &params) {
    bool caught = false;
    try {
      model.update_hyperparams(params);
    } catch (const std::exception &) {
      caught = true;
    }
    require_runtime(caught && model.get_hyperparams() == before, "invalid configuration must be atomic");
  };

  rejected({{"alpha", 1.1}});
  rejected({{"L", E::inter_factor + 1}});
  for (const auto key : {"coeff", "taps", "coeff_scale"}) {
    rejected(json{{key, json::array()}});
  }

  model.update_hyperparams(before);
  require_runtime(model.get_hyperparams() == before, "hyperparameter round trip");

  model.step(13);
  rejected({{"alpha", 0.3}});
}

struct PaperArch : PulseShapeSrrcParams<8, 11, 4, 4, 80> {
  static constexpr std::string_view name = "srrc_paper_table";
};

inline void check_paper_table() {
  PulseShapingSrrcFixedModel<PaperArch> model;
  model.update_hyperparams({{"alpha", 0.35}, {"center", 39.0}});

  const std::vector<std::int64_t> expected{
      2,   2,   0,   -2,  -2,   0,    3,   3,   0,   -4, -4,  0,   4,   4,    -1,   -5,  -4,  3,   9,   7,
      -2,  -11, -10, 2,   12,   9,    -9,  -24, -14, 24, 61,  53,  -21, -126, -176, -79, 193, 567, 894, 1023,
      894, 567, 193, -79, -176, -126, -21, 53,  61,  24, -14, -24, -9,  9,    12,   2,   -10, -11, -2,  7,
      9,   3,   -4,  -5,  -1,   4,    4,   0,   -4,  -4, 0,   3,   3,   0,    -2,   -2,  0,   2,   2,   0,
  };

  require_runtime(model.get_coefficients() == expected, "paper Table I coefficients");
  require_runtime(std::abs(model.srrc_ideal_pulse(18.75, 0.2, 15) + 0.2 / 15.0) < 1e-15, "removable singularity");
  require_runtime(model.esti_coefw_tailenv(0.2, 20) == 11, "tail-resolution estimate");
}

inline std::size_t check_output_quantization() {
  const std::array<std::int64_t, 21> values{0,
                                            1,
                                            -1,
                                            2,
                                            -2,
                                            3,
                                            -3,
                                            5,
                                            -5,
                                            7,
                                            -7,
                                            65535,
                                            -65535,
                                            (std::int64_t(1) << 31) - 1,
                                            -(std::int64_t(1) << 31),
                                            (std::int64_t(1) << 60) + 1,
                                            -(std::int64_t(1) << 60) - 1,
                                            std::int64_t(1) << 61,
                                            -(std::int64_t(1) << 61),
                                            (std::int64_t(1) << 62) - 1,
                                            -(std::int64_t(1) << 62)};

  std::size_t count = 0;
  for (auto rounding : {SrrcRounding::floor, SrrcRounding::truncate, SrrcRounding::nearest_even, SrrcRounding::ceil}) {
    for (const bool saturate : {false, true}) {
      for (const unsigned width : {1u, 12u, 63u}) {
        for (const int shift : {-62, -1, 0, 1, 2, 7, 31, 61, 62}) {
          SrrcConfig config;
          config.acc_w = 63;
          config.out_w = width;
          config.shift = shift;
          config.rounding = rounding;
          config.saturate = saturate;

          for (const auto value : values) {
            sc_dt::sc_fix accumulator(0, 63, 63, sc_dt::SC_TRN, sc_dt::SC_WRAP);
            accumulator = sc_dt::int64(value);
            const auto actual = srrc_detail::quantize_output(accumulator, config);
            require_runtime(srrc_detail::to_stored_integer(actual) == integer_output(static_cast<Wide>(value), config),
                            "output quantization mismatch");
            ++count;
          }
        }
      }
    }
  }
  return count;
}

// Case Execution
template <typename E>
CaseData run_case(const std::string &name, const json &params, std::vector<std::int64_t> samples) {
  PulseShapingSrrcModel<E> floating;
  PulseShapingSrrcFixedModel<E> fixed;
  floating.update_hyperparams(params);
  fixed.update_hyperparams(params);

  const auto c = fixed.get_config();
  require_runtime(floating.get_coefficients() == fixed.get_coefficients(), name + ": coefficient configuration");
  require_runtime(c.inter_factor == E::inter_factor, name + ": interpolation factor");

  const std::size_t history_length = (c.ntaps + E::inter_factor - 1) / E::inter_factor;
  std::deque<std::int64_t> history(history_length, 0);
  std::deque<std::int64_t> wrapped(history_length, 0);

  CaseData result{name, c, fixed.get_hyperparams(), {}, samples.size()};
  const bool has_no_output_shift = c.shift == 0;
  const bool preserves_accumulator_width = c.out_w == c.acc_w && c.acc_w >= c.required_acc_w;
  const bool all_inputs_fit = std::all_of(samples.begin(), samples.end(), [&](std::int64_t sample) {
    return sample == integer_wrap(sample, c.in_w);
  });
  result.quantization_error_valid = has_no_output_shift && preserves_accumulator_width && all_inputs_fit;

  const std::vector<typename E::Eval_T> floating_samples(samples.begin(), samples.end());
  const auto batch_float = floating.interpolate(floating_samples);
  const auto batch_fixed = fixed.interpolate(samples);
  require_runtime(floating.get_input_count() == 0 && fixed.get_input_count() == 0, name + ": batch purity");

  const std::size_t full_length = samples.size() * E::inter_factor + c.ntaps - 1;
  samples.resize(samples.size() + (c.ntaps - 1 + E::inter_factor - 1) / E::inter_factor, 0);

  for (std::size_t n = 0; n < samples.size(); ++n) {
    if (n % 11 == 5) {
      require_runtime(!floating.step(99, false).input_accepted && !fixed.step(99, false).input_accepted,
                      name + ": stalled acceptance");
      require_runtime(floating.get_input_count() == n && fixed.get_input_count() == n, name + ": stalled indices");
    }

    const auto a = floating.step(static_cast<typename E::Eval_T>(samples[n]));
    const auto b = fixed.step(samples[n]);

    require_runtime(a.input_accepted && b.input_accepted && a.input_index == n && b.input_index == n,
                    name + ": input indices");
    require_runtime(a.output_index_begin == n * E::inter_factor && b.output_index_begin == n * E::inter_factor,
                    name + ": output indices");

    history.push_front(samples[n]);
    history.pop_back();
    wrapped.push_front(integer_wrap(samples[n], c.in_w));
    wrapped.pop_back();

    for (std::size_t r = 0; r < E::inter_factor; ++r) {
      long double expected = 0;
      Wide dot = 0;

      for (std::size_t k = 0, tap = r; tap < c.ntaps; ++k, tap += E::inter_factor) {
        expected += static_cast<long double>(history[k]) * c.taps[tap];
        dot += static_cast<Wide>(wrapped[k]) * static_cast<Wide>(c.coeff[tap]);
      }

      const double reference = static_cast<double>(expected);
      const double error = std::abs(static_cast<double>(a.outputs[r]) - reference);
      require_runtime(std::isfinite(static_cast<double>(a.outputs[r])) &&
                          error <= 1e-11 * std::max(1.0, std::abs(reference)),
                      name + ": floating phase " + std::to_string(r));

      const auto integer_reference = integer_output(dot, c);
      require_runtime(b.outputs[r] == integer_reference,
                      name + ": fixed sample " + std::to_string(n * E::inter_factor + r));

      const auto acc_expected = integer_wrap(static_cast<std::int64_t>(dot), c.acc_w);
      const auto &trace = fixed.get_last_trace();
      require_runtime(trace.accumulator[r] == acc_expected, name + ": accumulator trace");
      require_runtime(trace.input == wrapped.front() && trace.inserted[r] == (r == 0 ? wrapped.front() : 0),
                      name + ": input/zero-insertion trace");

      result.max_float_error = std::max(result.max_float_error, error);
      if (result.quantization_error_valid) {
        result.max_quantization_error = std::max(
            result.max_quantization_error, std::abs(static_cast<double>(b.outputs[r]) / c.coeff_scale - reference));
      }

      const std::size_t m = n * E::inter_factor + r;
      if (m < full_length) {
        require_runtime(batch_fixed.at(m) == b.outputs[r] &&
                            std::abs(static_cast<double>(batch_float.at(m)) - reference) <=
                                1e-11 * std::max(1.0, std::abs(reference)),
                        name + ": batch/stream consistency");

        result.rows.push_back({n, r, m, wrapped.front(), samples[n], (r == 0 ? wrapped.front() : 0), acc_expected,
                               b.outputs[r], integer_reference, static_cast<double>(a.outputs[r]), reference});
      }
    }
  }

  require_runtime(result.rows.size() == full_length, name + ": full tail length");
  require_runtime(fixed.get_output_count() == samples.size() * E::inter_factor, name + ": counter relationship");

  const auto snapshot = fixed.get_hyperparams();
  fixed.reset();
  require_runtime(fixed.get_input_count() == 0 && fixed.get_output_count() == 0 && fixed.get_hyperparams() == snapshot,
                  name + ": reset state/configuration");

  PulseShapingSrrcFixedModel<E> fresh;
  fresh.update_hyperparams(params);
  require_runtime(fixed.step(-37).outputs == fresh.step(-37).outputs, name + ": post-reset history");

  return result;
}

template <typename E>
void export_case(Context<E> &ctx, const fs::path &root, const CaseData &data, bool fixed_mode) {
  if (!ctx.arg.trace)
    return;

  const auto case_dir = root / data.name;
  fs::create_directories(case_dir);
  const fs::path prefix = case_dir / (std::string(E::name) + "." + data.name);

  // 1. create .trace file
  auto trace = OutputFile<E>::open(ctx, prefix.string() + ".trace");
  trace->write_line("# SRRC L=" + std::to_string(data.config.inter_factor) +
                    " ntaps=" + std::to_string(data.config.ntaps) + " alpha=" + std::to_string(data.config.alpha) +
                    " rho=" + std::to_string(data.config.rho));
  trace->write_line("# IO Q: in_w=" + std::to_string(data.config.in_w) +
                    " coef_w=" + std::to_string(data.config.coef_w) + " acc_w=" + std::to_string(data.config.acc_w) +
                    " out_w=" + std::to_string(data.config.out_w));
  trace->write_line("# accepted-stream SRRC engine samples; no DUT register latency applied");

  // 2. create .csv file
  auto csv = OutputFile<E>::open(ctx, prefix.string() + ".csv");
  csv->write_line("input_index,phase,output_index,input,source_input,inserted,accumulator,"
                  "fixed_output,fixed_reference,floating_output,floating_reference,error,actual,expected");

  std::map<std::string, std::unique_ptr<OutputFile<E>>> mem_files;
  const std::string_view model_name = E::name;

  const unsigned phase_width = std::max(1u, ceil_log2(data.config.inter_factor));

  // 3. output .mem, .csv and .trace
  for (const auto &r : data.rows) {
    write_signal_mem(ctx, case_dir, mem_files, model_name, "input", r.input, data.config.in_w);
    write_signal_mem(ctx, case_dir, mem_files, model_name, "inserted", r.inserted, data.config.in_w);
    write_signal_mem(ctx, case_dir, mem_files, model_name, "accumulator", r.accumulator, data.config.acc_w);
    write_signal_mem(ctx, case_dir, mem_files, model_name, "output", r.fixed, data.config.out_w);
    write_signal_mem(ctx, case_dir, mem_files, model_name, "phase", r.phase, phase_width);
    write_valid_mem(ctx, case_dir, mem_files, model_name, true);

    std::ostringstream ss;
    ss << std::setprecision(17) << r.n << ',' << r.phase << ',' << r.m << ',' << r.input << ',' << r.source_input << ','
       << r.inserted << ',' << r.accumulator << ',' << r.fixed << ',' << r.fixed_reference << ',' << r.floating << ','
       << r.floating_reference << ',' << (r.floating - r.floating_reference) << ','
       << (fixed_mode ? r.fixed : r.floating) << ',' << (fixed_mode ? r.fixed_reference : r.floating_reference);
    csv->write_line(ss.str());

    trace->write_line("n=" + std::to_string(r.n) + " phase=" + std::to_string(r.phase) + " m=" + std::to_string(r.m) +
                      " input=" + std::to_string(r.input) + " accumulator=" + std::to_string(r.accumulator) +
                      " output=" + std::to_string(r.fixed));
  }

  // write out output vector files
  for (const auto value : data.config.coeff) {
    write_signal_mem(ctx, case_dir, mem_files, model_name, "coefficients", value, data.config.coef_w);
  }

  close_signal_mem(ctx, mem_files);
  csv->close(ctx);
  trace->close(ctx);

  // 4. 輸出 metadata.json
  auto meta_file = OutputFile<E>::open(ctx, case_dir / "metadata.json");
  auto metadata = data.hyperparams;
  metadata["mem_radix"] = "hex";
  metadata["mem_arithmetic"] = "fixed raw signed integer codes";
  metadata["input_mem_semantics"] = "accepted input repeated for all phases; inserted is the high-rate sequence";
  metadata["output_samples"] = data.rows.size();
  metadata["input_samples"] = data.input_samples;
  metadata["full_tail_length"] = "Ninput*L+ntaps-1 (includes up to L-1 padding zeros)";
  metadata["signal_widths"] = {{"input", data.config.in_w},
                               {"inserted", data.config.in_w},
                               {"accumulator", data.config.acc_w},
                               {"output", data.config.out_w},
                               {"coefficients", data.config.coef_w},
                               {"phase", phase_width},
                               {"valid", 1}};
  metadata["frequency"] = frequency_info(data.config);
  meta_file->write_line(metadata.dump(2));
  meta_file->close(ctx);
}

template <typename E>
bool srrc_model_run(Context<E> &ctx, bool force_fixed) {
  const fs::path root = ctx.arg.output.empty() ? "build/srrc_testvectors" : ctx.arg.output;
  bool output_ready = false;

  try {
    const bool fixed_mode = force_fixed || ctx.arg.fixedpoint_eval;
    fs::create_directories(root);
    output_ready = true;

    json params = json::object();
    if (!ctx.arg.load_tap_json.empty()) {
      std::ifstream file(ctx.arg.load_tap_json);
      require_runtime(bool(file), "cannot open SRRC design JSON");
      params = json::parse(file);
    }

    check_configuration<E>();
    check_paper_table();
    const auto quantizer_checks = check_output_quantization();

    std::vector<CaseData> cases;
    cases.push_back(run_case<E>("srrc_impulse", params, {127}));

    std::vector<std::int64_t> signed_range;
    for (int value = -128; value <= 127; ++value)
      signed_range.push_back(value);
    cases.push_back(run_case<E>("srrc_signed_range", params, signed_range));

    std::vector<std::int64_t> random, gaps;
    std::uint32_t state = 0x612u;
    for (int k = 0; k < 97; ++k) {
      state = state * 1664525u + 1013904223u;
      random.push_back(static_cast<int>((state >> 24) & 255) - 128);
      gaps.push_back(k % 7 == 0 ? 0 : random.back());
    }
    cases.push_back(run_case<E>("srrc_random", params, random));
    cases.push_back(run_case<E>("srrc_zero_slots", params, gaps));
    cases.push_back(run_case<E>("srrc_input_wrap", params, {-129, 128, 255, -257, 1024}));

    const auto &config = cases.front().config;
    require_runtime(config.fs == 61.2e6, "this SRRC testbench uses fs=61.2 MHz");

    const auto minimum = -(std::int64_t(1) << (config.in_w - 1));
    const auto maximum = -minimum - 1;

    std::size_t strongest_phase = 0;
    long double strongest_bound = -1;
    for (std::size_t r = 0; r < E::inter_factor; ++r) {
      long double bound = 0;
      for (std::size_t k = r; k < config.ntaps; k += E::inter_factor) {
        bound += (config.coeff[k] >= 0) ? static_cast<long double>(maximum) * config.coeff[k]
                                        : static_cast<long double>(minimum) * config.coeff[k];
      }
      if (bound > strongest_bound) {
        strongest_bound = bound;
        strongest_phase = r;
      }
    }

    std::vector<std::int64_t> positive, negative;
    for (std::size_t k = strongest_phase; k < config.ntaps; k += E::inter_factor) {
      positive.push_back(config.coeff[k] >= 0 ? maximum : minimum);
      negative.push_back(config.coeff[k] >= 0 ? minimum : maximum);
    }
    std::reverse(positive.begin(), positive.end());
    std::reverse(negative.begin(), negative.end());
    cases.push_back(run_case<E>("srrc_bound_positive", params, positive));
    cases.push_back(run_case<E>("srrc_bound_negative", params, negative));

    for (const auto &c : cases) {
      if (ctx.arg.trace) {
        export_case<E>(ctx, root, c, fixed_mode);
      }
      Out(ctx) << "[SRRC] PASS " << c.name << " inputs=" << c.input_samples << " outputs=" << c.rows.size()
               << " max_float_error=" << c.max_float_error << " fixed_errors=0\n";
    }

    json report{{"pass", true},
                {"target", std::string(E::name)},
                {"selected_mode", fixed_mode ? "fixed" : "floating"},
                {"checks",
                 {"paper_table_I", "singularities", "configuration", "stall", "reset", "independent_polyphase_float",
                  "exact_integer_reference", "trace_accumulator", "rounding_saturation_wrap_63bit",
                  "batch_stream_consistency"}},
                {"quantizer_checks", quantizer_checks},
                {"cases", json::array()},
                {"fixed_errors", 0},
                {"latency_applied", false}};

    for (const auto &c : cases) {
      report["cases"].push_back({{"name", c.name},
                                 {"outputs", c.rows.size()},
                                 {"max_float_error", c.max_float_error},
                                 {"normalized_quantization_error",
                                  c.quantization_error_valid ? json(c.max_quantization_error) : json(nullptr)}});
    }

    report["frequency"] = frequency_info(cases.front().config);
    report["fixedpoint_tol_semantics"] = "raw fixed checks are exact; quantization error is informational";

    auto report_file = OutputFile<E>::open(ctx, root / "srrc_report.json");
    report_file->write_line(report.dump(2));
    report_file->close(ctx);

    Out(ctx) << "[SRRC] PASS all cases; mode=" << (fixed_mode ? "fixed" : "floating") << " output=" << root.string()
             << "\n";
    std::cout.flush();
    return true;

  } catch (const std::exception &error) {
    Out(ctx) << "[SRRC] FAIL " << error.what() << "\n";
    std::cout.flush();
    if (output_ready) {
      try {
        auto err_file = OutputFile<E>::open(ctx, root / "srrc_report.json");
        err_file->write_line(json{{"pass", false}, {"target", std::string(E::name)}, {"error", error.what()}}.dump(2));
        err_file->close(ctx);
      } catch (const std::exception &) {
      }
    }
    return false;
  }
}

} // namespace adptsysc::srrc_detail