#include <adptsysc/config.hh>
#include <adptsysc/adptsysc.hh>
#include <adptsysc/sysc-wbcic-engine.hh>
#include <adptsysc/common.hh>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <map>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adptsysc {
namespace fs = std::filesystem;
using E = ADPT_TARGET;

namespace wbcic_detail {

double get_epsilon(int b) {
  double epsilon = 1.0L;
  for (int i = 0; i < (b < 0 ? -b : b); ++i) {
    epsilon *= b < 0 ? 2.0L : 0.5L;
  }
  return epsilon;
}

double get_scale(int b, std::size_t m, std::size_t k) {
  double gain = 1.0L;
  for (std::size_t stage = 0; stage < k; ++stage) gain *= static_cast<double>(m);
  return (-get_epsilon(b) / 4.0L) / gain;
}

// Explicit SC_WRAP is required for CIC modulo arithmetic.
sc_dt::sc_fxval quantize_format(sc_dt::sc_fxval value, unsigned width, int integer_bits,
                                WbcicRounding rounding) {
  if (width < 2 || width > 256 || integer_bits < 1 || integer_bits > static_cast<int>(width)) {
    throw std::invalid_argument("Invalid WBCIC word length / integer bits");
  }
  sc_dt::sc_q_mode mode = sc_dt::SC_TRN;
  if (rounding == WbcicRounding::nearest_even) 
    mode = sc_dt::SC_RND_CONV;
  if (rounding == WbcicRounding::nearest_away) {
    // Quantize abs(value) with positive SC_TRN, then restore the sign.
    // A W+1 temporary preserves |minimum_signed_value| before sign restoration.
    const int fractional_bits = static_cast<int>(width) - integer_bits;
    sc_dt::sc_fxval half(1);
    if (fractional_bits + 1 >= 0) half >>= fractional_bits + 1;
    else half <<= -(fractional_bits + 1);
    const bool negative = value < sc_dt::sc_fxval(0);
    sc_dt::sc_fxval magnitude = negative ? sc_dt::sc_fxval(-value) : value;
    magnitude += half;
    sc_dt::sc_fix positive(static_cast<int>(width) + 1, integer_bits + 1, sc_dt::SC_TRN, sc_dt::SC_WRAP);
    positive = magnitude;
    value = sc_dt::sc_fxval(positive);
    if (negative) 
      value = -value;
    mode = sc_dt::SC_TRN;
  }
  sc_dt::sc_fix boundary(static_cast<int>(width), integer_bits, mode, sc_dt::SC_WRAP);
  boundary = value;
  return sc_dt::sc_fxval(boundary);
}

std::vector<double> convolve(const std::vector<double>& a,
                                  const std::vector<double>& b) {
  if (a.empty() || b.empty()) return {};
  std::vector<double> out(a.size() + b.size() - 1, 0.0L);
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) out[i + j] += a[i] * b[j];
  }
  return out;
}

// Independent transfer-function FIR design, separate from the Fig. 3(b) engine.
std::vector<double> 
compute_fig3b_fir_taps(std::size_t m, std::size_t k, int b) {
  if (m <= 1 || k == 0 || k % 2 != 0) 
    throw std::invalid_argument("Invalid WBCIC FIR parameters");
  const std::size_t sharp_k = k / 2;
  const std::size_t tau = k * (m - 1) / 2 + m;
  std::vector<double> boxcar(m, 1.0L);
  std::vector<double> cic{1.0L};
  for (std::size_t stage = 0; stage < k; ++stage) 
    cic = convolve(cic, boxcar);
  double norm = 1.0L;
  for (std::size_t stage = 0; stage < k; ++stage) 
    norm *= static_cast<double>(m);
  for (auto& tap : cic) 
    tap /= norm;
  const double eps = get_epsilon(b);
  std::vector<double> comp(2 * m + 1, 0.0L);
  comp[0] = comp[2 * m] = -eps / 4.0L;
  comp[m] = 1.0L + eps / 2.0L;
  const auto hc = convolve(cic, comp);
  auto hp = convolve(hc, hc);
  for (auto& tap : hp) tap = -tap;
  for (std::size_t i = 0; i < hc.size(); ++i) hp[tau + i] += 2.0L * hc[i];
  // Fig. 3(b) upper-minus-lower is -z^-sharp_k times sharpened H_p.
  std::vector<double> fig3b_fir_taps(sharp_k + hp.size(), 0.0L);
  for (std::size_t i = 0; i < hp.size(); ++i) 
    fig3b_fir_taps[sharp_k + i] = -hp[i];
  return fig3b_fir_taps;
}


namespace {

constexpr std::size_t k_max_stages = 7;
constexpr std::size_t k_max_high_rate_delay = 4096;
constexpr unsigned k_max_systemc_width = 256;

// Calculate the binomial coefficient C(n, r) without using factorials.
double binomial_coeff(std::size_t n, std::size_t r) {
  if (r > n) {
    return 0.0L;
  }

  // C(n, r) = C(n, n-r); using the smaller r reduces the number of operations.
  r = std::min(r, n - r);

  double result = 1.0L;

  for (std::size_t i = 1; i <= r; ++i) {
    result *= static_cast<double>(n - r + i);
    result /= static_cast<double>(i);
  }

  return result;
}

// Calculate ceil(log2(base^exponent)). Under the current limits, the largest gain is 4096^7 = 2^84.
unsigned compute_word_growth(std::size_t base, std::size_t exponent) {
#if defined(__SIZEOF_INT128__)
    using uint128_t = unsigned __int128;

    uint128_t gain = 1;

    for (std::size_t i = 0; i < exponent; ++i) {
        gain *= static_cast<uint128_t>(base);
    }

    // For a positive integer x, ceil(log2(x)) is equal to bit_width(x - 1).
    uint128_t value = gain - 1;
    unsigned bit_count = 0;

    while (value != 0) {
        ++bit_count;
        value >>= 1;
    }

    return bit_count;
#else
    // Portable fallback for compilers that do not support unsigned __int128.
    double value =
        static_cast<double>(exponent) * std::log2(static_cast<double>(base));

    const double nearest_integer = std::round(value);
    const double tolerance = 1.0e-12L * std::max(1.0L, std::fabs(value));

    // Avoid ceil(9.000000000000001) returning 10 when the theoretical value is exactly 9.
    if (std::fabs(value - nearest_integer) <= tolerance) {
        value = nearest_integer;
    }

    return static_cast<unsigned>(std::ceil(value));
#endif
}

// Calculate the quantization-error gain for a one-based integrator pruning point.
double compute_integrator_error_gain(std::size_t integrator_stage, std::size_t stages,
                                     std::size_t high_rate_delay) {
  if (integrator_stage == 0 || integrator_stage > stages) {
    throw std::invalid_argument("Invalid CIC integrator stage");
  }

  // Last integrator closed form: F_S^2 = Q * C(2S-2, S-1), where Q = R * diff_delay.
  if (integrator_stage == stages) {
      const double energy = static_cast<double>(high_rate_delay) * binomial_coeff(2 * stages - 2, stages - 1);
      return std::sqrt(energy);
  }

  /*
    * For 1 <= j < S, evaluate the downstream error impulse response:
    *
    *   h_j[k] = sum_l (-1)^l C(S,l) C(S-j+k-Ql, k-Ql)
    *
    * and calculate:
    *
    *   F_j = sqrt(sum_k h_j[k]^2).
    */
  const std::size_t max_sample = (high_rate_delay - 1) * stages + integrator_stage - 1;
  double energy = 0.0L;

  for (std::size_t sample = 0; sample <= max_sample; ++sample) {
    double impulse_tap = 0.0L;
    const std::size_t max_l = std::min(sample / high_rate_delay, stages);

    for (std::size_t l = 0; l <= max_l; ++l) {
      const std::size_t shifted_sample = sample - high_rate_delay * l;
      const std::size_t binomial_top = stages - integrator_stage + shifted_sample;

      const double term =
        binomial_coeff(stages, l) *
        binomial_coeff(binomial_top, shifted_sample);

      impulse_tap += (l % 2 == 0) ? term : -term;
    }

      energy += impulse_tap * impulse_tap;
  }

  return std::sqrt(energy);
}

// Calculate the quantization-error gain for a one-based low-rate comb stage.
double compute_comb_error_gain(std::size_t comb_stage, std::size_t stages) {
  if (comb_stage == 0 || comb_stage > stages) {
    throw std::invalid_argument("Invalid CIC comb stage");
  }

  // For comb stage c: p = S-c+1 and F^2 = C(2p, p).
  const std::size_t p = stages - comb_stage + 1;
  return std::sqrt(binomial_coeff(2 * p, p));
}

/*
 * Hogenauer/Lyons pruning equation:
 *
 *   B_j = floor(B_T - log2(F_j) - 0.5*log2(2S)).
 */
unsigned calculate_discarded_lsb(unsigned final_truncation, double error_gain,
                                 std::size_t stages) {
  if (!(error_gain > 0.0L) || !std::isfinite(error_gain)) {
      throw std::runtime_error("Invalid CIC error impulse-response norm");
  }

  const double noise_adjustment = 0.5L * std::log2(2.0L * static_cast<double>(stages));

  double discarded_bits = static_cast<double>(final_truncation) - std::log2(error_gain) - noise_adjustment;

  if (discarded_bits <= 0.0L) {
      return 0;
  }

  // Prevent a value such as 2.999999999999999999 from being incorrectly floored to 2.
  discarded_bits = std::nextafter(discarded_bits, std::numeric_limits<double>::infinity());

  return static_cast<unsigned>(std::floor(discarded_bits));
}

}  // namespace

CicPruningPlan compute_cic_static_pruning_plan(
  std::size_t stages,
  std::size_t deci_factor,
  std::size_t diff_delay,
  unsigned input_width,
  unsigned output_width,
  bool preserve_input_precision
) {
  if (stages == 0 || stages > k_max_stages || deci_factor < 2 ||
      diff_delay == 0 || diff_delay > k_max_high_rate_delay ||
      deci_factor > k_max_high_rate_delay / diff_delay ||
      input_width < 2 || output_width < 2) {
    throw std::invalid_argument("Invalid conventional CIC pruning parameters");
  }

  // High-rate equivalent comb delay: Q = R * diff_delay.
  const std::size_t high_rate_delay = deci_factor * diff_delay;

  // Full-precision CIC width:
  // W_full = W_in + ceil(stages * log2(high_rate_delay)).
  const unsigned word_growth = compute_word_growth(high_rate_delay, stages);

  if (input_width > k_max_systemc_width ||
      word_growth > k_max_systemc_width - input_width) {
    throw std::invalid_argument("CIC full-precision width exceeds SystemC width budget");
  }

  const unsigned full_width = input_width + word_growth;

  if (output_width > full_width) {
    throw std::invalid_argument("CIC output width exceeds unpruned width");
  }

  CicPruningPlan plan;

  plan.stages = stages;
  plan.deci_factor = deci_factor;
  plan.diff_delay = diff_delay;
  plan.input_width = input_width;
  plan.output_width = output_width;
  plan.full_width = full_width;
  plan.final_truncation = full_width - output_width;

  // Indices:
  //   [0, stages - 1]       integrator-related pruning points
  //   [stages, 2*stages-1]  comb pruning points
  //   [2*stages]            final output
  const std::size_t final_output_index = 2 * stages;

  plan.discarded_lsb.assign(final_output_index + 1, 0);
  plan.stage_width.assign(final_output_index + 1, full_width);
  plan.error_gain.assign(final_output_index + 1, 0.0L);

  // 1. Calculate integrator quantization-error gains.
  for (std::size_t stage = 1; stage <= stages; ++stage) {
    const std::size_t index = stage - 1;
    plan.error_gain[index] = compute_integrator_error_gain(stage, stages, high_rate_delay);
  }

  // 2. Calculate comb quantization-error gains.
  for (std::size_t stage = 1; stage <= stages; ++stage) {
    const std::size_t index = stages + stage - 1;

    plan.error_gain[index] = compute_comb_error_gain(stage, stages);
  }

  // Final-output quantization error has no downstream filter.
  plan.error_gain[final_output_index] = 1.0L;

  // 3. Calculate each internal stage's original pruning allowance.
  for (std::size_t index = 0; index < final_output_index; ++index) {
    unsigned discarded_lsb = calculate_discarded_lsb(
      plan.final_truncation,
      plan.error_gain[index],
      stages
    );

    // Index 0 represents pruning before integrator 1.
    if (index == 0 && preserve_input_precision) {
      discarded_lsb = 0;
    }

    plan.discarded_lsb[index] = discarded_lsb;
  }

  // 4. The requested output width fixes the final cumulative truncation.
  plan.discarded_lsb[final_output_index] = plan.final_truncation;

  // 5. Enforce nondecreasing cumulative LSB removal.
  //
  // A downstream stage cannot recover discarded LSBs.
  // Reduce an earlier stage's pruning if a later stage
  // has a smaller allowable truncation.
  //
  // Importantly, never INCREASE a stage beyond its
  // original error-budget-based pruning allowance.
  for (std::size_t index = final_output_index; index-- > 0;) {
    plan.discarded_lsb[index] = std::min(
      plan.discarded_lsb[index],
      plan.discarded_lsb[index + 1]
    );
  }

  // 6. Derive register widths from the finalized pruning plan.
  for (std::size_t index = 0; index <= final_output_index; ++index) {
    plan.stage_width[index] = full_width - plan.discarded_lsb[index];
  }

  return plan;
}

}  // namespace wbcic_detail

template <typename E>
std::unique_ptr<WbCicDeciEngine<E>>
WbCicDeciEngine<E>::create(Context<E>& ctx, std::string_view name) {
  (void)ctx;
  return std::unique_ptr<WbCicDeciEngine<E>>(new WbCicDeciEngine<E>(name));
}

template <typename E>
std::unique_ptr<WbCicInterpEngine<E>>
WbCicInterpEngine<E>::create(Context<E>& ctx, std::string_view name) {
  (void)ctx;
  return std::unique_ptr<WbCicInterpEngine<E>>(new WbCicInterpEngine<E>(name));
}

namespace wbcic_detail {

// FIR-equivalent reference coefficients for $readmemh; the CIC topology does not need a ROM.
// WbCicCoeffs use signed Q2.30 with convergent rounding, independently of the Q format of the I/O vectors.
template <typename E>
void export_fir_taps(Context<E>& ctx, const fs::path& directory, bool interpolate) {
  using Coeff = sc_dt::sc_fixed<32, 2, sc_dt::SC_RND_CONV, sc_dt::SC_SAT>;
  if (!ctx.arg.trace) return;
  const json taps = interpolate ? WbCicInterpFirRef<E>().get_hyperparams()
                                : WbcicDeciFirRef<E>().get_hyperparams();
  const std::string stem = interpolate ? "WbCicInterpFirRef.taps" : "WbcicDeciFirRef.taps";
  const fs::path tap_dir = directory / (interpolate ? "wbcic_interpolate" : "wbcic_decimate");
  auto mem = OutputFile<E>::open(ctx, tap_dir / (stem + ".mem"));
  auto json_out = OutputFile<E>::open(ctx, tap_dir / (stem + ".json"));
  json description = taps;
  description["rom"] = {{"word_bits", 32}, {"integer_bits", 2}, {"rounding", "SC_RND_CONV"},
                         {"overflow", "SC_SAT"}, {"encoding", "twos_complement_hex"}};
  json_out->write_line(description.dump(2));
  json_out->close(ctx);
  const double max_value = 2.0 - std::ldexp(1.0, -30);
  for (const double tap : taps.at("taps").get<std::vector<double>>()) {
    if (!std::isfinite(tap) || tap < -2.0 || tap > max_value) {
      throw std::runtime_error(stem + ": coefficient outside signed Q2.30 range");
    }
    const Coeff quantized = tap;
    mem->write_line(syscfx_to_hexword(quantized));
  }
  mem->close(ctx);
}

template <typename E, typename T>
void write_signal_mem(Context<E>& ctx, const fs::path& case_dir,
                      std::map<std::string, std::unique_ptr<OutputFile<E>>>& files,
                      std::string_view model, std::string_view signal, const T& value) {
  const std::string filename = std::string(model) + "." + std::string(signal) + ".mem";
  auto& out = files[filename];
  if (!out) out = OutputFile<E>::open(ctx, case_dir / filename);
  write_syscfx_hexword<E>(*out, value);
}

template <typename E>
void write_valid_mem(Context<E>& ctx, const fs::path& case_dir,
                     std::map<std::string, std::unique_ptr<OutputFile<E>>>& files,
                     std::string_view model, bool valid) {
  const std::string filename = std::string(model) + ".output_valid.mem";
  auto& out = files[filename];
  if (!out) out = OutputFile<E>::open(ctx, case_dir / filename);
  out->write_line(valid ? "1" : "0");
}

template <typename E>
void close_signal_mem(Context<E>& ctx, std::map<std::string, std::unique_ptr<OutputFile<E>>>& files) {
  for (auto& [name, out] : files) out->close(ctx);
}

// Comparison files have no comments or labels: one two's-complement hex word per valid sample.
inline void compare_signal_mem(const fs::path& case_dir, const fs::path& reference_root) {
  const fs::path reference_dir = reference_root / case_dir.filename();
  if (fs::absolute(case_dir).lexically_normal() == fs::absolute(reference_dir).lexically_normal()) {
    throw std::invalid_argument("--load-trace must not point to the output directory");
  }
  for (const auto& entry : fs::directory_iterator(case_dir)) {
    if (entry.path().extension() != ".mem") continue;
    const auto reference = reference_dir / entry.path().filename();
    std::ifstream actual_file(entry.path()), expected_file(reference);
    if (!actual_file || !expected_file) throw std::runtime_error("missing comparison MEM: " + reference.string());
    std::string actual, expected;
    std::size_t line = 0;
    while (true) {
      const bool got_actual = static_cast<bool>(std::getline(actual_file, actual));
      const bool got_expected = static_cast<bool>(std::getline(expected_file, expected));
      if (!got_actual && !got_expected) break;
      if (got_actual != got_expected || actual != expected) {
        throw std::runtime_error("MEM mismatch: " + reference.string() + ":" + std::to_string(line));
      }
      ++line;
    }
  }
}

inline std::optional<json> load_tap_config(const std::string& path, bool interpolate) {
  if (path.empty()) return std::nullopt;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open WBCIC tap JSON: " + path);
  const json config = json::parse(in);
  const std::string key = interpolate ? "interpolator" : "decimator";
  if (config.contains(key)) return config.at(key);
  if (config.contains("decimator") || config.contains("interpolator")) return std::nullopt;
  if (config.value("direction", std::string{}) != (interpolate ? "1:M" : "M:1")) return std::nullopt;
  return config;
}

inline std::string 
format_wbcic_decimator_trace(const WbCicDeciTrace& trace, const std::string& model) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10)
      << "model=" << model << " n=" << trace.input_index
      << " m=" << trace.output_index << " valid=" << int(trace.output_valid)
      << " in=" << trace.input << " shared=" << trace.shared_integrator
      << " upper_delay=" << trace.upper_high_delay << " upper_integrator=" << trace.upper_integrator;
  if (trace.output_valid) {
    out << " upper_comb=" << trace.upper_comb << " upper_comp=" << trace.upper_comp
        << " upper_scale=" << trace.upper_scale << " lower_delay=" << trace.lower_delay
        << " lower_x2=" << trace.lower_times_two << " sum=" << trace.sum
        << " post_comb=" << trace.post_comb << " post_comp=" << trace.post_comp
        << " out=" << trace.output;
  }
  return out.str();
}

template <typename E>
std::vector<typename E::Eval_T>
make_test_input(const std::string& mode, bool interpolate = false) {
  using T = typename E::Eval_T;
  const std::size_t count = interpolate
    ? (mode == "impulse" ? 48 : mode == "constant" ? 64 : mode == "multitone" ? 80 : 72)
    : (mode == "impulse" ? 256 : mode == "constant" ? 192 : mode == "multitone" ? 320 : 384);
  std::vector<T> data(count, T{});
  std::mt19937 rng(interpolate ? 0x1a2b3c4du : 0x5a17u);
  std::uniform_int_distribution<int> distribution(-6, 6);
  for (std::size_t n = 0; n < count; ++n) {
    if (mode == "impulse") {
      data[n] = n == 0 ? T(0.5) : T(0);
    } else if (mode == "constant") {
      data[n] = T(0.125); 
    } else if (mode == "multitone") {
      const double pi = std::acos(-1.0);
      const double fundamental = interpolate ? 31.0 : 64.0;
      const double second = interpolate ? 17.0 : 37.0;
      data[n] = static_cast<T>(0.125 * std::sin(2 * pi * n / fundamental) +
                               0.0625 * std::cos(2 * pi * n / second));
    } else {
      data[n] = static_cast<T>(distribution(rng) / 16.0);
    }
  }
  return data;
}

// CSV rows use a single accepted input sample for M:1 and one row per high-rate phase for 1:M.
// Missing output fields are intentionally empty when the decimator does not assert output_valid.
template <typename E>
void wbdeci_writecsv(OutputFile<E>& csv, const std::string& mode,
                     const typename WbCicDeciEngine<E>::StepResult& actual,
                     const typename WbCicDeciEngine<E>::StepResult& expected,
                     const WbCicDeciTrace& trace,
                     const typename WbCicDeciEngine<E>::StepResult* fixed = nullptr) {
  std::ostringstream row;
  row << std::setprecision(std::numeric_limits<double>::max_digits10)
      << mode << ',' << trace.input_index << ',' << trace.input << ',' << int(actual.output_valid) << ',';
  if (actual.output_valid) {
    row << actual.output_index << ',' << actual.output << ',' << expected.output << ','
        << (actual.output - expected.output);
  } else {
    row << ",,,";
  }
  row << ',';
  if (fixed && actual.output_valid) row << fixed->output;
  row << ',' << trace.shared_integrator << ',' << trace.upper_high_delay << ',' << trace.upper_integrator;
  if (actual.output_valid) {
    row << ',' << trace.upper_comb << ',' << trace.upper_comp << ',' << trace.upper_scale
        << ',' << trace.lower_delay << ',' << trace.lower_times_two << ',' << trace.sum
        << ',' << trace.post_comb << ',' << trace.post_comp;
  } else {
    row << ",,,,,,,,";
  }
  csv.write_line(row.str());
}

template <typename E>
void wbintrp_writecsv(OutputFile<E>& csv, const std::string& mode, typename E::Eval_T input,
                      const typename WbCicInterpEngine<E>::StepResult& actual,
                      const typename WbCicInterpEngine<E>::StepResult& expected,
                      const WbCicInterpTrace<E::m>& trace,
                      const typename WbCicInterpEngine<E>::StepResult* fixed = nullptr) {
  for (std::size_t phase = 0; phase < E::m; ++phase) {
    const auto& high = trace.phases[phase];
    std::ostringstream row;
    row << std::setprecision(std::numeric_limits<double>::max_digits10)
        << mode << ',' << actual.input_index << ',' << phase << ',' << high.output_index << ',' << input
        << ',' << actual.outputs[phase] << ',' << expected.outputs[phase] << ','
        << (actual.outputs[phase] - expected.outputs[phase]) << ',';
    if (fixed) row << fixed->outputs[phase];
    row << ',' << trace.low.shared_comb << ',' << trace.low.shared_comp << ',' << trace.low.shared_scale
        << ',' << trace.low.upper_comb << ',' << trace.low.upper_comp << ',' << trace.low.upper_scale
        << ',' << trace.low.lower_delay << ',' << trace.low.lower_times_two << ',' << high.upper_insert
        << ',' << high.lower_insert << ',' << high.upper_integrator << ',' << high.upper_delay
        << ',' << high.branch_sum << ',' << high.shared_integrator;
    csv.write_line(row.str());
  }
}

template <typename E>
void run_decimate_case(Context<E>& ctx, const fs::path& directory, const std::string& mode) {
  using Eval_T = typename E::Eval_T;
  using Engine = WbCicDeciEngine<E>;
  using Fxpt_T = typename E::Fxpt_T;

  // 1. Generate stimulus input vector based on test mode (impulse, constant, multitone, random)[cite: 3].
  const auto samples = make_test_input<E>(mode);

  // 2. Instantiate Verification DUTs and Golden References
  // (a) Fig. 3(b) Multi-rate Algorithmic Engine (double/extended float reference)[cite: 1, 4].
  auto math_engine = Engine::create(ctx, "wbcic_decimate_math_" + mode);

  // (b) Fig. 3(b) Bit-accurate Fixed-point Hardware Model (SystemC sc_fix/sc_wrap)[cite: 3, 4].
  auto fixed_engine = Engine::create(ctx, "wbcic_decimate_fixed_" + mode);

  // (c) Mathematical Golden Model: Fully-expanded FIR polyphase equivalent:
  //     H_fig3b(z) = -z^(-K/2) * H_p(z), operating directly via tap convolution[cite: 3, 4].
  WbcicDeciFirRef<E> fir;          // Cross-check for floating-point math_engine[cite: 3]
  WbcicDeciFirRef<E> fixed_fir;    // Cross-check for fixed_engine with quantized input[cite: 3]
  WbcicDeciFirRef<E> memio_fir;    // Reference model for generating Verilog RTL golden vectors[cite: 3]
  if (const auto taps = load_tap_config(ctx.arg.load_tap_json, false)) {
    math_engine->update_hyperparams(*taps);
    fixed_engine->update_hyperparams(*taps);
    fir.update_hyperparams(*taps);
    fixed_fir.update_hyperparams(*taps);
    memio_fir.update_hyperparams(*taps);
  }

  // Configure fixed-point hardware quantization & register pruning rules[cite: 3]
  WbcicQuantConfig<E> config;
  config.enabled = ctx.arg.fixedpoint_eval;
  if (config.enabled) 
    fixed_engine->set_quant_config(config);

  const auto case_dir = directory / ("wbcic_decimate_" + mode);
  const auto prefix = case_dir / "WbCicDeciMathEngine";

  // 3. Diagnostics: Trace Files (.trace)
  //    Dumps internal sub-nodes (integrators, combs, compensator taps, scaling)
  //    per cycle for cycle-by-cycle waveform/pipeline debugging[cite: 3].
  std::unique_ptr<OutputFile<E>> trace;
  std::unique_ptr<OutputFile<E>> fixed_trace;
  std::unique_ptr<OutputFile<E>> decimator_csv;
  std::map<std::string, std::unique_ptr<OutputFile<E>>> signal_mem;
  if (ctx.arg.trace) {
    trace = OutputFile<E>::open(ctx, prefix.string() + ".trace");
    trace->write_line("# M=" + std::to_string(E::m) + " K=" + std::to_string(E::k) +
                      " b=" + std::to_string(E::b) + " phase=0"
                      " H_fig3b(z)=-z^(-K/2)*H_p(z)");
    trace->write_line("# IO Q: width=" + std::to_string(E::fx_word_bits) +
                      " integer_bits=" + std::to_string(E::fx_integer_bits) +
                      "; .mem uses E::Fxpt_T (SC_TRN/SC_WRAP)");
    trace->write_line("# accepted-input sample trace; low-rate nodes valid only when valid=1");
    if (config.enabled) {
      fixed_trace = OutputFile<E>::open(ctx, case_dir / "WbCicDeciFixedEngine.trace");
      fixed_trace->write_line("# quantized engine diagnostic; numeric values may lose precision in trace");
    }
    decimator_csv = OutputFile<E>::open(ctx, prefix.string() + ".csv");
    decimator_csv->write_line("mode,input_index,input,output_valid,output_index,math_output,fir_output,"
                              "math_minus_fir,fixed_output,shared_integrator,upper_delay,upper_integrator,"
                              "upper_comb,upper_comp,upper_scale,lower_delay,lower_x2,branch_sum,post_comb,post_comp");
  }

  // 4. RTL Co-Simulation Exports (.mem)
  //    Exports hex test vectors for Verilog/SystemVerilog testbench ($readmemh)[cite: 3].

  std::size_t outputs = 0;
  double max_error = 0;
  double max_fixed_error = 0;
  std::size_t call_index = 0;

  // 5. Main Simulation Loop (Sample-by-Sample Evaluation)
  for (std::size_t n = 0; n < samples.size(); ++n) {

    // --- Stall / Backpressure Robustness Check ---
    // Injects an unaccepted sample cycle (sample_fire = false) periodically.
    // Simulates upstream AXI-Stream valid deassertion or downstream ready backpressure[cite: 3].
    if (n % 23 == 7) {
      // Guard condition: Under a pipeline stall, no engine should produce a valid output
      // or advance internal decimation phases/integrator states[cite: 3, 4].
      if (math_engine->step(Eval_T(0.25), false).output_valid || 
          fir.step(Eval_T(0.25), false).output_valid ||
          (config.enabled && fixed_engine->step(Eval_T(0.25), false).output_valid)) {
        throw std::runtime_error(mode + ": stall produced an output");
      }
      if (trace) trace->write_line("call=" + std::to_string(call_index) + " accepted=0");
      ++call_index;
    }

    const Eval_T sample = samples[n];
    typename WbcicDeciFirRef<E>::StepResult mem_expected{};

    // Output hex stimulus vector for RTL testbenches
    if (ctx.arg.trace) {
      // Quantize once with native IO precision (Fxpt_T) to guarantee that both
      // the reference FIR and RTL simulator see bit-identical input words[cite: 3].
      const Fxpt_T q_sample = sample;
      write_signal_mem(ctx, case_dir, signal_mem, "WbCicDeciMathEngine", "input", q_sample);
      if (config.enabled) {
        write_signal_mem(ctx, case_dir, signal_mem, "WbCicDeciFixedEngine", "input", q_sample);
      }
      mem_expected = memio_fir.step(static_cast<Eval_T>(q_sample.to_double()));
    }

    // Step 5.1: Evaluate Algorithmic Math Engine vs. Pure FIR Reference[cite: 3]
    const auto actual = math_engine->step(sample);
    const auto expected = fir.step(sample);
    if (trace) {
      trace->write_line("call=" + std::to_string(call_index) + " accepted=1 " +
                        format_wbcic_decimator_trace(math_engine->get_last_trace(), "math_engine"));
      const auto& t = math_engine->get_last_trace();
      const auto write = [&](std::string_view name, double value) {
        write_signal_mem(ctx, case_dir, signal_mem, "WbCicDeciMathEngine", name, value);
      };
      write_valid_mem(ctx, case_dir, signal_mem, "WbCicDeciMathEngine", actual.output_valid);
      write("shared_integrator", t.shared_integrator);
      write("upper_delay", t.upper_high_delay);
      write("upper_integrator", t.upper_integrator);
      if (actual.output_valid) {
        write("upper_comb", t.upper_comb); write("upper_comp", t.upper_comp);
        write("upper_scale", t.upper_scale); write("lower_delay", t.lower_delay);
        write("lower_x2", t.lower_times_two); write("branch_sum", t.sum);
        write("post_comb", t.post_comb); write("post_comp", t.post_comp);
        write("output", t.output);
      }
    }
    ++call_index;

    // Phase alignment verification: Ensure decimation triggers at the exact same high-rate sample index[cite: 3]
    if (actual.output_valid != expected.output_valid ||
        (actual.output_valid && (actual.input_index != expected.input_index ||
                                 actual.output_index != expected.output_index))) {
      throw std::runtime_error(mode + ": math_engine/FIR phase or output-index mismatch at n=" + std::to_string(n));
    }

    // Step 5.2: Evaluate SystemC Fixed-Point Hardware Engine[cite: 3]
    typename Engine::StepResult fx_result{};
    typename WbcicDeciFirRef<E>::StepResult fx_expected{};
    if (config.enabled) {
      Eval_T q_sample = sample;

      // Apply input ADC quantization if configured[cite: 3]
      if (config.quantize_input) {
        const sc_dt::sc_fxval input_value(static_cast<double>(sample));
        const auto quantized = wbcic_detail::quantize_format(
          input_value,
          E::input_word_bits,
          E::input_integer_bits,
          config.rounding
        );
        q_sample = static_cast<Eval_T>(quantized.to_double());
      }

      // Both models step in lockstep with the quantized sample[cite: 3]
      fx_expected = fixed_fir.step(q_sample);
      fx_result = fixed_engine->step(sample);

      if (fixed_trace) {
        fixed_trace->write_line("call=" + std::to_string(call_index - 1) + " accepted=1 " +
                                format_wbcic_decimator_trace(fixed_engine->get_last_trace(), "fixed"));
        const auto& t = fixed_engine->get_last_trace();
        const auto write = [&](std::string_view name, double value) {
          write_signal_mem(ctx, case_dir, signal_mem, "WbCicDeciFixedEngine", name, value);
        };
        write_valid_mem(ctx, case_dir, signal_mem, "WbCicDeciFixedEngine", fx_result.output_valid);
        write("shared_integrator", t.shared_integrator); write("upper_delay", t.upper_high_delay);
        write("upper_integrator", t.upper_integrator);
        if (fx_result.output_valid) {
          write("upper_comb", t.upper_comb); write("upper_comp", t.upper_comp);
          write("upper_scale", t.upper_scale); write("lower_delay", t.lower_delay);
          write("lower_x2", t.lower_times_two); write("branch_sum", t.sum);
          write("post_comb", t.post_comb); write("post_comp", t.post_comp);
          write("output", t.output);
        }
      }

      // Check fixed-point engine pipeline synchronization[cite: 3]
      if (fx_result.output_valid != actual.output_valid || fx_result.output_valid != fx_expected.output_valid ||
          (fx_result.output_valid && fx_result.input_index != fx_expected.input_index)) {
        throw std::runtime_error(mode + ": fixed/FIR output-valid or phase mismatch");
      }
    }

    if (decimator_csv) {
      wbdeci_writecsv<E>(*decimator_csv, mode, actual, expected, math_engine->get_last_trace(),
                         config.enabled ? &fx_result : nullptr);
    }

    // High-rate interim cycles: If not at the M-to-1 decimation boundary, skip error checks[cite: 3, 4]
    if (!actual.output_valid) 
      continue;

    
    // 6. Decimated Rate Validations (at output_valid == true)
    ++outputs;

    // (a) Topology Equivalence Error:
    //     Validates that Fig. 3(b) multirate identities match expanded FIR within FP precision[cite: 1, 3].
    const double error = std::fabs(static_cast<double>(actual.output) - expected.output);
    max_error = std::max(max_error, error);
    if (!std::isfinite(static_cast<double>(error)) || error > 2e-6L) {
      throw std::runtime_error(mode + ": math_engine/FIR mismatch at n=" + std::to_string(n));
    }

    // (b) Fixed-Point Wordlength & Truncation Noise Error:
    //     Verifies fixed-point quantization noise stays within user threshold (fixedpoint_tol)[cite: 3].
    if (config.enabled) {
      const double fixed_error = std::fabs(static_cast<double>(fx_result.output) - fx_expected.output);
      max_fixed_error = std::max(max_fixed_error, fixed_error);
      if (!std::isfinite(static_cast<double>(fixed_error)) || fixed_error > ctx.arg.fixedpoint_tol + 1e-12) {
        throw std::runtime_error(mode + ": fixed/FIR error exceeds tolerance at n=" + std::to_string(n));
      }
    }

    // (c) Write RTL Golden Output Memory Vector[cite: 3]
    if (ctx.arg.trace) {
      if (!mem_expected.output_valid || mem_expected.input_index != expected.input_index) {
        throw std::runtime_error(mode + ": MEM/FIR phase mismatch");
      }
      write_signal_mem(ctx, case_dir, signal_mem, "WbcicDeciFirRef", "output", mem_expected.output);
    }

    // Verbose console reporting for the first dozen outputs[cite: 3]
    if (ctx.arg.trace && outputs <= 12) {
      Out(ctx) << "[WBCIC " << mode << "] n=" << n << " y=" << actual.output
               << " fir=" << expected.output << " err=" << static_cast<double>(error) << "\n";
    }
  }

  // 7. Sanity Check & Summary Ensure decimation ratio matches ceil(N / M)
  if (outputs != (samples.size() + E::m - 1) / E::m ||
      math_engine->get_input_count() != samples.size() || 
      math_engine->get_output_count() != outputs ||
      (config.enabled && fixed_engine->get_output_count() != outputs)) {
    throw std::runtime_error(mode + ": count mismatch");
  }

  if (trace) trace->close(ctx);
  if (fixed_trace) fixed_trace->close(ctx);
  if (decimator_csv) decimator_csv->close(ctx);
  close_signal_mem(ctx, signal_mem);
  if (!ctx.arg.load_trace.empty()) compare_signal_mem(case_dir, ctx.arg.load_trace);

  Out(ctx) << "[WBCIC] PASS " << mode << " accepted=" << samples.size() << " outputs=" << outputs
           << " max_math_err=" << static_cast<double>(max_error)
           << (config.enabled ? " max_fixed_err=" + std::to_string(static_cast<double>(max_fixed_error)) : "")
           << "\n";
}

template <typename E>
void run_interpolate_case(Context<E>& ctx, const fs::path& directory, const std::string& mode) {
  using Eval_T = typename E::Eval_T;
  using Engine = WbCicInterpEngine<E>;
  using Fxpt_T = typename E::Fxpt_T;

  const auto samples = make_test_input<E>(mode, true);
  auto math_engine = Engine::create(ctx, "wbcic_interpolate_math_" + mode);
  auto fixed_engine = Engine::create(ctx, "wbcic_interpolate_fixed_" + mode);
  WbCicInterpFirRef<E> fir;
  WbCicInterpFirRef<E> fixed_fir;
  WbCicInterpFirRef<E> memio_fir;
  if (const auto taps = load_tap_config(ctx.arg.load_tap_json, true)) {
    math_engine->update_hyperparams(*taps);
    fixed_engine->update_hyperparams(*taps);
    fir.update_hyperparams(*taps);
    fixed_fir.update_hyperparams(*taps);
    memio_fir.update_hyperparams(*taps);
  }

  WbCicInterpQuantConfig<E> config;
  config.enabled = ctx.arg.fixedpoint_eval;
  if (config.enabled) fixed_engine->set_quant_config(config);

  const auto case_dir = directory / ("wbcic_interpolate_" + mode);
  const auto prefix = case_dir / "WbCicInterpMathEngine";
  std::unique_ptr<OutputFile<E>> interpolator_csv;
  std::unique_ptr<OutputFile<E>> trace;
  std::unique_ptr<OutputFile<E>> fixed_trace;
  std::map<std::string, std::unique_ptr<OutputFile<E>>> signal_mem;
  if (ctx.arg.trace) {
    interpolator_csv = OutputFile<E>::open(ctx, prefix.string() + ".csv");
    trace = OutputFile<E>::open(ctx, prefix.string() + ".trace");
    trace->write_line("# low-rate input; phase=0..M-1 produces M high-rate samples, one line per output");
    if (config.enabled) fixed_trace = OutputFile<E>::open(ctx, case_dir / "WbCicInterpFixedEngine.trace");
    interpolator_csv->write_line("mode,input_index,phase,output_index,input,math_output,fir_output,"
                                  "math_minus_fir,fixed_output,shared_comb,shared_comp,shared_scale,"
                                  "upper_comb,upper_comp,upper_scale,lower_delay,lower_x2,upper_insert,"
                                  "lower_insert,upper_integrator,upper_delay,branch_sum,shared_integrator");
  }

  std::size_t output_count = 0;
  double max_math_error = 0.0;
  double max_fixed_error = 0.0;

  for (std::size_t n = 0; n < samples.size(); ++n) {
    if (n % 19 == 5) {
      if (math_engine->step(Eval_T(0.25), false).input_accepted ||
          fir.step(Eval_T(0.25), false).input_accepted ||
          (config.enabled && fixed_engine->step(Eval_T(0.25), false).input_accepted)) {
        throw std::runtime_error(mode + ": interpolator stall advanced state");
      }
    }

    const Eval_T sample = samples[n];
    typename WbCicInterpFirRef<E>::StepResult mem_expected{};
    if (ctx.arg.trace) {
      const Fxpt_T q_sample = sample;
      write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpMathEngine", "input", q_sample);
      if (config.enabled) {
        write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpFixedEngine", "input", q_sample);
      }
      mem_expected = memio_fir.step(static_cast<Eval_T>(q_sample.to_double()));
    }
    const auto actual = math_engine->step(sample);
    const auto expected = fir.step(sample);
    if (ctx.arg.trace && (!mem_expected.input_accepted || mem_expected.input_index != expected.input_index ||
                          mem_expected.output_index_begin != expected.output_index_begin)) {
      throw std::runtime_error(mode + ": interpolator MEM/FIR block-index mismatch");
    }
    if (!actual.input_accepted || !expected.input_accepted || actual.input_index != expected.input_index ||
        actual.output_index_begin != expected.output_index_begin) {
      throw std::runtime_error(mode + ": interpolator FIR block-index mismatch at n=" + std::to_string(n));
    }

    typename Engine::StepResult fixed{};
    typename Engine::StepResult fixed_expected{};
    if (config.enabled) {
      Eval_T quantized_sample = sample;
      if (config.quantize_input) {
        const auto value = wbcic_detail::quantize_format(sc_dt::sc_fxval(static_cast<double>(sample)),
                                                          E::input_word_bits, E::input_integer_bits, config.rounding);
        quantized_sample = static_cast<Eval_T>(value.to_double());
      }
      fixed = fixed_engine->step(sample);
      fixed_expected = fixed_fir.step(quantized_sample);
      if (!fixed.input_accepted || fixed.input_index != expected.input_index ||
          fixed.output_index_begin != expected.output_index_begin) {
        throw std::runtime_error(mode + ": interpolator fixed block-index mismatch at n=" + std::to_string(n));
      }
    }

    for (std::size_t phase = 0; phase < E::m; ++phase) {
      if (ctx.arg.trace) {
        const auto& low = math_engine->get_last_trace().low;
        const auto& high = math_engine->get_last_trace().phases[phase];
        const auto write = [&](std::string_view name, double value) {
          write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpMathEngine", name, value);
        };
        if (phase == 0) {
          write("shared_comb", low.shared_comb); write("shared_comp", low.shared_comp);
          write("shared_scale", low.shared_scale); write("upper_comb", low.upper_comb);
          write("upper_comp", low.upper_comp); write("upper_scale", low.upper_scale);
          write("lower_delay", low.lower_delay); write("lower_x2", low.lower_times_two);
        }
        write("upper_insert", high.upper_insert); write("lower_insert", high.lower_insert);
        write("upper_integrator", high.upper_integrator); write("upper_delay", high.upper_delay);
        write("branch_sum", high.branch_sum); write("shared_integrator", high.shared_integrator);
        write("output", actual.outputs[phase]);
        write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpFirRef", "output", mem_expected.outputs[phase]);
        std::ostringstream line;
        line << std::setprecision(std::numeric_limits<double>::max_digits10)
             << "n=" << n << " phase=" << phase << " m=" << high.output_index << " in=" << sample
             << " shared_comb=" << low.shared_comb << " upper_comb=" << low.upper_comb
             << " upper_integrator=" << high.upper_integrator << " branch_sum=" << high.branch_sum
             << " out=" << actual.outputs[phase];
        trace->write_line(line.str());
        if (config.enabled) {
          const auto& fixed_low = fixed_engine->get_last_trace().low;
          const auto& fixed_high = fixed_engine->get_last_trace().phases[phase];
          const auto write_fixed = [&](std::string_view name, double value) {
            write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpFixedEngine", name, value);
          };
          if (phase == 0) {
            write_fixed("shared_comb", fixed_low.shared_comb); write_fixed("shared_comp", fixed_low.shared_comp);
            write_fixed("shared_scale", fixed_low.shared_scale); write_fixed("upper_comb", fixed_low.upper_comb);
            write_fixed("upper_comp", fixed_low.upper_comp); write_fixed("upper_scale", fixed_low.upper_scale);
            write_fixed("lower_delay", fixed_low.lower_delay); write_fixed("lower_x2", fixed_low.lower_times_two);
          }
          write_fixed("upper_insert", fixed_high.upper_insert); write_fixed("lower_insert", fixed_high.lower_insert);
          write_fixed("upper_integrator", fixed_high.upper_integrator);
          write_fixed("upper_delay", fixed_high.upper_delay);
          write_fixed("branch_sum", fixed_high.branch_sum);
          write_fixed("shared_integrator", fixed_high.shared_integrator);
          write_signal_mem(ctx, case_dir, signal_mem, "WbCicInterpFixedEngine", "output", fixed.outputs[phase]);
          std::ostringstream fixed_line;
          fixed_line << std::setprecision(std::numeric_limits<double>::max_digits10)
                     << "n=" << n << " phase=" << phase << " m=" << fixed_high.output_index
                     << " shared_comb=" << fixed_low.shared_comb << " upper_integrator="
                     << fixed_high.upper_integrator << " out=" << fixed.outputs[phase];
          fixed_trace->write_line(fixed_line.str());
        }
      }
      const double error = std::fabs(static_cast<double>(actual.outputs[phase] - expected.outputs[phase]));
      max_math_error = std::max(max_math_error, error);
      if (!std::isfinite(error) || error > 2e-6) {
        throw std::runtime_error(mode + ": interpolator math/FIR mismatch at input=" + std::to_string(n) +
                                 " phase=" + std::to_string(phase));
      }
      if (config.enabled) {
        const double fixed_error = std::fabs(static_cast<double>(fixed.outputs[phase] -
                                                                 fixed_expected.outputs[phase]));
        max_fixed_error = std::max(max_fixed_error, fixed_error);
        if (!std::isfinite(fixed_error) || fixed_error > ctx.arg.fixedpoint_tol + 1e-12) {
          throw std::runtime_error(mode + ": interpolator fixed/FIR mismatch at input=" +
                                   std::to_string(n) + " phase=" + std::to_string(phase));
        }
      }
      if (ctx.arg.trace && output_count < 16) {
        Out(ctx) << "[WBCIC-I " << mode << "] n=" << n << " phase=" << phase
                 << " y=" << actual.outputs[phase] << " fir=" << expected.outputs[phase]
                 << " err=" << error << "\n";
      }
      ++output_count;
    }

    if (interpolator_csv) {
      wbintrp_writecsv<E>(*interpolator_csv, mode, sample, actual, expected, math_engine->get_last_trace(),
                          config.enabled ? &fixed : nullptr);
    }
  }

  if (output_count != samples.size() * E::m || math_engine->get_input_count() != samples.size() ||
      math_engine->get_output_count() != output_count || fir.get_input_count() != samples.size() ||
      fir.get_output_count() != output_count ||
      (config.enabled && fixed_engine->get_output_count() != output_count)) {
    throw std::runtime_error(mode + ": interpolator count mismatch");
  }
  if (interpolator_csv) interpolator_csv->close(ctx);
  if (trace) trace->close(ctx);
  if (fixed_trace) fixed_trace->close(ctx);
  close_signal_mem(ctx, signal_mem);
  if (!ctx.arg.load_trace.empty()) compare_signal_mem(case_dir, ctx.arg.load_trace);
  Out(ctx) << "[WBCIC-I] PASS " << mode << " inputs=" << samples.size() << " outputs=" << output_count
           << " max_math_err=" << max_math_error;
  if (config.enabled) Out(ctx) << " max_fixed_err=" << max_fixed_error;
  Out(ctx) << "\n";
}

}  // namespace wbcic_detail

template <typename E>
bool WbCicDeciEngine<E>::run_testbench(Context<E>& ctx) {
  try {
    const fs::path output_dir = !ctx.arg.output.empty()
      ? fs::path(ctx.arg.output)
      : fs::path("wbcic_testvectors");
    fs::create_directories(output_dir);
    if (ctx.arg.fixedpoint_tol < 0 || !std::isfinite(ctx.arg.fixedpoint_tol)) {
      throw std::invalid_argument("--fixedpoint-tol must be finite and nonnegative");
    }
    wbcic_detail::export_fir_taps<E>(ctx, output_dir, false);
    if (!ctx.arg.load_trace.empty()) {
      wbcic_detail::compare_signal_mem(output_dir / "wbcic_decimate", ctx.arg.load_trace);
    }
    for (const std::string mode : {"impulse", "constant", "multitone", "random"}) {
      wbcic_detail::run_decimate_case<E>(ctx, output_dir, mode);
    }
    if (!WbCicInterpEngine<E>::run_testbench(ctx)) return false;
    Out(ctx) << "[WBCIC] PASS all M:1 and 1:M engine cases; trace=" << ctx.arg.trace << "\n";
    return true;
  } catch (const std::exception& error) {
    Out(ctx) << "[WBCIC] FAIL: " << error.what() << "\n";
    return false;
  }
}

template <typename E>
bool WbCicInterpEngine<E>::run_testbench(Context<E>& ctx) {
  try {
    const fs::path output_dir = !ctx.arg.output.empty()
      ? fs::path(ctx.arg.output)
      : fs::path("wbcic_testvectors");
    fs::create_directories(output_dir);
    if (ctx.arg.fixedpoint_tol < 0 || !std::isfinite(ctx.arg.fixedpoint_tol)) {
      throw std::invalid_argument("--fixedpoint-tol must be finite and nonnegative");
    }
    wbcic_detail::export_fir_taps<E>(ctx, output_dir, true);
    if (!ctx.arg.load_trace.empty()) {
      wbcic_detail::compare_signal_mem(output_dir / "wbcic_interpolate", ctx.arg.load_trace);
    }
    for (const std::string mode : {"impulse", "constant", "multitone", "random"}) {
      wbcic_detail::run_interpolate_case<E>(ctx, output_dir, mode);
    }
    Out(ctx) << "[WBCIC-I] PASS all 1:M engine cases; group_delay=" << get_group_delay() << "\n";
    return true;
  } catch (const std::exception& error) {
    Out(ctx) << "[WBCIC-I] FAIL: " << error.what() << "\n";
    return false;
  }
}

#ifdef ADPT_ENABLE_WBCIC_ENGINE
using EngineArch = ADPT_TARGET;
template bool WbCicDeciEngine<EngineArch>::run_testbench(Context<EngineArch>&);
template std::unique_ptr<WbCicDeciEngine<EngineArch>>
WbCicDeciEngine<EngineArch>::create(Context<EngineArch>&, std::string_view);
template bool WbCicInterpEngine<EngineArch>::run_testbench(Context<EngineArch>&);
template std::unique_ptr<WbCicInterpEngine<EngineArch>>
WbCicInterpEngine<EngineArch>::create(Context<EngineArch>&, std::string_view);
// The independent CLI target has a different Context<E>; keep its instantiations
// in this translation unit so the shared non-template definitions have one owner.
template bool WbCicInterpEngine<WbCicInterpArch>::run_testbench(Context<WbCicInterpArch>&);
template std::unique_ptr<WbCicInterpEngine<WbCicInterpArch>>
WbCicInterpEngine<WbCicInterpArch>::create(Context<WbCicInterpArch>&, std::string_view);
#endif

}  // namespace adptsysc
