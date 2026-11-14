#include <adptsysc/sysc-psSrrc-engine.hh>
#include <adptsysc/config.hh>
#include <adptsysc/adptsysc.hh>
#include <adptsysc/common.hh>

#include <algorithm>
#include <limits>
#include <numeric>

namespace adptsysc::srrc_detail {
namespace {

std::int64_t integer(const json& value, std::string_view name) {
  if (!value.is_number_integer()) throw std::invalid_argument(std::string(name) + " must be an integer");
  if (value.is_number_unsigned() && value.get<std::uint64_t>() > std::uint64_t(INT64_MAX)) {
    throw std::invalid_argument(std::string(name) + " exceeds int64_t");
  }
  return value.get<std::int64_t>();
}

unsigned small_unsigned(const json& value, std::string_view name) {
  const auto result = integer(value, name);
  if (result < 0 || result > 1'000'000) throw std::invalid_argument(std::string(name) + " is out of range");
  return static_cast<unsigned>(result);
}

SrrcRounding rounding(const std::string& name) {
  if (name == "floor" || name == "SC_TRN") return SrrcRounding::floor;
  if (name == "truncate" || name == "SC_TRN_ZERO") return SrrcRounding::truncate;
  if (name == "nearest" || name == "nearest_even" || name == "SC_RND_CONV") return SrrcRounding::nearest_even;
  if (name == "ceil") return SrrcRounding::ceil;
  throw std::invalid_argument("SRRC rounding must be floor/truncate/nearest/ceil or its SystemC alias");
}

const char* rounding_name(SrrcRounding mode) {
  switch (mode) {
    case SrrcRounding::floor: return "floor";
    case SrrcRounding::truncate: return "truncate";
    case SrrcRounding::nearest_even: return "nearest";
    case SrrcRounding::ceil: return "ceil";
  }
  throw std::invalid_argument("invalid SRRC rounding enum");
}

// Evaluates the exact worst-case dynamic range across all polyphase sub-filters
// to determine the minimum accumulator bitwidth that guarantees zero overflow.
unsigned compute_polyphase_acc_width(const SrrcConfig& config) {
  // 1. Determine two's-complement input boundary values [xmin, xmax].
  // Uses arbitrary-precision SystemC sc_fxval to avoid host 64-bit integer overflow.
  const sc_dt::sc_fxval input_limit = sc_dt::sc_fxval(1) << static_cast<int>(config.in_w - 1);
  const sc_dt::sc_fxval x_min = -input_limit;
  const sc_dt::sc_fxval x_max = input_limit - 1;

  sc_dt::sc_fxval global_min(0);
  sc_dt::sc_fxval global_max(0);

  // 2. Iterate through each polyphase sub-filter branch (stride = inter_factor)
  for (std::size_t phase = 0; phase < config.inter_factor; ++phase) {
    sc_dt::sc_fxval pos_coeff_sum(0);
    sc_dt::sc_fxval neg_coeff_sum(0);

    // Sum positive and negative tap coefficients separately for this phase
    for (std::size_t k = phase; k < config.ntaps; k += config.inter_factor) {
      if (config.coeff[k] >= 0) {
        pos_coeff_sum += sc_dt::int64(config.coeff[k]);
      } else {
        neg_coeff_sum += sc_dt::int64(config.coeff[k]);
      }
    }

    // Worst-case minimum occurs when positive taps see x_min and negative taps see x_max
    const sc_dt::sc_fxval phase_min = (pos_coeff_sum * x_min) + (neg_coeff_sum * x_max);

    // Worst-case maximum occurs when positive taps see x_max and negative taps see x_min
    const sc_dt::sc_fxval phase_max = (pos_coeff_sum * x_max) + (neg_coeff_sum * x_min);

    // Update global extreme boundaries across all polyphase branches
    if (phase_min < global_min) global_min = phase_min;
    if (phase_max > global_max) global_max = phase_max;
  }

  // 3. Find the minimum two's-complement bitwidth that encloses [global_min, global_max]
  // Start from the single multiplier product wordlength (in_w + coef_w)
  unsigned acc_width = config.in_w + config.coef_w;

  while (true) {
    const sc_dt::sc_fxval acc_limit = sc_dt::sc_fxval(1) << static_cast<int>(acc_width - 1);
    const sc_dt::sc_fxval min_repr = -acc_limit;
    const sc_dt::sc_fxval max_repr = acc_limit - 1;

    // Terminate once both extreme bounds fit within the current wordlength
    if (global_min >= min_repr && global_max <= max_repr) {
      break;
    }
    ++acc_width;
  }

  return acc_width;
}

}  // namespace

// Computes the ideal Square-Root Raised Cosine (SRRC) pulse sample h(n)
// Implements the DC-normalized analytical formula from Eq. (1) of Pilato et al. (2017)
double srrc_ideal_pulse(double n, double alpha, std::size_t rho) {
  // Validate input parameters
  if (!std::isfinite(n) || !std::isfinite(alpha) || alpha < 0.0 || alpha > 1.0 || rho == 0) {
    throw std::invalid_argument("SRRC pulse requires finite n, alpha in [0, 1], and rho > 0");
  }

  // High-precision mathematical constants and normalized symbol time t_sym = t / T_sym
  const long double pi = std::acos(-1.0L);
  const long double t_sym = static_cast<long double>(n) / rho;

  // Case A: Center impulse peak at n = 0 (t_sym = 0)
  if (std::abs(t_sym) <= 1e-12L) {
    const long double peak_value = (1.0L - alpha + (4.0L * alpha / pi)) / rho;
    return static_cast<double>(peak_value);
  }

  // Case B: Degenerate case when alpha = 0 (degenerates into an ideal sinc pulse)
  if (alpha == 0.0) {
    const long double sinc_value = std::sin(pi * t_sym) / (pi * t_sym * rho);
    return static_cast<double>(sinc_value);
  }

  // Case C: Removable singularity points at |t_sym| = 1 / (4 * alpha)
  // Evaluated via L'Hopital's rule to resolve the 0/0 indeterminate form
  const long double t_singularity = 1.0L / (4.0L * static_cast<long double>(alpha));
  if (std::abs(std::abs(t_sym) - t_singularity) <= 1e-10L) {
    const long double angle = pi / (4.0L * alpha);
    const long double term_cos = (1.0L - 2.0L / pi) * std::cos(angle);
    const long double term_sin = (1.0L + 2.0L / pi) * std::sin(angle);
    const long double scale = static_cast<long double>(alpha) / (rho * std::sqrt(2.0L));
    return static_cast<double>(scale * (term_cos + term_sin));
  }

  // Case D: Regular sample points with non-zero denominator
  const long double q = 4.0L * alpha * t_sym;
  const long double sin_part = std::sin(pi * (1.0L - alpha) * t_sym);
  const long double cos_part = q * std::cos(pi * (1.0L + alpha) * t_sym);
  const long double numerator = sin_part + cos_part;
  const long double denominator = rho * pi * t_sym * (1.0L - q * q);

  return static_cast<double>(numerator / denominator);
}

unsigned esti_coefw_tailenv(double alpha, double span) {
  if (!std::isfinite(alpha) || alpha <= 0 || alpha > 1 || !std::isfinite(span) || span <= 1 / (2 * alpha)) {
    throw std::invalid_argument("SRRC paper Eq. (8) requires alpha>0 and span>1/(2*alpha)");
  }
  const double pi = std::acos(-1.0);
  const double bits = std::log2(1 + pi * (1 - alpha) / (4 * alpha)) + 2 * (std::log2(alpha) + std::log2(span) + 2);
  return static_cast<unsigned>(std::ceil(bits));
}

SrrcConfig resolve_config(const json& params, const SrrcConfig& previous, std::size_t factor) {
  // Validate that the parameter payload is a JSON object.
  if (!params.is_object()) {
    throw std::invalid_argument("SRRC hyperparameters must be a JSON object");
  }

  // Prevent users from manually overriding internally derived fields.
  for (const char* key : {"taps", "coeff", "coefficients", "coeff_scale", "auto_coeff_scale", "taps_are_external"}) {
    if (params.contains(key)) {
      throw std::invalid_argument(std::string(key) + " is internally generated by SRRC");
    }
  }

  SrrcConfig config = previous;

  // Verify that architectural interpolation factor and direction match this instance.
  if (params.contains("L") && small_unsigned(params.at("L"), "L") != factor) {
    throw std::invalid_argument("L is an architecture parameter; instantiate another SRRC architecture");
  }
  config.inter_factor = factor;

  if (params.contains("direction") &&
      params.at("direction").get<std::string>() != "1:" + std::to_string(factor)) {
    throw std::invalid_argument("SRRC direction must match its interpolation factor");
  }

  // Parse DSP filter specification parameters.
  if (params.contains("alpha")) config.alpha = params.at("alpha").get<double>();
  if (params.contains("rho")) config.rho = small_unsigned(params.at("rho"), "rho");
  if (params.contains("ntaps")) config.ntaps = small_unsigned(params.at("ntaps"), "ntaps");
  if (params.contains("fs")) config.fs = params.at("fs").get<double>();

  // Parse impulse symmetry center configuration.
  if (params.contains("center")) {
    config.auto_center = params.at("center").is_null();
    if (!config.auto_center) {
      config.center = params.at("center").get<double>();
    }
  }
  if (params.contains("auto_center")) config.auto_center = params.at("auto_center").get<bool>();

  // Parse fixed-point datapath bit widths and auto-sizing flags.
  if (params.contains("in_w")) config.in_w = small_unsigned(params.at("in_w"), "in_w");

  if (params.contains("coef_w")) {
    config.coef_w = small_unsigned(params.at("coef_w"), "coef_w");
    config.auto_coef_w = (config.coef_w == 0);
  }
  if (params.contains("auto_coef_w")) config.auto_coef_w = params.at("auto_coef_w").get<bool>();

  if (params.contains("acc_w")) {
    config.acc_w = params.at("acc_w").is_null() ? 0 : small_unsigned(params.at("acc_w"), "acc_w");
    config.auto_acc_w = (config.acc_w == 0);
  }
  if (params.contains("auto_acc_w")) config.auto_acc_w = params.at("auto_acc_w").get<bool>();

  if (params.contains("out_w")) {
    config.out_w = params.at("out_w").is_null() ? 0 : small_unsigned(params.at("out_w"), "out_w");
    config.auto_out_w = (config.out_w == 0);
  }
  if (params.contains("auto_out_w")) config.auto_out_w = params.at("auto_out_w").get<bool>();

  // Parse output post-processing options.
  if (params.contains("shift")) {
    const auto shift = integer(params.at("shift"), "shift");
    if (shift < -62 || shift > 62) {
      throw std::invalid_argument("SRRC shift must be in [-62,62]");
    }
    config.shift = static_cast<int>(shift);
  }
  if (params.contains("rounding")) config.rounding = rounding(params.at("rounding").get<std::string>());
  if (params.contains("saturate")) config.saturate = params.at("saturate").get<bool>();
  if (params.contains("latency")) config.latency = small_unsigned(params.at("latency"), "latency");

  // Validate filter parameters against physical and algorithmic constraints.
  if (!std::isfinite(config.alpha) || config.alpha < 0.0 || config.alpha > 1.0 ||
      config.rho < 1 || config.rho > 1'000'000 || factor < 1 ||
      config.ntaps < 2 || config.ntaps > 1'000'000 || 
      !std::isfinite(config.fs) || config.fs <= 0.0) {
    throw std::invalid_argument("invalid SRRC alpha/rho/ntaps/fs");
  }

  // Resolve impulse center position to the geometric midpoint if auto_center is enabled.
  if (config.auto_center) {
    config.center = (static_cast<double>(config.ntaps) - 1.0) / 2.0;
  }
  if (!std::isfinite(config.center) || config.center < 0.0 || config.center > static_cast<double>(config.ntaps - 1)) {
    throw std::invalid_argument("SRRC center must lie within the coefficient array");
  }

  // Evaluate theoretical minimum coefficient bits from tail envelope bound (Pilato et al. Eq. 8).
  const double span = static_cast<double>(config.ntaps - 1) / config.rho;
  config.esti_coefw_tailres = (config.alpha > 0.0 && span > 1.0 / (2.0 * config.alpha))
                                ? esti_coefw_tailenv(config.alpha, span)
                                : 0;

  if (config.auto_coef_w) {
    if (!config.esti_coefw_tailres) {
      throw std::invalid_argument("Eq. (8) is unavailable; specify coef_w explicitly");
    }
    config.coef_w = config.esti_coefw_tailres;
  }

  // Enforce supported wordlength limits to prevent arithmetic container overflow.
  if (config.in_w < 1 || config.in_w > 32 || 
      config.coef_w < 2 || config.coef_w > 31 ||
      config.in_w + config.coef_w > 63) {
    throw std::invalid_argument("invalid SRRC input/coefficient widths");
  }

  // Compute fixed-point scaling factor mapping peak h(0) to maximum positive dynamic range.
  const double max_positive_code = ((sc_dt::sc_fxval(1) << int(config.coef_w - 1)) - 1).to_double();
  config.coeff_scale = max_positive_code / srrc_ideal_pulse(0, config.alpha, config.rho);

  // Evaluate ideal continuous-time samples and quantize into fixed-point coefficients.
  config.taps.resize(config.ntaps);
  config.coeff.resize(config.ntaps);
  sc_dt::sc_fix coefficient(0, config.coef_w, config.coef_w, sc_dt::SC_RND_INF, sc_dt::SC_SAT);

  for (std::size_t k = 0; k < config.ntaps; ++k) {
    const double time_offset = static_cast<double>(k) - config.center;
    config.taps[k] = srrc_ideal_pulse(time_offset, config.alpha, config.rho);

    coefficient = config.taps[k] * config.coeff_scale;
    if (coefficient.overflow_flag()) {
      throw std::invalid_argument("SRRC coefficient overflows coef_w");
    }
    config.coeff[k] = to_stored_integer(coefficient);
  }

  // Derive worst-case polyphase accumulator bitwidth to guarantee zero overflow.
  config.required_acc_w = compute_polyphase_acc_width(config);
  if (config.auto_acc_w) config.acc_w = config.required_acc_w;
  if (config.auto_out_w) config.out_w = config.acc_w;

  // Validate accumulator and output wordlength bounds.
  if (config.acc_w < config.in_w + config.coef_w || config.acc_w > 63 ||
      config.out_w < 1 || config.out_w > 63) {
    throw std::invalid_argument("invalid SRRC accumulator/output widths");
  }

  return config;
}

json hyperparams(std::string_view type, const SrrcConfig& config) {
  std::vector<std::int64_t> sums(config.inter_factor, 0);
  for (std::size_t k = 0; k < config.ntaps; ++k) sums[k % config.inter_factor] += std::abs(config.coeff[k]);
  return {
    {"otype", std::string(type)}, {"direction", "1:" + std::to_string(config.inter_factor)},
    {"alpha", config.alpha}, {"rho", config.rho}, {"L", config.inter_factor}, {"ntaps", config.ntaps},
    {"fs", config.fs}, {"input_rate_hz", config.fs / config.inter_factor},
    {"chip_rate_hz", config.fs / config.rho}, {"center", config.center}, {"auto_center", config.auto_center},
    {"effective_span_symbols", static_cast<double>(config.ntaps - 1) / config.rho},
    {"in_w", config.in_w}, {"coef_w", config.coef_w}, {"acc_w", config.acc_w}, {"out_w", config.out_w},
    {"auto_coef_w", config.auto_coef_w}, {"auto_acc_w", config.auto_acc_w}, {"auto_out_w", config.auto_out_w},
    {"shift", config.shift}, {"rounding", rounding_name(config.rounding)}, {"saturate", config.saturate},
    {"latency", config.latency}, {"latency_applied", false},
    {"derived_coeff_scale", config.coeff_scale}, {"coefficient_source", "internal paper Eq. (1)"},
    {"coefficient_quantization", "SC_RND_INF"}, {"fixed_point_backend", "SystemC sc_fix"},
    {"paper_coeff_bits", config.esti_coefw_tailres ? json(config.esti_coefw_tailres) : json(nullptr)},
    {"esti_coefw_tailres", config.esti_coefw_tailres ? json(config.esti_coefw_tailres) : json(nullptr)},
    {"required_acc_w", config.required_acc_w}, {"phase_abs_sums", sums},
    {"floating_dc_gain", std::accumulate(config.taps.begin(), config.taps.end(), 0.0)},
    {"integer_dc_gain", std::accumulate(config.coeff.begin(), config.coeff.end(), std::int64_t(0))},
  };
}

// Extracts the underlying two's-complement integer bit pattern (stored integer)
// from a SystemC fixed-point value, bypassing numeric scaling.
std::int64_t to_stored_integer(const sc_dt::sc_fix& value) {
  // Native bit transport preserves all 63 bits on older SystemC builds
  // where numeric sc_fix::to_int64() could lose upper bits.
  sc_dt::sc_signed bits(value.wl());
  bits = value.range();
  return bits.to_int64();
}

// Maps the SRRC rounding enum to the native SystemC quantization mode.
// Note: SystemC does not provide a native ceiling mode (e.g., SC_CEIL), so ceil mode
// is mapped to SC_TRN here and resolved via arithmetic inversion in quantize_output().
sc_dt::sc_q_mode to_sc_quantmode(SrrcRounding mode) {
  switch (mode) {
    case SrrcRounding::floor: 
      return sc_dt::SC_TRN;
    case SrrcRounding::truncate: 
      return sc_dt::SC_TRN_ZERO;
    case SrrcRounding::nearest_even: 
      return sc_dt::SC_RND_CONV;
    case SrrcRounding::ceil: 
      return sc_dt::SC_TRN;
  }
  throw std::invalid_argument("invalid SRRC rounding enum");
}

// Formats the high-precision accumulator sum into the final target output wordlength.
// Applies arithmetic bit shifting, quantization rounding, and saturation/wrap handling.
sc_dt::sc_fix quantize_output(const sc_dt::sc_fix& sum, const SrrcConfig& config) {
  // Use arbitrary-precision sc_fxval for scaling to prevent premature intermediate overflow.
  sc_dt::sc_fxval scaled = sum;
  if (config.shift >= 0) {
    scaled >>= config.shift;
  } else {
    scaled <<= -config.shift;
  }

  // Configure output target format with wordlength out_w and zero fractional bits.
  sc_dt::sc_fix output(
    0, 
    config.out_w, 
    config.out_w, 
    to_sc_quantmode(config.rounding),
    config.saturate ? sc_dt::SC_SAT : sc_dt::SC_WRAP
  );

  if (config.rounding == SrrcRounding::ceil) {
    // Emulate ceiling rounding using the identity ceil(x) = -floor(-x).
    // Allocate an extra sign-guard bit (+1) to prevent two's-complement negation overflow
    // when negating the most negative representable value.
    const unsigned safe_width = config.acc_w + std::max(0, -config.shift) + 1;
    sc_dt::sc_fix negated_floor(0, safe_width, safe_width, sc_dt::SC_TRN, sc_dt::SC_WRAP);
    negated_floor = -scaled;
    output = -negated_floor;
  } else {
    output = scaled;
  }

  return output;
}

template <typename E, typename Model>
void export_srrc_model_taps(Context<E>& ctx, const fs::path& dir, const Model& model) {
  if (!ctx.arg.trace) return;

  const std::string stem = std::string(model.get_name()) + ".taps";
  const fs::path tap_dir = dir / "pulse_shaping_srrc";

  if constexpr (std::is_same_v<Model, PulseShapingSrrcFixedModel<E>>) {
    const auto& config = model.get_config();
    const json hyper = model.get_hyperparams();

    auto json_out = OutputFile<E>::open(ctx, tap_dir / (stem + ".json"));
    json description = hyper;
    description["rom"] = {
      {"word_bits", config.coef_w},
      {"integer_bits", config.coef_w},
      {"fractional_bits", 0},
      {"rounding", "SC_RND_INF"},
      {"overflow", "SC_SAT"},
      {"encoding", "twos_complement_hex"},
      {"ntaps", config.ntaps},
      {"inter_factor", config.inter_factor},
      {"coeff_scale", config.coeff_scale}
    };
    json_out->write_line(description.dump(2));
    json_out->close(ctx);

    auto mem = OutputFile<E>::open(ctx, tap_dir / (stem + ".mem"));
    for (const std::int64_t coeff : model.get_coefficients()) {
      const sc_dt::sc_fix quantized(sc_dt::int64(coeff), config.coef_w, config.coef_w,
                                    sc_dt::SC_TRN, sc_dt::SC_WRAP);
      mem->write_line(syscfx_to_hexword(quantized));
    }
    mem->close(ctx);

    if (config.inter_factor > 1) {
      for (std::size_t phase = 0; phase < config.inter_factor; ++phase) {
        const std::string phase_stem = stem + ".phase" + std::to_string(phase);
        auto phase_mem = OutputFile<E>::open(ctx, tap_dir / (phase_stem + ".mem"));

        for (std::size_t k = phase; k < config.ntaps; k += config.inter_factor) {
          const sc_dt::sc_fix phase_coeff(sc_dt::int64(config.coeff[k]), config.coef_w,
                                          config.coef_w, sc_dt::SC_TRN, sc_dt::SC_WRAP);
          phase_mem->write_line(syscfx_to_hexword(phase_coeff));
        }
        phase_mem->close(ctx);
      }
    }
  } else if constexpr (std::is_same_v<Model, PulseShapingSrrcModel<E>>) {
    auto json_out = OutputFile<E>::open(ctx, tap_dir / (stem + ".float.json"));
    json_out->write_line(model.get_hyperparams().dump(2));
    json_out->close(ctx);

    auto mem = OutputFile<E>::open(ctx, tap_dir / (stem + ".float.mem"));
    for (const double tap : model.get_taps()) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.15e", tap);
      mem->write_line(buf);
    }
    mem->close(ctx);
  }
}

template <typename E, typename T>
void write_signal_mem(Context<E>& ctx, const fs::path& case_dir,
                      std::map<std::string, std::unique_ptr<OutputFile<E>>>& files,
                      std::string_view model_name, std::string_view signal, const T& value,
                      unsigned bit_width = 0) {
  const std::string filename = std::string(model_name) + "." + std::string(signal) + ".mem";
  auto& out = files[filename];
  if (!out) out = OutputFile<E>::open(ctx, case_dir / filename);

  // 若呼叫端有傳入明確 bit_width (例如 config.out_w)，依該寬度格式化 Hex
  if (bit_width > 0) {
    const sc_dt::sc_fix fix_val(sc_dt::int64(value), bit_width, bit_width,
                                sc_dt::SC_TRN, sc_dt::SC_WRAP);
    out->write_line(syscfx_to_hexword(fix_val));
  } else if constexpr (std::is_integral_v<T>) {
    // 若為整數型別且未傳入寬度，依信號名稱自動對齊架構配置，避免遭預設 Input_T 截斷
    unsigned width = E::input_word_bits;
    if (signal == "output" || signal == "dout") {
      width = (E::output_word_bits > 0) ? E::output_word_bits : E::accum_word_bits;
    } else if (signal == "accumulator" || signal == "acc") {
      width = E::accum_word_bits;
    }
    if (width == 0) width = 64;

    const sc_dt::sc_fix fix_val(sc_dt::int64(value), width, width,
                                sc_dt::SC_TRN, sc_dt::SC_WRAP);
    out->write_line(syscfx_to_hexword(fix_val));
  } else {
    // SystemC 原生定點數型別或通用型別直接輸出
    if constexpr (requires { value.to_hex(); }) {
      out->write_line(syscfx_to_hexword(value));
    } else {
      write_syscfx_hexword<E>(*out, value);
    }
  }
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
void close_signal_mem(Context<E>& ctx,
                      std::map<std::string, std::unique_ptr<OutputFile<E>>>& files) {
  for (auto& [name, out] : files) {
    if (out) out->close(ctx);
  }
}

}  // namespace adptsysc::srrc_detail

#if defined(ADPT_ENABLE_SRRC_ENGINE)
#include <adptsysc/sysc-psSrrc-testbench.hh>

namespace adptsysc {
template <typename E>
bool PulseShapingSrrcModel<E>::run_testbench(Context<E>& ctx) {
  return srrc_detail::srrc_model_run(ctx, false);
}

template <typename E>
bool PulseShapingSrrcFixedModel<E>::run_testbench(Context<E>& ctx) {
  return srrc_detail::srrc_model_run(ctx, true);
}

// One generated translation unit owns helpers and both runner entry points.
template bool 
PulseShapingSrrcModel<PulseShapeSrrcSharedArch>::run_testbench(Context<PulseShapeSrrcSharedArch>&);
template bool 
PulseShapingSrrcFixedModel<PulseShapeSrrcFixedArch>::run_testbench(Context<PulseShapeSrrcFixedArch>&);
}  // namespace adptsysc
#endif