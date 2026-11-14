#pragma once

#include <adptsysc/adptsysc.hh>
#include <adptsysc/sysc-wbcic-engine.hh>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adptsysc::wbcic_detail {

// FIR-equivalent reference coefficients for $readmemh; the CIC topology does not need a ROM.
// WbCicCoeffs use signed Q2.30 with convergent rounding, independently of the Q format of the I/O vectors.
template <typename E>
void export_fir_taps(Context<E>& ctx, const fs::path& directory, bool interpolate) {
  using Coeff = sc_dt::sc_fixed<32, 2, sc_dt::SC_RND_CONV, sc_dt::SC_SAT>;
  if (!ctx.arg.trace) return;
  const json taps = interpolate ? WbCicInterpFirRef<E>().get_hyperparams()
                                : WbCicDeciFirRef<E>().get_hyperparams();
  const std::string stem = interpolate ? "WbCicInterpFirRef.taps" : "WbCicDeciFirRef.taps";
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
    // to_hex() may include an extra fractional nibble for Q2.30; encode exactly 32 ROM bits.
    const auto signed_word = std::llround(quantized.to_double() * std::ldexp(1.0, 30));
    std::ostringstream word;
    word << std::hex << std::setw(8) << std::setfill('0') << static_cast<std::uint32_t>(signed_word);
    mem->write_line(word.str());
  }
  mem->close(ctx);
}

inline std::vector<double> 
get_samples(const std::string& mode, std::size_t count) {
  std::vector<double> values(count, 0.0);
  if (mode == "impulse") {
    values[0] = 0.5;
  } else if (mode == "constant") {
    std::fill(values.begin(), values.end(), 0.125);
  } else if (mode == "random") {
    std::mt19937 generator(0x51c123u);
    std::uniform_real_distribution<double> distribution(-0.2, 0.2);
    for (auto& value : values) value = distribution(generator);
  } else {
    throw std::invalid_argument("unsupported WBCIC test case");
  }
  return values;
}

inline void close_enough(double actual, double expected, const std::string& location) {
  const double tolerance = 1e-7 * std::max({1.0, std::abs(actual), std::abs(expected)});
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    std::ostringstream message;
    message << std::setprecision(17) << location << ": actual=" << actual << " expected=" << expected;
    throw std::runtime_error(message.str());
  }
}

template <typename E>
std::optional<json> 
load_tap_hyperparams(Context<E>& ctx, bool interpolator) {
  if (ctx.arg.load_tap_json.empty()) return std::nullopt;
  std::ifstream input(ctx.arg.load_tap_json);
  if (!input) throw std::runtime_error("cannot open WBCIC tap JSON: " + ctx.arg.load_tap_json);
  const json config = json::parse(input);
  const std::string key = interpolator ? "interpolator" : "decimator";
  if (config.contains(key)) return config.at(key);
  if (!config.contains("decimator") && !config.contains("interpolator")) return config;
  throw std::invalid_argument("WBCIC tap JSON has no " + key + " entry");
}

template <typename E>
void export_case(Context<E>& ctx, const fs::path& root, const std::string& mode,
                 const std::string& class_name, const std::vector<double>& actual,
                 const std::vector<double>& expected) {
  if (!ctx.arg.trace) return;
  const auto directory = root / (std::string("wbcic_") + mode);
  const auto prefix = directory / class_name;
  auto mem = OutputFile<E>::open(ctx, prefix.string() + ".output.mem");
  auto trace = OutputFile<E>::open(ctx, prefix.string() + ".trace");
  auto csv = OutputFile<E>::open(ctx, prefix.string() + ".csv");
  trace->write_line("# accepted outputs only; the MEM file contains one Q-format word per line");
  csv->write_line("output_index,actual,math_reference,error");
  for (std::size_t n = 0; n < actual.size(); ++n) {
    typename E::Fxpt_T word = actual[n];
    mem->write_line(syscfx_to_hexword(word));
    std::ostringstream row;
    row << std::setprecision(17) << n << ',' << actual[n] << ',' << expected[n] << ','
        << (actual[n] - expected[n]);
    csv->write_line(row.str());
    std::ostringstream readable;
    readable << std::setprecision(17) << "output_index=" << n << " actual=" << actual[n]
             << " expected=" << expected[n];
    trace->write_line(readable.str());
  }
  mem->close(ctx);
  trace->close(ctx);
  csv->close(ctx);

  if (!ctx.arg.load_trace.empty()) {
    const auto reference = fs::path(ctx.arg.load_trace) / (std::string("wbcic_") + mode) /
                           (class_name + ".output.mem");
    const auto generated = fs::path(prefix.string() + ".output.mem");
    if (fs::absolute(generated).lexically_normal() == fs::absolute(reference).lexically_normal()) {
      throw std::invalid_argument("--load-trace must differ from the WBCIC output directory");
    }
    std::ifstream lhs(generated), rhs(reference);
    if (!lhs || !rhs || !std::equal(std::istreambuf_iterator<char>(lhs), std::istreambuf_iterator<char>(),
                                   std::istreambuf_iterator<char>(rhs), std::istreambuf_iterator<char>())) {
      throw std::runtime_error("WBCIC trace differs from " + reference.string());
    }
  }
}

}  // namespace adptsysc::wbcic_detail
