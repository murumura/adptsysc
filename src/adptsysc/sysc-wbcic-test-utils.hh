#pragma once

#include <adptsysc/adptsysc.hh>
#include <adptsysc/sysc-wbcic-engine.hh>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adptsysc::wbcic_test_detail {

inline std::vector<double> samples(const std::string& mode, std::size_t count) {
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
void validate_taps(Context<E>& ctx, bool interpolator) {
  if (ctx.arg.load_tap_json.empty()) return;
  std::ifstream input(ctx.arg.load_tap_json);
  if (!input) throw std::runtime_error("cannot open WBCIC tap JSON: " + ctx.arg.load_tap_json);
  const json config = json::parse(input);
  const std::string key = interpolator ? "interpolator" : "decimator";
  if (config.contains(key)) {
    wbcic_detail::validate_topology_taps<E>(config.at(key), interpolator);
  } else if (!config.contains("decimator") && !config.contains("interpolator")) {
    wbcic_detail::validate_topology_taps<E>(config, interpolator);
  } else {
    throw std::invalid_argument("WBCIC tap JSON has no " + key + " entry");
  }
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

}  // namespace adptsysc::wbcic_test_detail
