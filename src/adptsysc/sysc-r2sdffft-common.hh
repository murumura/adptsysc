#pragma once

#include <systemc>
#include <adptsysc/design-lib.hh>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace adptsysc {

// Indices here are local to a stage's accepted data, not a wall-clock counter.
struct R2SdfSchedule {
  static unsigned nstages(std::size_t size) {
    if (size < 2 || !is_pow2(size)) {
      throw std::invalid_argument("FFT size must be a power of two >= 2");
    }
    return ceil_log2(size);
  }

  static std::size_t span(std::size_t size, unsigned stage, FFTFlowMode mode) {
    const unsigned m = nstages(size);
    if (stage >= m)
      throw std::out_of_range("FFT stage index");
    return std::size_t{1} << (mode == FFTFlowMode::DIT ? stage + 1 : m - stage);
  }

  static int twiddle_slot(std::size_t size, unsigned stage, FFTFlowMode mode) {
    const unsigned m = nstages(size);
    if (stage >= m)
      return -1;
    return mode == FFTFlowMode::DIT ? (stage == 0 ? -1 : static_cast<int>(stage - 1))
                                    : (stage + 1 == m ? -1 : static_cast<int>(stage));
  }

  static std::size_t twiddle_index(std::size_t size, unsigned stage, FFTFlowMode mode, std::size_t count) {
    const auto group = span(size, stage, mode);
    return (count & (group / 2 - 1)) * (size / group);
  }

  static bool select(std::size_t size, unsigned stage, FFTFlowMode mode, std::size_t count) {
    return (count & (span(size, stage, mode) / 2)) != 0;
  }

  static std::size_t bit_reverse(std::size_t index, unsigned bits) {
    std::size_t result = 0;
    for (unsigned b = 0; b < bits; ++b) {
      result = (result << 1) | (index & 1);
      index >>= 1;
    }
    return result;
  }

  // Axis rotations must be exact; libm sin(pi) residuals must not be truncated
  // into a negative LSB under SC_TRN.
  static std::complex<double> twiddle(std::size_t size, std::size_t k) {
    k %= size;
    if (k == 0)
      return {1, 0};
    if (k == size / 2)
      return {-1, 0};
    if (size >= 4 && k == size / 4)
      return {0, -1};
    if (size >= 4 && k == 3 * (size / 4))
      return {0, 1};
    const double angle = -2 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(size);
    return {std::cos(angle), std::sin(angle)};
  }
};

struct FFTFixedFormat {
  int word_bits = 16;
  int integer_bits = 12; // Includes the sign bit.

  void validate() const {
    if (word_bits < 2 || word_bits > 256 || integer_bits < 1 || integer_bits > word_bits) {
      throw std::invalid_argument("FFT format needs 2 <= W <= 256 and 1 <= I <= W");
    }
  }

  json describe() const {
    return {
        {"word_bits", word_bits},
        {"integer_bits", integer_bits},
        {"fraction_bits", word_bits - integer_bits},
    };
  }
};

struct FFTNodeStats {
  std::size_t components = 0;
  std::size_t quantized = 0;
  std::size_t overflow = 0;
  double min_before = 0;
  double max_before = 0;
  double max_abs_before = 0;
  double max_abs_after = 0;
  double sum_error_squared = 0;

  void observe(const sc_dt::sc_fxval &before, const sc_dt::sc_fxval &after, bool quat = false, bool ovfl = false) {
    const double x = before.to_double();
    const double y = after.to_double();
    if (components == 0)
      min_before = max_before = x;
    ++components;
    quantized += quat;
    overflow += ovfl;
    min_before = std::min(min_before, x);
    max_before = std::max(max_before, x);
    max_abs_before = std::max(max_abs_before, std::abs(x));
    max_abs_after = std::max(max_abs_after, std::abs(y));
    sum_error_squared += (x - y) * (x - y);
  }

  json describe() const {
    return {
        {"components", components},       {"quantized", quantized},
        {"overflow", overflow},           {"min_before", min_before},
        {"max_before", max_before},       {"max_abs_before", max_abs_before},
        {"max_abs_after", max_abs_after}, {"local_mse", components ? sum_error_squared / components : 0.0},
    };
  }
};

// Shared bit-accurate arithmetic for both adapters. sc_fxval carries unrounded
// expressions; sc_fix applies the configured boundary policy at assignment.
// This is numerical/block-model code, not an SDF streaming implementation.
template <typename E>
class FFTFixedArithmetic {
public:
  static_assert(E::fx_signed, "FFT fixed arithmetic currently supports signed two's-complement data");
  using Value = sc_dt::sc_fxval;
  using Cx = ComplexPlain<Value>;

  struct Pair {
    Cx y0;
    Cx y1;
  };

  explicit FFTFixedArithmetic(std::size_t size)
      : size(size), formats(R2SdfSchedule::nstages(size), input_format()), shifts(formats.size(), 0),
        stage_stats(formats.size()), product_stats(formats.size()), butterfly_stats(formats.size()) {
    const typename E::Fxpt_T prototype{};
    input_format().validate();
    if (prototype.wl() != E::fx_word_bits || prototype.iwl() != E::fx_integer_bits ||
        E::fx_frac_bits != E::fx_word_bits - E::fx_integer_bits) {
      throw std::invalid_argument("FFT architecture fx_* metadata must match Fxpt_T");
    }
    qmode = prototype.q_mode();
    omode = prototype.o_mode();
    twiddle_format = input_format();
  }

  static FFTFixedFormat input_format() {
    return {E::fx_word_bits, E::fx_integer_bits};
  }

  void configure(const json &j) {
    // Validate the whole candidate before committing any runtime change.
    auto next = *this;

    if (j.contains("growth")) {
      for (std::size_t p = 0; p < formats.size(); ++p) {
        const int guard = j.at("growth").template get<bool>() ? static_cast<int>(p) + 2 : 0;
        next.formats[p] = {E::fx_word_bits + guard, E::fx_integer_bits + guard};
      }
    }

    if (j.contains("stages")) {
      const auto &a = j.at("stages");
      if (!a.is_array() || a.size() != formats.size()) {
        throw std::invalid_argument("one FFT format per stage required");
      }
      for (std::size_t p = 0; p < a.size(); ++p) {
        next.formats[p] = {
            a[p].at("word_bits").template get<int>(),
            a[p].at("integer_bits").template get<int>(),
        };
      }
    }

    if (j.contains("twiddle")) {
      next.twiddle_format = {
          j.at("twiddle").at("word_bits").template get<int>(),
          j.at("twiddle").at("integer_bits").template get<int>(),
      };
    }

    if (j.contains("fft_stage_shifts")) {
      next.shifts = j.at("fft_stage_shifts").template get<std::vector<unsigned>>();
    }

    if (j.contains("rounding")) {
      const auto s = j.at("rounding").template get<std::string>();
      if (s == "trn")
        next.qmode = sc_dt::SC_TRN;
      else if (s == "rnd_conv")
        next.qmode = sc_dt::SC_RND_CONV;
      else
        throw std::invalid_argument("FFT rounding must be trn or rnd_conv");
    }

    if (j.contains("overflow")) {
      const auto s = j.at("overflow").template get<std::string>();
      if (s == "wrap")
        next.omode = sc_dt::SC_WRAP;
      else if (s == "sat")
        next.omode = sc_dt::SC_SAT;
      else
        throw std::invalid_argument("FFT overflow must be wrap or sat");
    }

    for (const auto &f : next.formats)
      f.validate();
    next.twiddle_format.validate();

    if (next.twiddle_format.integer_bits < 2) {
      throw std::invalid_argument("twiddle format must represent both +1 and -1");
    }
    if (next.shifts.size() != formats.size() || std::any_of(next.shifts.begin(), next.shifts.end(), [](auto n) {
          return n > 31;
        })) {
      throw std::invalid_argument("FFT shift schedule needs one value in [0,31] per stage");
    }

    *this = std::move(next);
    reset_stats();
  }

  json configuration() const {
    json stages = json::array();
    for (const auto &f : formats)
      stages.push_back(f.describe());
    return {
        {"stages", stages},
        {"twiddle", twiddle_format.describe()},
        {"fft_stage_shifts", shifts},
        {"rounding", qmode == sc_dt::SC_RND_CONV ? "rnd_conv" : "trn"},
        {"overflow", omode == sc_dt::SC_SAT ? "sat" : "wrap"},
    };
  }

  void reset_stats() {
    input_stats = {};
    output_stats = {};
    std::fill(stage_stats.begin(), stage_stats.end(), FFTNodeStats{});
    std::fill(product_stats.begin(), product_stats.end(), FFTNodeStats{});
    std::fill(butterfly_stats.begin(), butterfly_stats.end(), FFTNodeStats{});
  }

  Cx input(const Cx &x) {
    return quantize(x, input_format(), input_stats, true);
  }

  Cx twiddle(std::size_t k) const {
    const auto w = R2SdfSchedule::twiddle(size, k);
    FFTNodeStats unused;
    return quantize({Value(w.real()), Value(w.imag())}, twiddle_format, unused);
  }

  Cx output(Cx x, bool inverse, bool distributed) {
    if (inverse && !distributed) {
      const auto m = R2SdfSchedule::nstages(size);
      x.re >>= m;
      x.im >>= m;
    }
    return quantize(x, input_format(), output_stats, true);
  }

  unsigned shift(unsigned p, bool inverse, bool distributed) const {
    return inverse ? (distributed ? 1u : 0u) : shifts.at(p);
  }

  template <typename Multiply>
  Pair butterfly(const Cx &a, const Cx &b, Cx w, bool use_twiddle, bool dit, bool inverse, unsigned stage,
                 unsigned right_shift, Multiply &&multiply) {
    if (inverse) {
      // Conjugate in wide precision, then multiply.
      w.im = -w.im;
    }
    Cx t = b;
    Pair raw;

    if (dit) {
      if (use_twiddle)
        t = multiply(b, w);
      observe(product_stats.at(stage), t);
      raw = {{a.re + t.re, a.im + t.im}, {a.re - t.re, a.im - t.im}};
    } else {
      raw = {{a.re + b.re, a.im + b.im}, {a.re - b.re, a.im - b.im}};
      if (use_twiddle)
        raw.y1 = multiply(raw.y1, w);
      observe(product_stats.at(stage), raw.y1);
    }

    observe(butterfly_stats.at(stage), raw.y0);
    observe(butterfly_stats.at(stage), raw.y1);

    raw.y0.re >>= right_shift;
    raw.y0.im >>= right_shift;
    raw.y1.re >>= right_shift;
    raw.y1.im >>= right_shift;

    // Scaling happens before the first narrow stage assignment.
    return {
        quantize(raw.y0, formats.at(stage), stage_stats.at(stage)),
        quantize(raw.y1, formats.at(stage), stage_stats.at(stage)),
    };
  }

  json report() const {
    json stages = json::array();
    for (std::size_t p = 0; p < formats.size(); ++p) {
      stages.push_back({
          {"stage", p},
          {"format", formats[p].describe()},
          {"unscaled", butterfly_stats[p].describe()},
          {"product", product_stats[p].describe()},
          {"stored", stage_stats[p].describe()},
      });
    }
    return {
        {"fft_size", size},
        {"input", input_stats.describe()},
        {"stages", stages},
        {"output", output_stats.describe()},
        {"configuration", configuration()},
    };
  }

  // A sufficient magnitude bound under the stated post-input-quantization
  // component limit. Includes the ACTUAL quantized coefficient norms and a
  // deterministic bound on stage rounding. No overflow is assumed in this
  // planning calculation; insufficient configured widths are reported.
  json plan(double component_bound, FFTFlowMode flow, bool inverse, bool distributed) const {
    if (!std::isfinite(component_bound) || component_bound < 0) {
      throw std::invalid_argument("FFT input component bound must be finite and nonnegative");
    }

    double magnitude = std::sqrt(2.0) * component_bound;
    json stages = json::array();

    for (unsigned p = 0; p < formats.size(); ++p) {
      double rho = 1;
      if (R2SdfSchedule::twiddle_slot(size, p, flow) >= 0) {
        for (std::size_t i = 0; i < R2SdfSchedule::span(size, p, flow) / 2; ++i) {
          const auto w = twiddle(R2SdfSchedule::twiddle_index(size, p, flow, i));
          rho = std::max(rho, std::hypot(w.re.to_double(), w.im.to_double()));
        }
      }

      const double gain = flow == FFTFlowMode::DIT ? 1 + rho : 2 * rho;
      const double before = std::ldexp(gain * magnitude, -static_cast<int>(shift(p, inverse, distributed)));
      const auto f = formats[p];
      const double quantum = std::ldexp(1.0, f.integer_bits - f.word_bits);
      const int integer_bits =
          before == 0 ? 1 : std::max(1, static_cast<int>(std::ceil(std::log2(before + quantum))) + 1);
      const double limit = std::ldexp(1.0, f.integer_bits - 1) - quantum;

      stages.push_back({
          {"stage", p},
          {"quantized_twiddle_norm_bound", rho},
          {"magnitude_before_cast_bound", before},
          {"sufficient_integer_bits", integer_bits},
          {"fraction_bits", f.word_bits - f.integer_bits},
          {"sufficient_word_bits", integer_bits + f.word_bits - f.integer_bits},
          {"configured_range_sufficient", before <= limit},
      });

      const double component_error = (qmode == sc_dt::SC_RND_CONV ? 0.5 : 1.0) * quantum;
      magnitude = before + std::sqrt(2.0) * component_error;
    }

    if (inverse && !distributed) {
      magnitude = std::ldexp(magnitude, -static_cast<int>(formats.size()));
    }

    const double output_quantum = std::ldexp(1.0, E::fx_integer_bits - E::fx_word_bits);
    return {
        {"input_component_bound_after_quantization", component_bound},
        {"stages", stages},
        {"output_magnitude_before_cast_bound", magnitude},
        {"output_range_sufficient", magnitude <= std::ldexp(1.0, E::fx_integer_bits - 1) - output_quantum},
        {"bound_kind", "sufficient_magnitude_bound_not_minimum_width"},
    };
  }

private:
  std::size_t size;
  std::vector<FFTFixedFormat> formats;
  FFTFixedFormat twiddle_format;
  std::vector<unsigned> shifts;
  sc_dt::sc_q_mode qmode;
  sc_dt::sc_o_mode omode;
  FFTNodeStats input_stats;
  FFTNodeStats output_stats;
  std::vector<FFTNodeStats> stage_stats;
  std::vector<FFTNodeStats> product_stats;
  std::vector<FFTNodeStats> butterfly_stats;

  static void observe(FFTNodeStats &stats, const Cx &x) {
    stats.observe(x.re, x.re);
    stats.observe(x.im, x.im);
  }

  Cx quantize(const Cx &x, FFTFixedFormat f, FFTNodeStats &stats, bool io = false) const {
    const typename E::Fxpt_T prototype{};
    const auto cast = [&](const Value &v) {
      sc_dt::sc_fix q(f.word_bits, f.integer_bits, io ? prototype.q_mode() : qmode, io ? prototype.o_mode() : omode);
      q = v;
      const Value result(q);
      stats.observe(v, result, q.quantization_flag(), q.overflow_flag());
      return result;
    };
    return {cast(x.re), cast(x.im)};
  }
};

} // namespace adptsysc