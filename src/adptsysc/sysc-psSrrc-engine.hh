#pragma once

#include <adptsysc/arch.hh>
#include <adptsysc/object.hh>
#include <sysc/datatypes/fx/sc_fix.h>
#include <sysc/datatypes/int/sc_signed.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace adptsysc {

template <typename E>
struct Context;

enum class SrrcRounding { floor, truncate, nearest_even, ceil };

// Design inputs only. taps/coeff/coeff_scale are internally derived, read-only
// through get_config(); none can be supplied through update_hyperparams().
// Raw fixed-model IO codes remain int64_t for scoreboard/TLM transport.
struct SrrcConfig {
  double alpha{0.2};
  std::size_t rho{15};
  std::size_t inter_factor{15};
  std::size_t ntaps{301};
  double fs{61.2e6};
  double center{150.0};
  bool auto_center{true};
  unsigned in_w{8};
  unsigned coef_w{11};
  unsigned acc_w{0};
  unsigned out_w{0};
  bool auto_coef_w{false};
  bool auto_acc_w{true};
  bool auto_out_w{true};
  int shift{0};
  SrrcRounding rounding{SrrcRounding::floor};
  bool saturate{true};
  unsigned latency{1};
  double coeff_scale{0};
  std::vector<double> taps;
  std::vector<std::int64_t> coeff; // Export view of SystemC-quantized coefficients.
  unsigned esti_coefw_tailres{0};
  unsigned required_acc_w{0};
};

namespace srrc_detail {
double srrc_ideal_pulse(double n, double alpha, std::size_t rho);
unsigned esti_coefw_tailenv(double alpha, double span);
SrrcConfig resolve_config(const json &params, const SrrcConfig &previous, std::size_t factor);
json hyperparams(std::string_view type, const SrrcConfig &config);
std::int64_t to_stored_integer(const sc_dt::sc_fix &value);
sc_dt::sc_q_mode to_sc_quantmode(SrrcRounding rounding);
sc_dt::sc_fix quantize_output(const sc_dt::sc_fix &sum, const SrrcConfig &config);

template <typename E>
SrrcConfig get_default_config() {
  SrrcConfig config;
  config.alpha = E::alpha_default;
  config.rho = E::rho;
  config.inter_factor = E::inter_factor;
  config.ntaps = E::ntaps;
  config.fs = E::fs_out_default;
  config.center = E::center_default;
  config.in_w = E::input_word_bits;
  config.coef_w = E::coeff_word_bits;
  config.acc_w = E::accum_word_bits;
  config.out_w = E::output_word_bits;
  config.auto_acc_w = config.acc_w == 0;
  config.auto_out_w = config.out_w == 0;
  config.shift = E::output_shift;
  config.latency = E::output_latency;
  config.saturate = E::saturate_output;
  return config;
}
} // namespace srrc_detail

template <typename T, std::size_t L>
struct SrrcBlock {
  bool input_accepted{false};
  std::size_t input_index{0};
  std::size_t output_index_begin{0};
  std::array<T, L> outputs{};
};

template <typename T, std::size_t L>
struct SrrcTrace {
  bool input_valid{false};
  std::size_t input_index{0};
  std::size_t output_index_begin{0};
  T input{};
  std::array<T, L> inserted{};
  std::array<T, L> accumulator{};
  std::array<T, L> outputs{};
};

// Independent algorithm reference: zero insertion + direct high-rate FIR.
// Fixed history, coefficient operands and MAC state are native sc_fix objects.
// No cycle scheduler, commutator or pipeline latency is implemented here.
template <typename E, bool Fixed>
class SrrcReference : public ObjectWithMutableHyperparams {
public:
  using Eval_T = std::conditional_t<Fixed, std::int64_t, typename E::Eval_T>;
  using StoreT = std::conditional_t<Fixed, sc_dt::sc_fix, Eval_T>;
  using AccumT = std::conditional_t<Fixed, sc_dt::sc_fix, long double>;
  using CountT = std::size_t;
  static constexpr CountT L = E::inter_factor;
  static_assert(L > 0);
  static_assert(Fixed || std::is_floating_point_v<Eval_T>);
  using StepResult = SrrcBlock<Eval_T, L>;
  using Trace = SrrcTrace<Eval_T, L>;

  explicit SrrcReference(std::string_view name = E::name)
      : config(srrc_detail::resolve_config(json::object(), srrc_detail::get_default_config<E>(), L)), inst_name(name),
        history(make_history_buffer(config)), fixed_coeff(make_fixed_coefficients(config)) {}

  json get_hyperparams() const override {
    return srrc_detail::hyperparams(Fixed ? "PulseShapingSrrcFixedModel" : "PulseShapingSrrcModel", config);
  }

  void update_hyperparams(const json &params) override {
    require<std::logic_error>(input_count_state == 0, "Reset SRRC before changing hyperparameters");
    auto next = srrc_detail::resolve_config(params, config, L);
    auto next_history = make_history_buffer(next);
    auto next_coeff = make_fixed_coefficients(next);
    config = std::move(next);
    history.swap(next_history);
    fixed_coeff.swap(next_coeff);
    input_count_state = 0;
    output_count_state = 0;
    last_trace = {};
  }

  void reset() {
    auto zeros = make_history_buffer(config);
    history.swap(zeros);
    input_count_state = 0;
    output_count_state = 0;
    last_trace = {};
  }

  // Accepted-stream API: false stalls completely; step(0,true) advances a zero slot.
  StepResult step(Eval_T sample, bool sample_fire = true) {
    if (!sample_fire) {
      last_trace = {};
      return {};
    }
    if constexpr (!Fixed) {
      require_arg(std::isfinite(sample), "SRRC: non-finite input sample");
    }
    auto input = make_zero_sample(config);
    input = sample; // Native fixed-point assignment owns input wrapping.
    StepResult result;
    result.input_accepted = true;
    result.input_index = input_count_state;
    result.output_index_begin = output_count_state;
    last_trace = {};
    last_trace.input_valid = true;
    last_trace.input_index = input_count_state;
    last_trace.output_index_begin = output_count_state;
    last_trace.input = to_scalar(input);

    for (CountT phase = 0; phase < L; ++phase) {
      const auto inserted = (phase == 0) ? input : make_zero_sample(config);
      // simulate shift register
      history.push_front(inserted);
      history.pop_back();
      const auto sum = filter_sample();
      Eval_T output{};
      Eval_T accumulator{};
      if constexpr (Fixed) {
        const sc_dt::sc_fix quantized = srrc_detail::quantize_output(sum, config);
        output = srrc_detail::to_stored_integer(quantized);
        accumulator = srrc_detail::to_stored_integer(sum);
      } else {
        output = static_cast<Eval_T>(sum);
        accumulator = static_cast<Eval_T>(sum);
      }
      result.outputs[phase] = output;
      last_trace.inserted[phase] = to_scalar(inserted);
      last_trace.accumulator[phase] = accumulator;
      last_trace.outputs[phase] = output;
    }
    ++input_count_state;
    output_count_state += L;
    return result;
  }

  // Full mathematical tail; does not mutate streaming state or apply latency metadata.
  std::vector<Eval_T> interpolate(const std::vector<Eval_T> &samples) const {
    if (samples.empty())
      return {};
    auto reference = *this;
    reference.reset();
    std::vector<Eval_T> result;
    const CountT tail_blocks = (config.ntaps - 1 + L - 1) / L;
    result.reserve((samples.size() + tail_blocks) * L);
    auto append = [&result](const StepResult &block) {
      result.insert(result.end(), block.outputs.begin(), block.outputs.end());
    };
    for (const auto sample : samples)
      append(reference.step(sample));
    for (CountT k = 0; k < tail_blocks; ++k)
      append(reference.step(Eval_T{}));
    result.resize(samples.size() * L + config.ntaps - 1);
    return result;
  }

  const SrrcConfig &get_config() const {
    return config;
  }

  const std::vector<double> &get_taps() const {
    return config.taps;
  }

  const std::vector<std::int64_t> &get_coefficients() const {
    return config.coeff;
  }

  const Trace &get_last_trace() const {
    return last_trace;
  }

  const std::string &get_name() const {
    return inst_name;
  }

  CountT get_input_count() const {
    return input_count_state;
  }

  CountT get_output_count() const {
    return output_count_state;
  }

  double get_group_delay() const {
    return config.center;
  }

  double get_coefficient_scale() const {
    return config.coeff_scale;
  }

  static double srrc_ideal_pulse(double n, double alpha, CountT rho) {
    return srrc_detail::srrc_ideal_pulse(n, alpha, rho);
  }

  static unsigned esti_coefw_tailenv(double alpha, double span) {
    return srrc_detail::esti_coefw_tailenv(alpha, span);
  }

  // Backward-compatible alias
  static unsigned minimum_coeff_bits(double alpha, double span) {
    return srrc_detail::esti_coefw_tailenv(alpha, span);
  }

private:
  // Generates a correctly typed zero-valued input sample for history flushing and zero-stuffing.
  static StoreT make_zero_sample(const SrrcConfig &c) {
    if constexpr (Fixed) {
      return sc_dt::sc_fix(0, c.in_w, c.in_w, sc_dt::SC_TRN, sc_dt::SC_WRAP);
    } else {
      return Eval_T{};
    }
  }

  static Eval_T to_scalar(const StoreT &value) {
    if constexpr (Fixed)
      return srrc_detail::to_stored_integer(value);
    else
      return value;
  }

  // Instantiates and clears the FIR delay line / history shift register with zero samples.
  static std::deque<StoreT> make_history_buffer(const SrrcConfig &c) {
    return std::deque<StoreT>(c.ntaps, make_zero_sample(c));
  }

  // Pre-allocates fixed-point coefficient operands to eliminate sc_fix constructor overhead inside MAC loops.
  static std::vector<sc_dt::sc_fix> make_fixed_coefficients(const SrrcConfig &c) {
    std::vector<sc_dt::sc_fix> values;
    if constexpr (Fixed) {
      values.reserve(c.ntaps);
      for (const auto coefficient : c.coeff) {
        values.emplace_back(sc_dt::int64(coefficient), c.coef_w, c.coef_w, sc_dt::SC_TRN, sc_dt::SC_WRAP);
      }
    }
    return values;
  }

  AccumT filter_sample() const {
    if constexpr (Fixed) {
      sc_dt::sc_fix sum(0, config.acc_w, config.acc_w, sc_dt::SC_TRN, sc_dt::SC_WRAP);
      for (CountT k = 0; k < config.ntaps; ++k) {
        sum += history[k] * fixed_coeff[k];
      }
      return sum; // += assignments apply acc_w wrapping after each MAC.
    } else {
      long double sum{};
      for (CountT k = 0; k < config.ntaps; ++k) {
        sum += history[k] * static_cast<long double>(config.taps[k]);
      }
      return sum;
    }
  }

  SrrcConfig config;
  std::string inst_name;
  std::deque<StoreT> history;
  std::vector<sc_dt::sc_fix> fixed_coeff;
  CountT input_count_state{0};
  CountT output_count_state{0};
  Trace last_trace{};
};

template <typename E>
class PulseShapingSrrcModel : public SrrcReference<E, false> {
  using Base = SrrcReference<E, false>;

public:
  using Base::Base;
  static bool run_testbench(Context<E> &ctx);

  static std::unique_ptr<PulseShapingSrrcModel> create(Context<E> &, std::string_view name) {
    return std::make_unique<PulseShapingSrrcModel>(name);
  }
};

template <typename E>
class PulseShapingSrrcFixedModel : public SrrcReference<E, true> {
  using Base = SrrcReference<E, true>;

public:
  using Base::Base;
  static bool run_testbench(Context<E> &ctx);

  static std::unique_ptr<PulseShapingSrrcFixedModel> create(Context<E> &, std::string_view name) {
    return std::make_unique<PulseShapingSrrcFixedModel>(name);
  }
};

} // namespace adptsysc
