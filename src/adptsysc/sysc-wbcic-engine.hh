#pragma once

#include <adptsysc/arch.hh>
#include <adptsysc/object.hh>
#include <systemc>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace adptsysc {

template <typename E>
struct Context;

enum class WbCicRounding { truncate_floor, nearest_even, nearest_away };

// Hogenauer/Lyons register-pruning plan for a CONVENTIONAL N-stage CIC
// decimator, not the complete compensated and sharpened Fig. 3(b) network.
// Each stage entry is referenced to the same unpruned full-width binary point.
struct CicPruningPlan {
  std::size_t stages = 0;
  std::size_t deci_factor = 0;
  std::size_t diff_delay = 0;

  unsigned input_width = 0;
  unsigned output_width = 0;
  unsigned full_width = 0;
  unsigned final_truncation = 0;

  // Cumulative number of LSBs removed relative to full_width.
  std::vector<unsigned> discarded_lsb;

  // Register width at each pruning point.
  std::vector<unsigned> stage_width;

  // F_j = sqrt(sum_n h_j[n]^2).
  std::vector<double> error_gain;
};

// Non-template arithmetic utilities have out-of-line implementations in engine.cc.
namespace wbcic_detail {
enum class TapSelection { required, matching };

// Engine sweeps skip absent directions; direction-specific tests require their entry.
std::optional<json> load_tap_config(const std::string &path, bool interpolate,
                                    TapSelection selection = TapSelection::required);

double get_epsilon(int b);
double get_scale(int b, std::size_t m, std::size_t k);
sc_dt::sc_fxval quantize_format(sc_dt::sc_fxval value, unsigned width, int integer_bits, WbCicRounding rounding);
std::vector<double> convolve(const std::vector<double> &a, const std::vector<double> &b);
std::vector<double> compute_fig3b_fir_taps(std::size_t m, std::size_t k, int b);

// Implements the static register-pruning calculation in Lyons' CIC_Word_Truncation.m
// (Hogenauer 1981). The result is an ANALYSIS PLAN for an ordinary CIC only;
// it must NOT be mapped directly onto Fig. 3(b)'s shared/upper/post branches.
// By default, never truncate input samples before integrator 1 (Lyons 2022 note).
CicPruningPlan compute_cic_static_pruning_plan(std::size_t stages, std::size_t deci_factor, std::size_t diff_delay,
                                               unsigned input_width, unsigned output_width,
                                               bool preserve_input_precision = true);

// Both rate converters use the same compensation coefficients and prototype delay.
template <typename E, typename Number>
struct WbCicCoeffs {
  static Number epsilon() {
    return static_cast<Number>(get_epsilon(E::b));
  }

  static Number a() {
    return -(Number(4) / epsilon() + Number(2));
  }

  static Number b() {
    return -epsilon() / Number(4);
  }

  static Number scale() {
    return static_cast<Number>(get_scale(E::b, E::m, E::k));
  }

  static constexpr std::size_t tau() {
    return E::k * (E::m - 1) / 2 + E::m;
  }

  static constexpr std::size_t group_delay() {
    return 2 * tau() + E::k / 2;
  }
};

// The same JSON tap schema is accepted by every WBCIC model. Topology models validate the
// coefficients against M/K/b; FIR references may replace their coefficients before stepping.
template <typename E, typename T>
json tap_hyperparams(std::string_view type, bool interpolate, const std::vector<T> &taps) {
  return {{"otype", std::string(type)},
          {"direction", interpolate ? "1:M" : "M:1"},
          {"m", E::m},
          {"k", E::k},
          {"b", E::b},
          {"taps", taps}};
}

template <typename E>
std::vector<double> parse_tap_hyperparams(const json &params, bool interpolate) {
  if (!params.is_object())
    throw std::invalid_argument("WBCIC hyperparameters must be a JSON object");
  if ((params.contains("m") && params.at("m").get<std::size_t>() != E::m) ||
      (params.contains("k") && params.at("k").get<std::size_t>() != E::k) ||
      (params.contains("b") && params.at("b").get<int>() != E::b) ||
      (params.contains("direction") && params.at("direction").get<std::string>() != (interpolate ? "1:M" : "M:1"))) {
    throw std::invalid_argument("WBCIC tap JSON does not match the selected architecture/direction");
  }
  auto expected = compute_fig3b_fir_taps(E::m, E::k, E::b);
  if (interpolate)
    for (auto &tap : expected)
      tap *= -static_cast<double>(E::m);
  if (!params.contains("taps"))
    return expected;
  const auto taps = params.at("taps").get<std::vector<double>>();
  if (taps.size() != expected.size() || !std::all_of(taps.begin(), taps.end(), [](double tap) {
        return std::isfinite(tap);
      })) {
    throw std::invalid_argument("WBCIC tap JSON has a wrong length or non-finite coefficient");
  }
  return taps;
}

template <typename E>
void validate_topology_taps(const json &params, bool interpolate) {
  const auto taps = parse_tap_hyperparams<E>(params, interpolate);
  const auto expected = parse_tap_hyperparams<E>(json::object(), interpolate);
  for (std::size_t i = 0; i < taps.size(); ++i) {
    if (std::abs(taps[i] - expected[i]) > 1e-11 * std::max(1.0, std::abs(expected[i]))) {
      throw std::invalid_argument("WBCIC topology coefficients are fixed by M/K/b; "
                                  "use a FIR reference for custom taps");
    }
  }
}
} // namespace wbcic_detail

// Numerical diagnostics for the Fig. 3(b) decimator.
// One trace row per accepted high-rate input sample.
// Low-rate nodes are valid only when output_valid is true.
struct WbCicDeciTrace {
  std::size_t input_index{0};
  std::size_t output_index{0};
  bool input_valid{false};
  bool output_valid{false};
  double input{0};
  double shared_integrator{0};
  double upper_high_delay{0};
  double upper_integrator{0};
  double upper_comb{0};
  double upper_comp{0};
  double upper_scale{0};
  double lower_delay{0};
  double lower_times_two{0};
  double sum{0};
  double post_comb{0};
  double post_comp{0};
  double output{0};
};

// Pure C++ stateful DSP primitives. These contain no sc_module, sc_time, or TLM protocol.
// Arithmetic uses the caller's T. Floating types are mathematical references, not bit-accurate RTL.
template <typename T, std::size_t Stages>
class CicIntegrator {
public:
  static_assert(Stages > 0, "Integrator must have at least one stage");

  void reset() {
    states.fill(T{});
  }

  T step(T sample) {
    for (auto &state : states) {
      state += sample;
      sample = state;
    }
    return sample;
  }

private:
  std::array<T, Stages> states{};
};

template <typename T, std::size_t Stages>
class CicComb {
public:
  static_assert(Stages > 0, "Comb must have at least one stage");

  void reset() {
    histories.fill(T{});
  }

  T step(T sample) {
    for (auto &history : histories) {
      const T previous = history;
      history = sample;
      sample -= previous;
    }
    return sample;
  }

private:
  std::array<T, Stages> histories{};
};

template <typename T>
class CicCompensator {
public:
  explicit CicCompensator(T a) : a(a) {}

  void reset() {
    delay1 = T{};
    delay2 = T{};
  }

  // Unscaled polynomial 1 + A*z^-1 + z^-2; Scale S is a separate block.
  T step(T sample) {
    const T output = sample + a * delay1 + delay2;
    delay2 = delay1;
    delay1 = sample;
    return output;
  }

private:
  T a{};
  T delay1{};
  T delay2{};
};

template <typename T, std::size_t Length>
class SampleDelay {
public:
  void reset() {
    states.fill(T{});
    position = 0;
  }

  T step(T sample) {
    if constexpr (Length == 0) {
      return sample;
    } else {
      const T delayed = states[position];
      states[position] = sample;
      position = (position + 1) % Length;
      return delayed;
    }
  }

private:
  std::array<T, Length> states{};
  std::size_t position{0};
};

template <typename T>
struct CicGain {
  T factor{1};

  void reset() {}

  T step(T sample) const {
    return factor * sample;
  }
};

// Input-domain indexing is shared by the mathematical, fixed-point and FIR references.
template <typename T>
struct WbCicDeciStep {
  bool output_valid{false};
  T output{};
  std::size_t input_index{0};
  std::size_t output_index{0};
};

template <typename T, std::size_t M>
struct WbCicInterpBlock {
  bool input_accepted{false};
  std::size_t input_index{0};
  std::size_t output_index_begin{0};
  std::array<T, M> outputs{};
};

struct WbCicInterpLowTrace {
  std::size_t input_index{0};
  bool input_valid{false};
  double input{0};
  double shared_comb{0};
  double shared_comp{0};
  double shared_scale{0};
  double upper_comb{0};
  double upper_comp{0};
  double upper_scale{0};
  double lower_delay{0};
  double lower_times_two{0};
};

struct WbCicInterpPhaseTrace {
  std::size_t output_index{0};
  std::size_t phase{0};
  double upper_insert{0};
  double lower_insert{0};
  double upper_integrator{0};
  double upper_delay{0};
  double branch_sum{0};
  double shared_integrator{0};
  double output{0};
};

template <std::size_t M>
struct WbCicInterpTrace {
  WbCicInterpLowTrace low{};
  std::array<WbCicInterpPhaseTrace, M> phases{};
};

// Common fixed-point policy: each direction names its own stage widths and cumulative LSB pruning.
template <typename E>
struct WbCicQuantBase {
  bool enabled{false};
  bool quantize_input{true};
  bool quantize_output{false};
  unsigned output_word_bits{static_cast<unsigned>(E::input_word_bits)};
  unsigned output_integer_bits{static_cast<unsigned>(E::input_integer_bits)};
  unsigned register_bits{0};
  WbCicRounding rounding{WbCicRounding::truncate_floor};

  unsigned get_effective_width(unsigned bits) const {
    if (bits != 0) {
      return bits;
    }
    if (register_bits != 0) {
      return register_bits;
    }
    return E::planning_register_bits;
  }

  void validate_base() const {
    if (output_word_bits < 2 || output_word_bits > 256 || output_integer_bits == 0 ||
        output_integer_bits > output_word_bits)
      throw std::invalid_argument("Invalid WBCIC output Q format");
    if (!enabled)
      return;
    if (!is_pow2(E::m) || E::scale_shift < 0 || E::input_frac_bits < 0) {
      throw std::invalid_argument("Invalid fixed WBCIC scale or fractional precision");
    }
    check(0, 0);
  }

  void check(unsigned bits, unsigned prune) const {
    const unsigned width = get_effective_width(bits);
    const unsigned fraction = E::input_frac_bits + 2 * E::scale_shift;
    if (width < 2 || width > 256 || width <= fraction || prune > fraction || prune > width - 2) {
      throw std::invalid_argument("WBCIC stage width or LSB pruning exceeds the Q-format budget");
    }
  }
};

template <typename E>
struct WbCicQuantConfig : WbCicQuantBase<E> {
  static constexpr std::size_t K = E::k;
  std::array<unsigned, K> shared_integrator_bits{};
  std::array<unsigned, K> upper_integrator_bits{};
  std::array<unsigned, K> upper_comb_bits{};
  std::array<unsigned, K> post_comb_bits{};
  std::array<unsigned, K> shared_integrator_prune{};
  std::array<unsigned, K> upper_integrator_prune{};
  std::array<unsigned, K> upper_comb_prune{};
  std::array<unsigned, K> post_comb_prune{};
  unsigned upper_delay_bits{0};
  unsigned lower_delay_bits{0};
  unsigned upper_comp_bits{0};
  unsigned post_comp_bits{0};
  unsigned upper_scale_bits{0};
  unsigned sum_bits{0};
  unsigned output_scale_bits{0};
  unsigned upper_comp_prune{0};
  unsigned post_comp_prune{0};
  unsigned upper_scale_prune{0};
  unsigned sum_prune{0};
  unsigned output_scale_prune{0};

  void validate() const {
    this->validate_base();
    if (!this->enabled)
      return;
    for (std::size_t i = 0; i < K; ++i) {
      this->check(shared_integrator_bits[i], shared_integrator_prune[i]);
      this->check(upper_integrator_bits[i], upper_integrator_prune[i]);
      this->check(upper_comb_bits[i], upper_comb_prune[i]);
      this->check(post_comb_bits[i], post_comb_prune[i]);
    }
    this->check(upper_delay_bits, 0);
    this->check(lower_delay_bits, 0);
    this->check(upper_comp_bits, upper_comp_prune);
    this->check(post_comp_bits, post_comp_prune);
    this->check(upper_scale_bits, upper_scale_prune);
    this->check(sum_bits, sum_prune);
    this->check(output_scale_bits, output_scale_prune);
  }
};

template <typename E>
struct WbCicInterpQuantConfig : WbCicQuantBase<E> {
  static constexpr std::size_t K = E::k;
  std::array<unsigned, K> shared_comb_bits{};
  std::array<unsigned, K> upper_comb_bits{};
  std::array<unsigned, K> upper_integrator_bits{};
  std::array<unsigned, K> shared_integrator_bits{};
  std::array<unsigned, K> shared_comb_prune{};
  std::array<unsigned, K> upper_comb_prune{};
  std::array<unsigned, K> upper_integrator_prune{};
  std::array<unsigned, K> shared_integrator_prune{};
  unsigned shared_comp_bits{0};
  unsigned shared_scale_bits{0};
  unsigned upper_comp_bits{0};
  unsigned upper_scale_bits{0};
  unsigned lower_delay_bits{0};
  unsigned upper_delay_bits{0};
  unsigned branch_sum_bits{0};
  unsigned output_scale_bits{0};
  unsigned shared_comp_prune{0};
  unsigned shared_scale_prune{0};
  unsigned upper_comp_prune{0};
  unsigned upper_scale_prune{0};
  unsigned branch_sum_prune{0};
  unsigned output_scale_prune{0};

  void validate() const {
    this->validate_base();
    if (!this->enabled)
      return;
    for (std::size_t i = 0; i < K; ++i) {
      this->check(shared_comb_bits[i], shared_comb_prune[i]);
      this->check(upper_comb_bits[i], upper_comb_prune[i]);
      this->check(upper_integrator_bits[i], upper_integrator_prune[i]);
      this->check(shared_integrator_bits[i], shared_integrator_prune[i]);
    }
    this->check(shared_comp_bits, shared_comp_prune);
    this->check(shared_scale_bits, shared_scale_prune);
    this->check(upper_comp_bits, upper_comp_prune);
    this->check(upper_scale_bits, upper_scale_prune);
    this->check(lower_delay_bits, 0);
    this->check(upper_delay_bits, 0);
    this->check(branch_sum_bits, branch_sum_prune);
    this->check(output_scale_bits, output_scale_prune);
  }
};

// The same multirate graph runs with floating arithmetic or sc_fxval state boundaries.
// Direction remains explicit in step_down/step_up; only the state operations are shared.
template <typename E, bool Up, bool Fixed>
class WbCicTopology : public ObjectWithMutableHyperparams {
public:
  using Eval_T = typename E::Eval_T;
  using AccumT = std::conditional_t<Up, long double, double>;
  using Value = std::conditional_t<Fixed, sc_dt::sc_fxval, AccumT>;
  using CountT = std::size_t;
  using QuantConfig = std::conditional_t<Up, WbCicInterpQuantConfig<E>, WbCicQuantConfig<E>>;
  using StepResult = std::conditional_t<Up, WbCicInterpBlock<Eval_T, E::m>, WbCicDeciStep<Eval_T>>;
  using Trace = std::conditional_t<Up, WbCicInterpTrace<E::m>, WbCicDeciTrace>;
  static constexpr CountT M = E::m;
  static constexpr CountT K = E::k;
  static constexpr CountT sharp_k = K / 2;
  static_assert(M > 1 && K > 0 && K % 2 == 0 && std::is_floating_point_v<Eval_T>);

  WbCicTopology() {
    reset();
  }

  json get_hyperparams() const override {
    const char *name;
    if constexpr (Up) {
      name = Fixed ? "WbCicInterpFixedEngine" : "WbCicInterpMathEngine";
    } else {
      name = Fixed ? "WbCicDeciFixedEngine" : "WbCicDeciMathEngine";
    }
    return wbcic_detail::tap_hyperparams<E>(name, Up, wbcic_detail::parse_tap_hyperparams<E>(json::object(), Up));
  }

  void update_hyperparams(const json &params) override {
    if (input_count_state)
      throw std::logic_error("Reset WBCIC before changing hyperparameters");
    wbcic_detail::validate_topology_taps<E>(params, Up);
    reset();
  }

  static AccumT get_epsilon() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::epsilon();
  }

  static AccumT get_compensator_a() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::a();
  }

  static AccumT get_compensator_b() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::b();
  }

  static AccumT get_scale() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::scale();
  }

  static constexpr CountT get_tau() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::tau();
  }

  static constexpr CountT get_group_delay() {
    return wbcic_detail::WbCicCoeffs<E, AccumT>::group_delay();
  }

  static constexpr CountT get_fir_dc_gain() {
    return M;
  }

  void set_quant_config(const QuantConfig &config) {
    if (input_count_state)
      throw std::logic_error("Reset fixed engine before retuning");
    QuantConfig next = config;
    next.enabled = true;
    next.validate();
    cfg_state = next;
    reset();
  }

  const QuantConfig &get_quant_config() const {
    return cfg_state;
  }

  CountT get_input_count() const {
    return input_count_state;
  }

  CountT get_output_count() const {
    return output_count_state;
  }

  CountT get_decimation_phase() const {
    return phase_state;
  }

  const Trace &get_last_trace() const {
    return last_trace;
  }

  void reset() {
    for (auto *state : {&first_state, &second_state, &third_state, &fourth_state}) {
      state->fill(Value(0));
    }
    high_delay.fill(Value(0));
    lower_delay.fill(Value(0));
    first_comp = {};
    second_comp = {};
    high_pos = 0;
    lower_pos = 0;
    phase_state = 0;
    input_count_state = 0;
    output_count_state = 0;
    last_trace = {};
  }

  StepResult step(Eval_T sample, bool sample_fire = true) {
    if (!sample_fire) {
      last_trace = {};
      return {};
    }
    require_arg(std::isfinite(static_cast<double>(sample)), "non-finite WBCIC input");
    const Value input = [&] {
      if constexpr (Fixed) {
        const Value value(static_cast<double>(sample));
        return cfg_state.quantize_input ? quantize_input(value) : value;
      } else {
        return Value(sample);
      }
    }();
    if constexpr (Up)
      return step_up(input);
    else
      return step_down(input);
  }

private:
  struct CompHistory {
    Value delay1{0};
    Value delay2{0};
  };

  QuantConfig cfg_state{};
  // Down: shared I, upper I, upper C, post C. Up: shared C, upper C, upper I, shared I.
  std::array<Value, K> first_state;
  std::array<Value, K> second_state;
  std::array<Value, K> third_state;
  std::array<Value, K> fourth_state;
  std::array<Value, sharp_k> high_delay;
  std::array<Value, sharp_k + 1> lower_delay;
  CompHistory first_comp{};
  CompHistory second_comp{};
  CountT high_pos{0};
  CountT lower_pos{0};
  CountT phase_state{0};
  CountT input_count_state{0};
  CountT output_count_state{0};
  Trace last_trace{};

  static double number(const Value &value) {
    if constexpr (Fixed)
      return value.to_double();
    else
      return static_cast<double>(value);
  }

  Value quantize_format(Value value, unsigned width, int integer_bits) const {
    if constexpr (Fixed)
      return wbcic_detail::quantize_format(value, width, integer_bits, cfg_state.rounding);
    else
      return value;
  }

  Value quantize(Value value, unsigned bits, unsigned prune = 0) const {
    if constexpr (Fixed) {
      const unsigned width = cfg_state.get_effective_width(bits);
      return quantize_format(value, width - prune, static_cast<int>(width) - E::internal_frac_bits);
    } else {
      return value;
    }
  }

  Value quantize_input(Value value) const {
    return quantize_format(value, E::input_word_bits, E::input_integer_bits);
  }

  Value integrators(std::array<Value, K> &state, Value sample, const std::array<unsigned, K> &bits,
                    const std::array<unsigned, K> &prune) const {
    for (CountT i = 0; i < K; ++i) {
      state[i] = quantize(Value(state[i] + sample), bits[i], prune[i]);
      sample = state[i];
    }
    return sample;
  }

  Value combs(std::array<Value, K> &state, Value sample, const std::array<unsigned, K> &bits,
              const std::array<unsigned, K> &prune) const {
    for (CountT i = 0; i < K; ++i) {
      const Value previous = state[i];
      state[i] = quantize(sample, bits[i], prune[i]);
      sample = quantize(Value(sample - previous), bits[i], prune[i]);
    }
    return sample;
  }

  template <std::size_t N>
  Value delay(std::array<Value, N> &state, CountT &pos, Value sample, unsigned bits) const {
    const Value previous = state[pos];
    state[pos] = quantize(sample, bits);
    pos = (pos + 1) % N;
    return previous;
  }

  Value compensator(CompHistory &state, Value sample, unsigned bits, unsigned prune) const {
    const Value a(static_cast<double>(wbcic_detail::WbCicCoeffs<E, double>::a()));
    const Value result = quantize(Value(sample + a * state.delay1 + state.delay2), bits, prune);
    state.delay2 = state.delay1;
    state.delay1 = quantize(sample, bits, prune);
    return result;
  }

  Value scale(Value value, unsigned bits, unsigned prune) const {
    if constexpr (Fixed)
      return quantize(Value(-(value >> E::scale_shift)), bits, prune);
    else
      return Value(get_scale() * value);
  }

  Value output_scale(Value value, unsigned bits, unsigned prune) const {
    if constexpr (Fixed) {
      Value result = quantize(Value(-Value(static_cast<unsigned long long>(M)) * value), bits, prune);
      if (cfg_state.quantize_output) {
        result = quantize_format(result, cfg_state.output_word_bits, cfg_state.output_integer_bits);
      }
      return result;
    } else {
      return Value(-static_cast<Value>(M) * value);
    }
  }

  StepResult step_down(Value input) {
    const CountT n = input_count_state++;
    const Value shared =
        integrators(first_state, input, cfg_state.shared_integrator_bits, cfg_state.shared_integrator_prune);
    const Value delayed = delay(high_delay, high_pos, shared, cfg_state.upper_delay_bits);
    const Value high =
        integrators(second_state, delayed, cfg_state.upper_integrator_bits, cfg_state.upper_integrator_prune);
    last_trace = {};
    last_trace.input_valid = true;
    last_trace.input_index = n;
    last_trace.output_index = output_count_state;
    last_trace.input = number(input);
    last_trace.shared_integrator = number(shared);
    last_trace.upper_high_delay = number(delayed);
    last_trace.upper_integrator = number(high);
    const bool fire = phase_state == 0;
    phase_state = (phase_state + 1) % M;
    if (!fire)
      return {};

    const Value comb = combs(third_state, high, cfg_state.upper_comb_bits, cfg_state.upper_comb_prune);
    const Value comp = compensator(first_comp, comb, cfg_state.upper_comp_bits, cfg_state.upper_comp_prune);
    const Value upper = scale(comp, cfg_state.upper_scale_bits, cfg_state.upper_scale_prune);
    const Value low_delayed = delay(lower_delay, lower_pos, shared, cfg_state.lower_delay_bits);
    const Value lower = Value(Value(2) * low_delayed);
    const Value sum = quantize(Value(upper - lower), cfg_state.sum_bits, cfg_state.sum_prune);
    const Value post_comb = combs(fourth_state, sum, cfg_state.post_comb_bits, cfg_state.post_comb_prune);
    const Value post_comp = compensator(second_comp, post_comb, cfg_state.post_comp_bits, cfg_state.post_comp_prune);
    Value output = scale(post_comp, cfg_state.output_scale_bits, cfg_state.output_scale_prune);
    if constexpr (Fixed) {
      if (cfg_state.quantize_output) {
        output = quantize_format(output, cfg_state.output_word_bits, cfg_state.output_integer_bits);
      }
    }
    last_trace.output_valid = true;
    last_trace.upper_comb = number(comb);
    last_trace.upper_comp = number(comp);
    last_trace.upper_scale = number(upper);
    last_trace.lower_delay = number(low_delayed);
    last_trace.lower_times_two = number(lower);
    last_trace.sum = number(sum);
    last_trace.post_comb = number(post_comb);
    last_trace.post_comp = number(post_comp);
    last_trace.output = number(output);
    return {true, static_cast<Eval_T>(number(output)), n, output_count_state++};
  }

  StepResult step_up(Value input) {
    const CountT n = input_count_state++;
    const CountT first_output = output_count_state;
    const Value comb = combs(first_state, input, cfg_state.shared_comb_bits, cfg_state.shared_comb_prune);
    const Value comp = compensator(first_comp, comb, cfg_state.shared_comp_bits, cfg_state.shared_comp_prune);
    const Value shared = scale(comp, cfg_state.shared_scale_bits, cfg_state.shared_scale_prune);
    const Value upper_comb = combs(second_state, shared, cfg_state.upper_comb_bits, cfg_state.upper_comb_prune);
    const Value upper_comp =
        compensator(second_comp, upper_comb, cfg_state.upper_comp_bits, cfg_state.upper_comp_prune);
    const Value upper = scale(upper_comp, cfg_state.upper_scale_bits, cfg_state.upper_scale_prune);
    const Value low_delayed = delay(lower_delay, lower_pos, shared, cfg_state.lower_delay_bits);
    const Value lower = Value(Value(2) * low_delayed);
    last_trace = {};
    last_trace.low = {n,
                      true,
                      number(input),
                      number(comb),
                      number(comp),
                      number(shared),
                      number(upper_comb),
                      number(upper_comp),
                      number(upper),
                      number(low_delayed),
                      number(lower)};
    StepResult result;
    result.input_accepted = true;
    result.input_index = n;
    result.output_index_begin = first_output;
    for (CountT phase = 0; phase < M; ++phase) {
      const Value upper_insert = phase == 0 ? upper : Value(0);
      const Value lower_insert = phase == 0 ? lower : Value(0);
      const Value high =
          integrators(third_state, upper_insert, cfg_state.upper_integrator_bits, cfg_state.upper_integrator_prune);
      const Value delayed = delay(high_delay, high_pos, high, cfg_state.upper_delay_bits);
      const Value sum = quantize(Value(delayed - lower_insert), cfg_state.branch_sum_bits, cfg_state.branch_sum_prune);
      const Value shared_high =
          integrators(fourth_state, sum, cfg_state.shared_integrator_bits, cfg_state.shared_integrator_prune);
      const Value output = output_scale(shared_high, cfg_state.output_scale_bits, cfg_state.output_scale_prune);
      result.outputs[phase] = static_cast<Eval_T>(number(output));
      last_trace.phases[phase] = {first_output + phase, phase,           number(upper_insert), number(lower_insert),
                                  number(high),         number(delayed), number(sum),          number(shared_high),
                                  number(output)};
    }
    output_count_state += M;
    return result;
  }
};

template <typename E>
using WbCicDeciMathEngine = WbCicTopology<E, false, false>;
template <typename E>
using WbCicDeciFixedEngine = WbCicTopology<E, false, true>;
template <typename E>
using WbCicInterpMathEngine = WbCicTopology<E, true, false>;
template <typename E>
using WbCicInterpFixedEngine = WbCicTopology<E, true, true>;

// One FIR reference covers direct decimation convolution and interpolation polyphase convolution.
template <typename E, bool Up>
class WbCicFirRef : public ObjectWithMutableHyperparams {
public:
  using Eval_T = typename E::Eval_T;
  using AccumT = std::conditional_t<Up, long double, double>;
  using CountT = std::size_t;
  using StepResult = std::conditional_t<Up, WbCicInterpBlock<Eval_T, E::m>, WbCicDeciStep<Eval_T>>;
  static constexpr CountT M = E::m, K = E::k, sharp_k = K / 2;
  static constexpr CountT tau = K * (M - 1) / 2 + M;

  WbCicFirRef() {
    const auto taps = wbcic_detail::parse_tap_hyperparams<E>(json::object(), Up);
    taps_state.assign(taps.begin(), taps.end());
    reset();
  }

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>(Up ? "WbCicInterpFirRef" : "WbCicDeciFirRef", Up, taps_state);
  }

  void update_hyperparams(const json &params) override {
    if (input_count_state)
      throw std::logic_error("Reset FIR reference before loading taps");
    const auto taps = wbcic_detail::parse_tap_hyperparams<E>(params, Up);
    taps_state.assign(taps.begin(), taps.end());
    reset();
  }

  void reset() {
    history.assign(Up ? (taps_state.size() + M - 1) / M : taps_state.size(), AccumT{});
    input_count_state = 0;
    output_count_state = 0;
    phase_state = 0;
  }

  StepResult step(Eval_T sample, bool sample_fire = true) {
    if (!sample_fire)
      return {};
    if (!std::isfinite(static_cast<double>(sample)))
      throw std::invalid_argument("non-finite WBCIC FIR input");
    const CountT n = input_count_state++;
    history.push_front(static_cast<AccumT>(sample));
    history.pop_back();
    if constexpr (Up) {
      StepResult result;
      result.input_accepted = true;
      result.input_index = n;
      result.output_index_begin = output_count_state;
      for (CountT phase = 0; phase < M; ++phase) {
        AccumT sum{};
        for (CountT q = 0; q < history.size(); ++q) {
          const CountT tap = q * M + phase;
          if (tap < taps_state.size())
            sum += taps_state[tap] * history[q];
        }
        result.outputs[phase] = static_cast<Eval_T>(sum);
      }
      output_count_state += M;
      return result;
    } else {
      const bool fire = phase_state == 0;
      phase_state = (phase_state + 1) % M;
      if (!fire)
        return {};
      AccumT sum{};
      for (CountT i = 0; i < taps_state.size(); ++i)
        sum += taps_state[i] * history[i];
      return {true, static_cast<Eval_T>(sum), n, output_count_state++};
    }
  }

  const std::vector<AccumT> &get_taps() const {
    return taps_state;
  }

  CountT get_input_count() const {
    return input_count_state;
  }

  CountT get_output_count() const {
    return output_count_state;
  }

private:
  std::vector<AccumT> taps_state;
  std::deque<AccumT> history;
  CountT input_count_state{0};
  CountT output_count_state{0};
  CountT phase_state{0};
};

template <typename E>
using WbCicDeciFirRef = WbCicFirRef<E, false>;
template <typename E>
using WbCicInterpFirRef = WbCicFirRef<E, true>;

// Public architecture wrappers preserve the existing names and testbench entry points.
template <typename E, bool Up>
class WbCicEngineBase : public ObjectWithMutableHyperparams {
public:
  using Eval_T = typename E::Eval_T;
  using CountT = std::size_t;
  using AccumT = typename WbCicTopology<E, Up, false>::AccumT;
  using StepResult = typename WbCicTopology<E, Up, false>::StepResult;
  using Trace = typename WbCicTopology<E, Up, false>::Trace;
  using QuantConfig = typename WbCicTopology<E, Up, true>::QuantConfig;

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>(Up ? "WbCicInterpEngine" : "WbCicDeciEngine", Up,
                                            wbcic_detail::parse_tap_hyperparams<E>(json::object(), Up));
  }

  void update_hyperparams(const json &params) override {
    if (get_input_count())
      throw std::logic_error("Reset WBCIC before changing hyperparameters");
    math_engine.update_hyperparams(params);
    fx_engine.update_hyperparams(params);
    reset();
  }

  const std::string &get_name() const {
    return inst_name;
  }

  static AccumT get_epsilon() {
    return WbCicTopology<E, Up, false>::get_epsilon();
  }

  static AccumT get_compensator_a() {
    return WbCicTopology<E, Up, false>::get_compensator_a();
  }

  static AccumT get_compensator_b() {
    return WbCicTopology<E, Up, false>::get_compensator_b();
  }

  static AccumT get_scale() {
    return WbCicTopology<E, Up, false>::get_scale();
  }

  static constexpr CountT get_tau() {
    return WbCicTopology<E, Up, false>::get_tau();
  }

  static constexpr CountT get_group_delay() {
    return WbCicTopology<E, Up, false>::get_group_delay();
  }

  void reset() {
    math_engine.reset();
    fx_engine.reset();
  }

  void set_quant_config(const QuantConfig &config) {
    if (get_input_count())
      throw std::logic_error("Reset WBCIC before retuning");
    config.validate();
    if (config.enabled)
      fx_engine.set_quant_config(config);
    cfg_state = config;
    reset();
  }

  const QuantConfig &get_quant_config() const {
    return cfg_state;
  }

  StepResult step(Eval_T sample, bool fire = true) {
    return cfg_state.enabled ? fx_engine.step(sample, fire) : math_engine.step(sample, fire);
  }

  CountT get_input_count() const {
    return cfg_state.enabled ? fx_engine.get_input_count() : math_engine.get_input_count();
  }

  CountT get_output_count() const {
    return cfg_state.enabled ? fx_engine.get_output_count() : math_engine.get_output_count();
  }

  CountT get_decimation_phase() const {
    return cfg_state.enabled ? fx_engine.get_decimation_phase() : math_engine.get_decimation_phase();
  }

  const Trace &get_last_trace() const {
    return cfg_state.enabled ? fx_engine.get_last_trace() : math_engine.get_last_trace();
  }

protected:
  explicit WbCicEngineBase(std::string_view name = E::name) : inst_name(name) {}

  std::string inst_name;
  QuantConfig cfg_state{};
  WbCicTopology<E, Up, false> math_engine{};
  WbCicTopology<E, Up, true> fx_engine{};
};

template <typename E>
class WbCicDeciEngine : public WbCicEngineBase<E, false> {
public:
  using Base = WbCicEngineBase<E, false>;
  WbCicDeciEngine() = default;

  explicit WbCicDeciEngine(std::string_view name) : Base(name) {}

  static bool run_testbench(Context<E> &ctx);
  static std::unique_ptr<WbCicDeciEngine<E>> create(Context<E> &ctx, std::string_view name);
};

template <typename E>
class WbCicInterpEngine : public WbCicEngineBase<E, true> {
public:
  using Base = WbCicEngineBase<E, true>;
  WbCicInterpEngine() = default;

  explicit WbCicInterpEngine(std::string_view name) : Base(name) {}

  static bool run_testbench(Context<E> &ctx);
  static std::unique_ptr<WbCicInterpEngine<E>> create(Context<E> &ctx, std::string_view name);
};

} // namespace adptsysc
