#pragma once

#include <adptsysc/sysc-wbcic-engine.hh>

#include <systemc>
#include <tlm>
#include <tlm_utils/simple_initiator_socket.h>
#include <tlm_utils/simple_target_socket.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace adptsysc {

template <typename E>
struct Context;

// One accepted sample. The index belongs to the rate domain at this socket.
// TLM transports this object synchronously; no module retains the payload pointer.
struct WbCicTlmSample {
  double value{0};
  std::size_t index{0};
};

namespace wbcic_tlm_detail {

inline WbCicTlmSample &sample(tlm::tlm_generic_payload &trans) {
  if (trans.get_command() != tlm::TLM_WRITE_COMMAND || trans.get_address() != 0 || trans.get_byte_enable_ptr() ||
      !trans.get_data_ptr() || trans.get_data_length() != sizeof(WbCicTlmSample) ||
      trans.get_streaming_width() < sizeof(WbCicTlmSample)) {
    trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
    throw std::invalid_argument("invalid WBCIC sample transaction");
  }
  return *reinterpret_cast<WbCicTlmSample *>(trans.get_data_ptr());
}

template <typename Socket>
void send(Socket &socket, WbCicTlmSample sample, sc_core::sc_time &delay) {
  tlm::tlm_generic_payload trans;
  trans.set_command(tlm::TLM_WRITE_COMMAND);
  trans.set_address(0);
  trans.set_data_ptr(reinterpret_cast<unsigned char *>(&sample));
  trans.set_data_length(sizeof(sample));
  trans.set_streaming_width(sizeof(sample));
  trans.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
  socket->b_transport(trans, delay);
  if (trans.get_response_status() != tlm::TLM_OK_RESPONSE) {
    throw std::runtime_error("WBCIC downstream transaction failed");
  }
}

} // namespace wbcic_tlm_detail

// Stateful arithmetic nodes are independent modules with real TLM sockets.
// Core is one of the same arithmetic primitives used by the math engine.
template <typename Core>
class WbCicTlmStage : public sc_core::sc_module {
public:
  tlm_utils::simple_target_socket<WbCicTlmStage> input{"input"};
  tlm_utils::simple_initiator_socket<WbCicTlmStage> output{"output"};

  WbCicTlmStage(sc_core::sc_module_name name, Core operation = Core{})
      : sc_core::sc_module(name), operation(std::move(operation)) {
    input.register_b_transport(this, &WbCicTlmStage::b_transport);
    reset();
  }

  void reset() {
    operation.reset();
  }

private:
  Core operation;

  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    auto packet = wbcic_tlm_detail::sample(trans);
    packet.value = operation.step(packet.value);
    wbcic_tlm_detail::send(output, packet, delay);
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

class WbCicTlmFork : public sc_core::sc_module {
public:
  tlm_utils::simple_target_socket<WbCicTlmFork> input{"input"};
  tlm_utils::simple_initiator_socket<WbCicTlmFork> upper{"upper"};
  tlm_utils::simple_initiator_socket<WbCicTlmFork> lower{"lower"};

  explicit WbCicTlmFork(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    input.register_b_transport(this, &WbCicTlmFork::b_transport);
  }

private:
  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    const auto packet = wbcic_tlm_detail::sample(trans);
    auto upper_delay = delay;
    auto lower_delay = delay;
    wbcic_tlm_detail::send(upper, packet, upper_delay);
    wbcic_tlm_detail::send(lower, packet, lower_delay);
    delay = upper_delay > lower_delay ? upper_delay : lower_delay;
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

template <std::size_t M>
class WbCicTlmDownsample : public sc_core::sc_module {
public:
  tlm_utils::simple_target_socket<WbCicTlmDownsample> input{"input"};
  tlm_utils::simple_initiator_socket<WbCicTlmDownsample> output{"output"};

  explicit WbCicTlmDownsample(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    input.register_b_transport(this, &WbCicTlmDownsample::b_transport);
  }

  void reset() {
    phase = 0;
    output_index = 0;
  }

private:
  std::size_t phase{0};
  std::size_t output_index{0};

  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    auto packet = wbcic_tlm_detail::sample(trans);
    if (phase == 0) {
      packet.index = output_index++;
      wbcic_tlm_detail::send(output, packet, delay);
    }
    phase = (phase + 1) % M;
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

template <std::size_t M>
class WbCicTlmUpsample : public sc_core::sc_module {
public:
  tlm_utils::simple_target_socket<WbCicTlmUpsample> input{"input"};
  tlm_utils::simple_initiator_socket<WbCicTlmUpsample> output{"output"};

  explicit WbCicTlmUpsample(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    input.register_b_transport(this, &WbCicTlmUpsample::b_transport);
  }

  void reset() {}

private:
  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    const auto packet = wbcic_tlm_detail::sample(trans);
    for (std::size_t phase = 0; phase < M; ++phase) {
      wbcic_tlm_detail::send(output, {phase == 0 ? packet.value : 0.0, packet.index * M + phase}, delay);
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

// A fork sends the upper branch first. This join stores either arrival rather
// than waiting inside b_transport for its partner (which would deadlock).
class WbCicTlmJoin : public sc_core::sc_module {
public:
  tlm_utils::simple_target_socket<WbCicTlmJoin> upper{"upper"};
  tlm_utils::simple_target_socket<WbCicTlmJoin> lower{"lower"};
  tlm_utils::simple_initiator_socket<WbCicTlmJoin> output{"output"};

  explicit WbCicTlmJoin(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    upper.register_b_transport(this, &WbCicTlmJoin::upper_transport);
    lower.register_b_transport(this, &WbCicTlmJoin::lower_transport);
  }

  void reset() {
    upper_pending.clear();
    lower_pending.clear();
    next_index = 0;
  }

private:
  std::unordered_map<std::size_t, double> upper_pending;
  std::unordered_map<std::size_t, double> lower_pending;
  std::size_t next_index{0};

  void receive(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay, bool is_upper) {
    const auto packet = wbcic_tlm_detail::sample(trans);
    auto &pending = is_upper ? upper_pending : lower_pending;
    if (packet.index < next_index || !pending.emplace(packet.index, packet.value).second) {
      throw std::logic_error("duplicate or out-of-order WBCIC branch sample");
    }
    while (upper_pending.contains(next_index) && lower_pending.contains(next_index)) {
      const double value = upper_pending.at(next_index) - lower_pending.at(next_index);
      upper_pending.erase(next_index);
      lower_pending.erase(next_index);
      wbcic_tlm_detail::send(output, {value, next_index}, delay);
      ++next_index;
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  void upper_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    receive(trans, delay, true);
  }

  void lower_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    receive(trans, delay, false);
  }
};

template <typename E>
class WbCicDecimatorTLM : public sc_core::sc_module, public ObjectWithMutableHyperparams {
  using Integrator = CicIntegrator<double, E::k>;
  using Comb = CicComb<double, E::k>;
  using Comp = CicCompensator<double>;
  using HighDelay = SampleDelay<double, E::k / 2>;
  using LowDelay = SampleDelay<double, E::k / 2 + 1>;
  using Gain = CicGain<double>;

public:
  tlm_utils::simple_target_socket<WbCicDecimatorTLM> input{"input"};

  explicit WbCicDecimatorTLM(sc_core::sc_module_name name)
      : sc_core::sc_module(name), upper_comp("upper_comp", Comp(coeff_a())), upper_scale("upper_scale", Gain{scale()}),
        lower_x2("lower_x2", Gain{2.0}), post_comp("post_comp", Comp(coeff_a())),
        post_scale("post_scale", Gain{scale()}) {
    static_assert(E::m > 1 && E::k > 0 && E::k % 2 == 0);
    input.register_b_transport(this, &WbCicDecimatorTLM::b_transport);
    dispatch.bind(shared_integrator.input);
    shared_integrator.output.bind(fork.input);
    fork.upper.bind(upper_delay.input);
    upper_delay.output.bind(upper_integrator.input);
    upper_integrator.output.bind(upper_down.input);
    upper_down.output.bind(upper_comb.input);
    upper_comb.output.bind(upper_comp.input);
    upper_comp.output.bind(upper_scale.input);
    upper_scale.output.bind(join.upper);
    fork.lower.bind(lower_down.input);
    lower_down.output.bind(lower_delay.input);
    lower_delay.output.bind(lower_x2.input);
    lower_x2.output.bind(join.lower);
    join.output.bind(post_comb.input);
    post_comb.output.bind(post_comp.input);
    post_comp.output.bind(post_scale.input);
  }

  auto &get_output_socket() {
    return post_scale.output;
  }

  static bool run_testbench(Context<E> &ctx);

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>("WbCicDecimatorTLM", false,
                                            wbcic_detail::parse_tap_hyperparams<E>(json::object(), false));
  }

  void update_hyperparams(const json &params) override {
    if (accepted)
      throw std::logic_error("Reset WBCIC TLM before changing hyperparameters");
    wbcic_detail::validate_topology_taps<E>(params, false);
    reset();
  }

  void reset() {
    accepted = 0;
    shared_integrator.reset();
    upper_delay.reset();
    upper_integrator.reset();
    upper_down.reset();
    upper_comb.reset();
    upper_comp.reset();
    upper_scale.reset();
    lower_down.reset();
    lower_delay.reset();
    lower_x2.reset();
    join.reset();
    post_comb.reset();
    post_comp.reset();
    post_scale.reset();
  }

private:
  static double coeff_a() {
    return wbcic_detail::WbCicCoeffs<E, double>::a();
  }

  static double scale() {
    return wbcic_detail::WbCicCoeffs<E, double>::scale();
  }

  tlm_utils::simple_initiator_socket<WbCicDecimatorTLM> dispatch{"dispatch"};
  WbCicTlmStage<Integrator> shared_integrator{"shared_integrator"};
  WbCicTlmFork fork{"fork"};
  WbCicTlmStage<HighDelay> upper_delay{"upper_delay"};
  WbCicTlmStage<Integrator> upper_integrator{"upper_integrator"};
  WbCicTlmDownsample<E::m> upper_down{"upper_down"};
  WbCicTlmStage<Comb> upper_comb{"upper_comb"};
  WbCicTlmStage<Comp> upper_comp;
  WbCicTlmStage<Gain> upper_scale;
  WbCicTlmDownsample<E::m> lower_down{"lower_down"};
  WbCicTlmStage<LowDelay> lower_delay{"lower_delay"};
  WbCicTlmStage<Gain> lower_x2;
  WbCicTlmJoin join{"join"};
  WbCicTlmStage<Comb> post_comb{"post_comb"};
  WbCicTlmStage<Comp> post_comp;
  WbCicTlmStage<Gain> post_scale;
  std::size_t accepted{0};

  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    auto packet = wbcic_tlm_detail::sample(trans);
    if (!std::isfinite(packet.value))
      throw std::invalid_argument("non-finite WBCIC input");
    packet.index = accepted++;
    wbcic_tlm_detail::send(dispatch, packet, delay);
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

template <typename E>
class WbCicInterpolatorTLM : public sc_core::sc_module, public ObjectWithMutableHyperparams {
  using Integrator = CicIntegrator<double, E::k>;
  using Comb = CicComb<double, E::k>;
  using Comp = CicCompensator<double>;
  using HighDelay = SampleDelay<double, E::k / 2>;
  using LowDelay = SampleDelay<double, E::k / 2 + 1>;
  using Gain = CicGain<double>;

public:
  tlm_utils::simple_target_socket<WbCicInterpolatorTLM> input{"input"};

  explicit WbCicInterpolatorTLM(sc_core::sc_module_name name)
      : sc_core::sc_module(name), shared_comp("shared_comp", Comp(coeff_a())),
        shared_scale("shared_scale", Gain{scale()}), upper_comp("upper_comp", Comp(coeff_a())),
        upper_scale("upper_scale", Gain{scale()}), lower_x2("lower_x2", Gain{2.0}),
        output_gain("output_gain", Gain{-static_cast<double>(E::m)}) {
    static_assert(E::m > 1 && E::k > 0 && E::k % 2 == 0);
    input.register_b_transport(this, &WbCicInterpolatorTLM::b_transport);
    dispatch.bind(shared_comb.input);
    shared_comb.output.bind(shared_comp.input);
    shared_comp.output.bind(shared_scale.input);
    shared_scale.output.bind(fork.input);
    fork.upper.bind(upper_comb.input);
    upper_comb.output.bind(upper_comp.input);
    upper_comp.output.bind(upper_scale.input);
    upper_scale.output.bind(upper_up.input);
    upper_up.output.bind(upper_integrator.input);
    upper_integrator.output.bind(upper_delay.input);
    upper_delay.output.bind(join.upper);
    fork.lower.bind(lower_delay.input);
    lower_delay.output.bind(lower_x2.input);
    lower_x2.output.bind(lower_up.input);
    lower_up.output.bind(join.lower);
    join.output.bind(shared_integrator.input);
    shared_integrator.output.bind(output_gain.input);
  }

  auto &get_output_socket() {
    return output_gain.output;
  }

  static bool run_testbench(Context<E> &ctx);

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>("WbCicInterpolatorTLM", true,
                                            wbcic_detail::parse_tap_hyperparams<E>(json::object(), true));
  }

  void update_hyperparams(const json &params) override {
    if (accepted)
      throw std::logic_error("Reset WBCIC TLM before changing hyperparameters");
    wbcic_detail::validate_topology_taps<E>(params, true);
    reset();
  }

  void reset() {
    accepted = 0;
    shared_comb.reset();
    shared_comp.reset();
    shared_scale.reset();
    upper_comb.reset();
    upper_comp.reset();
    upper_scale.reset();
    upper_up.reset();
    upper_integrator.reset();
    upper_delay.reset();
    lower_delay.reset();
    lower_x2.reset();
    lower_up.reset();
    join.reset();
    shared_integrator.reset();
    output_gain.reset();
  }

private:
  static double coeff_a() {
    return wbcic_detail::WbCicCoeffs<E, double>::a();
  }

  static double scale() {
    return wbcic_detail::WbCicCoeffs<E, double>::scale();
  }

  tlm_utils::simple_initiator_socket<WbCicInterpolatorTLM> dispatch{"dispatch"};
  WbCicTlmStage<Comb> shared_comb{"shared_comb"};
  WbCicTlmStage<Comp> shared_comp;
  WbCicTlmStage<Gain> shared_scale;
  WbCicTlmFork fork{"fork"};
  WbCicTlmStage<Comb> upper_comb{"upper_comb"};
  WbCicTlmStage<Comp> upper_comp;
  WbCicTlmStage<Gain> upper_scale;
  WbCicTlmUpsample<E::m> upper_up{"upper_up"};
  WbCicTlmStage<Integrator> upper_integrator{"upper_integrator"};
  WbCicTlmStage<HighDelay> upper_delay{"upper_delay"};
  WbCicTlmStage<LowDelay> lower_delay{"lower_delay"};
  WbCicTlmStage<Gain> lower_x2;
  WbCicTlmUpsample<E::m> lower_up{"lower_up"};
  WbCicTlmJoin join{"join"};
  WbCicTlmStage<Integrator> shared_integrator{"shared_integrator"};
  WbCicTlmStage<Gain> output_gain;
  std::size_t accepted{0};

  void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay) {
    auto packet = wbcic_tlm_detail::sample(trans);
    if (!std::isfinite(packet.value))
      throw std::invalid_argument("non-finite WBCIC input");
    packet.index = accepted++;
    // Send through the first stage's target socket; keep top-level ingress independent.
    wbcic_tlm_detail::send(dispatch, packet, delay);
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }
};

} // namespace adptsysc