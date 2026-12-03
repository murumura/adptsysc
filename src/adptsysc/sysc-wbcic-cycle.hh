#pragma once

#include <adptsysc/sysc-wbcic-engine.hh>

#include <systemc>

#include <cstddef>
#include <utility>

namespace adptsysc {

template <typename E>
struct Context;

// One module per arithmetic state bank. A bank computes its next state on an
// accepted clock edge; it adds no hidden pipeline cycle between CIC stages.
template <typename Core>
class WbCicCycleStage : public sc_core::sc_module {
public:
  WbCicCycleStage(sc_core::sc_module_name name, Core operation = Core{})
      : sc_core::sc_module(name), operation(std::move(operation)) {
    reset();
  }

  void reset() {
    operation.reset();
  }

  double step(double sample) {
    return operation.step(sample);
  }

private:
  Core operation;
};

template <std::size_t M>
class WbCicCycleDownsample : public sc_core::sc_module {
public:
  explicit WbCicCycleDownsample(sc_core::sc_module_name name) : sc_core::sc_module(name) {}

  void reset() {
    phase = 0;
  }

  bool accept() {
    const bool selected = phase == 0;
    phase = (phase + 1) % M;
    return selected;
  }

  std::size_t get_phase() const {
    return phase;
  }

private:
  std::size_t phase{0};
};

template <std::size_t M>
class WbCicCycleUpsample : public sc_core::sc_module {
public:
  explicit WbCicCycleUpsample(sc_core::sc_module_name name) : sc_core::sc_module(name) {}

  void reset() {
    phase = 0;
    active = false;
  }

  bool can_accept() const {
    return !active;
  }

  void begin() {
    active = true;
    phase = 0;
  }

  double inject(double sample) const {
    return phase == 0 ? sample : 0.0;
  }

  void advance() {
    phase = (phase + 1) % M;
    if (phase == 0)
      active = false;
  }

  std::size_t get_phase() const {
    return phase;
  }

private:
  std::size_t phase{0};
  bool active{false};
};

// Shared ready/valid interface. The arithmetic below is floating point so
// this is a cycle-accurate control model, not a bit-accurate fixed-point RTL.
template <typename E>
class WbCicDecimatorCycle : public sc_core::sc_module, public ObjectWithMutableHyperparams {
  using Integrator = CicIntegrator<double, E::k>;
  using Comb = CicComb<double, E::k>;
  using Comp = CicCompensator<double>;
  using HighDelay = SampleDelay<double, E::k / 2>;
  using LowDelay = SampleDelay<double, E::k / 2 + 1>;
  using Gain = CicGain<double>;

public:
  sc_core::sc_in<bool> clk{"clk"};
  sc_core::sc_in<bool> reset{"reset"};
  sc_core::sc_in<bool> in_valid{"in_valid"};
  sc_core::sc_out<bool> in_ready{"in_ready"};
  sc_core::sc_in<double> in_data{"in_data"};
  sc_core::sc_out<bool> out_valid{"out_valid"};
  sc_core::sc_in<bool> out_ready{"out_ready"};
  sc_core::sc_out<double> out_data{"out_data"};
  sc_core::sc_out<unsigned> phase_out{"phase_out"};

  explicit WbCicDecimatorCycle(sc_core::sc_module_name name)
      : sc_core::sc_module(name), upper_comp("upper_comp", Comp(coeff_a())), upper_scale("upper_scale", Gain{scale()}),
        lower_x2("lower_x2", Gain{2.0}), post_comp("post_comp", Comp(coeff_a())),
        post_scale("post_scale", Gain{scale()}) {
    static_assert(E::m > 1 && E::k > 0 && E::k % 2 == 0);
    SC_CTHREAD(run, clk.pos());
    async_reset_signal_is(reset, true);
    SC_METHOD(drive_ready);
    sensitive << reset << out_valid << out_ready;
  }

  static bool run_testbench(Context<E> &ctx);

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>("WbCicDecimatorCycle", false,
                                            wbcic_detail::parse_tap_hyperparams<E>(json::object(), false));
  }

  void update_hyperparams(const json &params) override {
    if (accepted_input_count)
      throw std::logic_error("Reset WBCIC cycle before changing hyperparameters");
    wbcic_detail::validate_topology_taps<E>(params, false);
    reset_state();
  }

private:
  static double coeff_a() {
    return wbcic_detail::WbCicCoeffs<E, double>::a();
  }

  static double scale() {
    return wbcic_detail::WbCicCoeffs<E, double>::scale();
  }

  WbCicCycleStage<Integrator> shared_integrator{"shared_integrator"};
  WbCicCycleStage<HighDelay> upper_delay{"upper_delay"};
  WbCicCycleStage<Integrator> upper_integrator{"upper_integrator"};
  WbCicCycleDownsample<E::m> sampler{"sampler"};
  WbCicCycleStage<Comb> upper_comb{"upper_comb"};
  WbCicCycleStage<Comp> upper_comp;
  WbCicCycleStage<Gain> upper_scale;
  WbCicCycleStage<LowDelay> lower_delay{"lower_delay"};
  WbCicCycleStage<Gain> lower_x2;
  WbCicCycleStage<Comb> post_comb{"post_comb"};
  WbCicCycleStage<Comp> post_comp;
  WbCicCycleStage<Gain> post_scale;
  std::size_t accepted_input_count{0};

  void drive_ready() {
    in_ready.write(!reset.read() && (!out_valid.read() || out_ready.read()));
  }

  void reset_state() {
    accepted_input_count = 0;
    shared_integrator.reset();
    upper_delay.reset();
    upper_integrator.reset();
    sampler.reset();
    upper_comb.reset();
    upper_comp.reset();
    upper_scale.reset();
    lower_delay.reset();
    lower_x2.reset();
    post_comb.reset();
    post_comp.reset();
    post_scale.reset();
  }

  void run() {
    reset_state();
    out_valid.write(false);
    out_data.write(0.0);
    phase_out.write(0);
    wait();

    while (true) {
      // A full output register backpressures the entire high-rate datapath.
      if (!out_valid.read() || out_ready.read()) {
        out_valid.write(false);
        if (in_valid.read()) {
          ++accepted_input_count;
          const double shared = shared_integrator.step(in_data.read());
          const double high = upper_integrator.step(upper_delay.step(shared));
          const unsigned phase = static_cast<unsigned>(sampler.get_phase());
          const bool low_fire = sampler.accept();
          phase_out.write(phase);
          if (low_fire) {
            const double upper = upper_scale.step(upper_comp.step(upper_comb.step(high)));
            const double lower = lower_x2.step(lower_delay.step(shared));
            const double result = post_scale.step(post_comp.step(post_comb.step(upper - lower)));
            out_data.write(result);
            out_valid.write(true);
          }
        }
      }
      wait();
    }
  }
};

template <typename E>
class WbCicInterpolatorCycle : public sc_core::sc_module, public ObjectWithMutableHyperparams {
  using Integrator = CicIntegrator<double, E::k>;
  using Comb = CicComb<double, E::k>;
  using Comp = CicCompensator<double>;
  using HighDelay = SampleDelay<double, E::k / 2>;
  using LowDelay = SampleDelay<double, E::k / 2 + 1>;
  using Gain = CicGain<double>;

public:
  sc_core::sc_in<bool> clk{"clk"};
  sc_core::sc_in<bool> reset{"reset"};
  sc_core::sc_in<bool> in_valid{"in_valid"};
  sc_core::sc_out<bool> in_ready{"in_ready"};
  sc_core::sc_in<double> in_data{"in_data"};
  sc_core::sc_out<bool> out_valid{"out_valid"};
  sc_core::sc_in<bool> out_ready{"out_ready"};
  sc_core::sc_out<double> out_data{"out_data"};
  sc_core::sc_out<unsigned> phase_out{"phase_out"};

  explicit WbCicInterpolatorCycle(sc_core::sc_module_name name)
      : sc_core::sc_module(name), shared_comp("shared_comp", Comp(coeff_a())),
        shared_scale("shared_scale", Gain{scale()}), upper_comp("upper_comp", Comp(coeff_a())),
        upper_scale("upper_scale", Gain{scale()}), lower_x2("lower_x2", Gain{2.0}),
        output_gain("output_gain", Gain{-static_cast<double>(E::m)}) {
    static_assert(E::m > 1 && E::k > 0 && E::k % 2 == 0);
    SC_CTHREAD(run, clk.pos());
    async_reset_signal_is(reset, true);
    SC_METHOD(drive_ready);
    sensitive << reset << out_valid << out_ready << input_slot;
  }

  static bool run_testbench(Context<E> &ctx);

  json get_hyperparams() const override {
    return wbcic_detail::tap_hyperparams<E>("WbCicInterpolatorCycle", true,
                                            wbcic_detail::parse_tap_hyperparams<E>(json::object(), true));
  }

  void update_hyperparams(const json &params) override {
    if (accepted_input_count)
      throw std::logic_error("Reset WBCIC cycle before changing hyperparameters");
    wbcic_detail::validate_topology_taps<E>(params, true);
    reset_state();
  }

private:
  static double coeff_a() {
    return wbcic_detail::WbCicCoeffs<E, double>::a();
  }

  static double scale() {
    return wbcic_detail::WbCicCoeffs<E, double>::scale();
  }

  WbCicCycleStage<Comb> shared_comb{"shared_comb"};
  WbCicCycleStage<Comp> shared_comp;
  WbCicCycleStage<Gain> shared_scale;
  WbCicCycleStage<Comb> upper_comb{"upper_comb"};
  WbCicCycleStage<Comp> upper_comp;
  WbCicCycleStage<Gain> upper_scale;
  WbCicCycleStage<LowDelay> lower_delay{"lower_delay"};
  WbCicCycleStage<Gain> lower_x2;
  WbCicCycleUpsample<E::m> scheduler{"scheduler"};
  WbCicCycleStage<Integrator> upper_integrator{"upper_integrator"};
  WbCicCycleStage<HighDelay> upper_delay{"upper_delay"};
  WbCicCycleStage<Integrator> shared_integrator{"shared_integrator"};
  WbCicCycleStage<Gain> output_gain;
  sc_core::sc_signal<bool> input_slot{"input_slot"};
  double upper_token{0.0};
  double lower_token{0.0};
  std::size_t accepted_input_count{0};

  void drive_ready() {
    in_ready.write(!reset.read() && input_slot.read() && (!out_valid.read() || out_ready.read()));
  }

  void reset_state() {
    accepted_input_count = 0;
    shared_comb.reset();
    shared_comp.reset();
    shared_scale.reset();
    upper_comb.reset();
    upper_comp.reset();
    upper_scale.reset();
    lower_delay.reset();
    lower_x2.reset();
    scheduler.reset();
    upper_integrator.reset();
    upper_delay.reset();
    shared_integrator.reset();
    output_gain.reset();
    upper_token = lower_token = 0.0;
  }

  void run() {
    reset_state();
    out_valid.write(false);
    out_data.write(0.0);
    phase_out.write(0);
    input_slot.write(true);
    wait();

    while (true) {
      if (!out_valid.read() || out_ready.read()) {
        out_valid.write(false);
        if (scheduler.can_accept() && in_valid.read()) {
          ++accepted_input_count;
          const double shared = shared_scale.step(shared_comp.step(shared_comb.step(in_data.read())));
          upper_token = upper_scale.step(upper_comp.step(upper_comb.step(shared)));
          lower_token = lower_x2.step(lower_delay.step(shared));
          scheduler.begin();
        }
        if (!scheduler.can_accept()) {
          const unsigned phase = static_cast<unsigned>(scheduler.get_phase());
          const double high = upper_delay.step(upper_integrator.step(scheduler.inject(upper_token)));
          const double low = scheduler.inject(lower_token);
          const double result = output_gain.step(shared_integrator.step(high - low));
          out_data.write(result);
          out_valid.write(true);
          phase_out.write(phase);
          scheduler.advance();
        }
        input_slot.write(scheduler.can_accept());
      }
      wait();
    }
  }
};

} // namespace adptsysc
