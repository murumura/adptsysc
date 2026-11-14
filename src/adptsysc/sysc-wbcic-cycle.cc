#include <adptsysc/config.hh>
#include <adptsysc/sysc-wbcic-cycle.hh>
#include <adptsysc/sysc-wbcic-test-utils.hh>

#include <deque>
#include <filesystem>
#include <string>
#include <type_traits>

namespace adptsysc {
namespace fs = std::filesystem;
namespace {

template <typename E, bool Interpolate>
class WbCicCycleBench : public sc_core::sc_module {
  using Dut = std::conditional_t<Interpolate, WbCicInterpolatorCycle<E>, WbCicDecimatorCycle<E>>;
  using Model = std::conditional_t<Interpolate, WbCicInterpMathEngine<E>, WbCicDeciMathEngine<E>>;

public:
  sc_core::sc_clock clk{"clk", sc_core::sc_time(10, sc_core::SC_NS)};
  sc_core::sc_signal<bool> reset{"reset"};
  sc_core::sc_signal<bool> in_valid{"in_valid"};
  sc_core::sc_signal<bool> in_ready{"in_ready"};
  sc_core::sc_signal<double> in_data{"in_data"};
  sc_core::sc_signal<bool> out_valid{"out_valid"};
  sc_core::sc_signal<bool> out_ready{"out_ready"};
  sc_core::sc_signal<double> out_data{"out_data"};
  sc_core::sc_signal<unsigned> phase{"phase"};
  Dut dut{"dut"};
  bool passed{false};
  std::string error;

  WbCicCycleBench(sc_core::sc_module_name name, Context<E>& ctx)
      : sc_core::sc_module(name), ctx(ctx) {
    dut.clk(clk);
    dut.reset(reset);
    dut.in_valid(in_valid);
    dut.in_ready(in_ready);
    dut.in_data(in_data);
    dut.out_valid(out_valid);
    dut.out_ready(out_ready);
    dut.out_data(out_data);
    dut.phase_out(phase);
    SC_THREAD(run);
  }

  void configure(const json& params) {
    dut.update_hyperparams(params);
    reference.update_hyperparams(params);
  }

  void trace(sc_core::sc_trace_file* waveform) {
    sc_core::sc_trace(waveform, clk, "clk");
    sc_core::sc_trace(waveform, reset, "reset");
    sc_core::sc_trace(waveform, in_valid, "in_valid");
    sc_core::sc_trace(waveform, in_ready, "in_ready");
    sc_core::sc_trace(waveform, in_data, "in_data");
    sc_core::sc_trace(waveform, out_valid, "out_valid");
    sc_core::sc_trace(waveform, out_ready, "out_ready");
    sc_core::sc_trace(waveform, out_data, "out_data");
    sc_core::sc_trace(waveform, phase, "phase");
  }

private:
  Context<E>& ctx;
  Model reference;

  void run_case(const std::string& mode) {
    reset.write(true);
    in_valid.write(false);
    out_ready.write(false);
    reference.reset();
    wait(clk.negedge_event());
    wait(clk.negedge_event());
    reset.write(false);
    std::deque<double> pending;
    std::deque<unsigned> pending_phases;
    std::vector<double> expected, observed;
    const auto input = wbcic_detail::get_samples(mode, Interpolate ? 32 : 256);
    std::size_t sent = 0;
    bool offered = false;
    bool held_valid = false;
    double held_data = 0.0;
    unsigned held_phase = 0;
    const std::size_t max_cycles = Interpolate ? 4096 : 2048;

    for (std::size_t cycle = 0; cycle < max_cycles; ++cycle) {
      wait(clk.negedge_event());
      if (!offered && sent < input.size() && cycle % 29 != 11)
        offered = true;
      in_valid.write(offered);

      if (offered)
        in_data.write(input[sent]);

      out_ready.write(cycle % 31 != 7 && cycle % 31 != 8);
      wait(clk.posedge_event());
      // Observe the exact edge on which the DUT accepts data. Reading after a
      // single delta at negedge can see stale in_ready when out_ready changes.
      if (held_valid && (!out_valid.read() || out_data.read() != held_data || phase.read() != held_phase)) {
        throw std::runtime_error("WBCIC cycle changed a stalled output");
      }
      const bool accepted = in_valid.read() && in_ready.read();
      if (accepted) {
        if constexpr (Interpolate) {
          const auto result = reference.step(static_cast<typename E::Eval_T>(input[sent]));
          for (std::size_t output_phase = 0; output_phase < E::m; ++output_phase) {
            const double value = static_cast<double>(result.outputs[output_phase]);
            pending.push_back(value);
            pending_phases.push_back(static_cast<unsigned>(output_phase));
            expected.push_back(value);
          }
        } else {
          const auto result = reference.step(static_cast<typename E::Eval_T>(input[sent]));
          if (result.output_valid) {
            pending.push_back(static_cast<double>(result.output));
            pending_phases.push_back(0);
            expected.push_back(static_cast<double>(result.output));
          }
        }
        ++sent;
        offered = false;
      }
      // DUT signal writes on this edge become visible in the next delta cycle.
      if (out_valid.read() && out_ready.read()) {
        if (pending.empty()) throw std::runtime_error("unexpected WBCIC cycle output");
        if (phase.read() != pending_phases.front()) throw std::runtime_error("WBCIC cycle output phase mismatch");
        const double value = out_data.read();
        wbcic_detail::close_enough(value, pending.front(), mode + " output " +
                                                               std::to_string(observed.size()));
        observed.push_back(value);
        pending.pop_front();
        pending_phases.pop_front();
      }
      held_valid = out_valid.read() && !out_ready.read();
      if (held_valid) {
        held_data = out_data.read();
        held_phase = phase.read();
      }
      if (sent == input.size() && pending.empty() && observed.size() == expected.size()) break;
    }
    if (sent != input.size() || !pending.empty() || observed.size() != expected.size()) {
      throw std::runtime_error("WBCIC cycle stream failed to drain: " + mode);
    }
    const auto root = ctx.arg.output.empty() ? fs::path("wbcic_testvectors") : fs::path(ctx.arg.output);
    wbcic_detail::export_case(ctx, root, std::string(Interpolate ? "interpolate_" : "decimate_") + mode,
                                   Interpolate ? "WbCicInterpolatorCycle" : "WbCicDecimatorCycle",
                                   observed, expected);
    Out(ctx) << "[WBCIC-CYCLE] PASS " << (Interpolate ? "1:M " : "M:1 ") << mode
             << " inputs=" << sent << " outputs=" << observed.size() << "\n";
  }

  void run() {
    try {
      for (const auto* mode : {"impulse", "constant", "random"}) run_case(mode);
      passed = true;
    } catch (const std::exception& ex) {
      error = ex.what();
    }
    sc_core::sc_stop();
  }
};

template <typename E, bool Interpolate>
bool run_cycle_testbench(Context<E>& ctx) {
  try {
    if (ctx.arg.fixedpoint_eval) 
      throw std::invalid_argument("WBCIC cycle arithmetic is floating point");
    WbCicCycleBench<E, Interpolate> bench("wbcic_cycle_bench", ctx);
    const auto params = wbcic_detail::load_tap_hyperparams(ctx, Interpolate);
    bench.configure(params ? *params : bench.dut.get_hyperparams());
    const auto root = ctx.arg.output.empty() ? fs::path("wbcic_testvectors") : fs::path(ctx.arg.output);
    wbcic_detail::export_fir_taps(ctx, root, Interpolate);
    sc_core::sc_trace_file* waveform = nullptr;
    if (ctx.arg.waveform) {
      const auto directory = ctx.arg.output.empty() ? fs::path("wbcic_testvectors") : fs::path(ctx.arg.output);
      fs::create_directories(directory);
      waveform = sc_core::sc_create_vcd_trace_file((directory / (Interpolate ? "WbCicInterpolatorCycle"
                                                                   : "WbCicDecimatorCycle")).string().c_str());
      bench.trace(waveform);
    }
    sc_core::sc_start();
    if (waveform) sc_core::sc_close_vcd_trace_file(waveform);
    if (!bench.passed) throw std::runtime_error(bench.error);
    return true;
  } catch (const std::exception& ex) {
    Out(ctx) << "[WBCIC-CYCLE] FAIL: " << ex.what() << "\n";
    return false;
  }
}

}  // namespace

template <typename E>
bool WbCicDecimatorCycle<E>::run_testbench(Context<E>& ctx) {
  return run_cycle_testbench<E, false>(ctx);
}

template <typename E>
bool WbCicInterpolatorCycle<E>::run_testbench(Context<E>& ctx) {
  return run_cycle_testbench<E, true>(ctx);
}

#ifdef ADPT_ENABLE_WBCIC_CYCLE
template class WbCicDecimatorCycle<ADPT_TARGET>;
#endif
#ifdef ADPT_ENABLE_WBCIC_INTERP_CYCLE
template class WbCicInterpolatorCycle<ADPT_TARGET>;
#endif

}  // namespace adptsysc
