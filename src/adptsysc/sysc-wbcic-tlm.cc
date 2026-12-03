#include <adptsysc/config.hh>
#include <adptsysc/sysc-wbcic-tlm.hh>
#include <adptsysc/sysc-wbcic-test-utils.hh>

#include <deque>
#include <filesystem>
#include <string>
#include <type_traits>

namespace adptsysc {
namespace fs = std::filesystem;

namespace {

template <typename E, bool Interpolate>
class WbCicTlmBench : public sc_core::sc_module {
  using Dut = std::conditional_t<Interpolate, WbCicInterpolatorTLM<E>, WbCicDecimatorTLM<E>>;
  using Model = std::conditional_t<Interpolate, WbCicInterpMathEngine<E>, WbCicDeciMathEngine<E>>;

public:
  tlm_utils::simple_initiator_socket<WbCicTlmBench> source{"source"};
  tlm_utils::simple_target_socket<WbCicTlmBench> sink{"sink"};
  Dut dut{"dut"};
  bool passed{false};
  std::string error;

  WbCicTlmBench(sc_core::sc_module_name name, Context<E> &ctx) : sc_core::sc_module(name), ctx(ctx) {
    source.bind(dut.input);
    dut.get_output_socket().bind(sink);
    sink.register_b_transport(this, &WbCicTlmBench::receive);
    SC_THREAD(run);
  }

  void configure(const json &params) {
    dut.update_hyperparams(params);
    reference.update_hyperparams(params);
  }

private:
  Context<E> &ctx;
  Model reference;
  std::vector<double> observed;

  void receive(tlm::tlm_generic_payload &trans, sc_core::sc_time &) {
    const auto packet = wbcic_tlm_detail::sample(trans);
    if (packet.index != observed.size())
      throw std::runtime_error("WBCIC TLM output index mismatch");
    observed.push_back(packet.value);
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  void run_case(const std::string &mode) {
    dut.reset();
    reference.reset();
    observed.clear();
    std::vector<double> expected;
    const auto input = wbcic_detail::get_samples(mode, Interpolate ? 32 : 256);
    for (std::size_t n = 0; n < input.size(); ++n) {
      if constexpr (Interpolate) {
        const auto result = reference.step(static_cast<typename E::Eval_T>(input[n]));
        for (const auto value : result.outputs)
          expected.push_back(static_cast<double>(value));
      } else {
        const auto result = reference.step(static_cast<typename E::Eval_T>(input[n]));
        if (result.output_valid)
          expected.push_back(static_cast<double>(result.output));
      }
      sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
      wbcic_tlm_detail::send(source, {input[n], n}, delay);
      if (observed.size() != expected.size()) {
        throw std::runtime_error("WBCIC TLM output count mismatch at input " + std::to_string(n));
      }
      if (n % 23 == 4)
        wait(sc_core::sc_time(1, sc_core::SC_NS));
    }
    for (std::size_t n = 0; n < expected.size(); ++n) {
      wbcic_detail::close_enough(observed[n], expected[n], mode + " output " + std::to_string(n));
    }
    const auto root = ctx.arg.output.empty() ? fs::path("wbcic_testvectors") : fs::path(ctx.arg.output);
    wbcic_detail::export_case(ctx, root, std::string(Interpolate ? "interpolate_" : "decimate_") + mode,
                              Interpolate ? "WbCicInterpolatorTLM" : "WbCicDecimatorTLM", observed, expected);
    Out(ctx) << "[WBCIC-TLM] PASS " << (Interpolate ? "1:M " : "M:1 ") << mode << " outputs=" << observed.size()
             << "\n";
  }

  void run() {
    try {
      for (const auto *mode : {"impulse", "constant", "random"})
        run_case(mode);
      passed = true;
    } catch (const std::exception &ex) {
      error = ex.what();
    }
    sc_core::sc_stop();
  }
};

template <typename E, bool Interpolate>
bool run_tlm_testbench(Context<E> &ctx) {
  try {
    if (ctx.arg.fixedpoint_eval)
      throw std::invalid_argument("WBCIC TLM is a floating-point timing model");
    WbCicTlmBench<E, Interpolate> bench("wbcic_tlm_bench", ctx);
    const auto params = wbcic_detail::load_tap_hyperparams(ctx, Interpolate);
    bench.configure(params ? *params : bench.dut.get_hyperparams());
    const auto root = ctx.arg.output.empty() ? fs::path("wbcic_testvectors") : fs::path(ctx.arg.output);
    wbcic_detail::export_fir_taps(ctx, root, Interpolate);
    sc_core::sc_start();
    if (!bench.passed)
      throw std::runtime_error(bench.error);
    return true;
  } catch (const std::exception &ex) {
    Out(ctx) << "[WBCIC-TLM] FAIL: " << ex.what() << "\n";
    return false;
  }
}

} // namespace

template <typename E>
bool WbCicDecimatorTLM<E>::run_testbench(Context<E> &ctx) {
  return run_tlm_testbench<E, false>(ctx);
}

template <typename E>
bool WbCicInterpolatorTLM<E>::run_testbench(Context<E> &ctx) {
  return run_tlm_testbench<E, true>(ctx);
}

#ifdef ADPT_ENABLE_WBCIC_TLM
template class WbCicDecimatorTLM<ADPT_TARGET>;
#endif
#ifdef ADPT_ENABLE_WBCIC_INTERP_TLM
template class WbCicInterpolatorTLM<ADPT_TARGET>;
#endif

} // namespace adptsysc
