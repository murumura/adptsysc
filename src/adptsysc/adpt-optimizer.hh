#pragma once

#include <adptsysc/object.hh>

#if __has_include(<adptsysc/design-lib.hh>)
#include <adptsysc/design-lib.hh>
#endif

#include <adptsysc/adpt-fdaf.hh>
#include <adptsysc/adpt-lattice.hh>
#include <adptsysc/adpt-lms.hh>
#include <adptsysc/adpt-projection.hh>
#include <adptsysc/adpt-rls.hh>
#include <adptsysc/adpt-sliding-dct.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
using SMPNLMSOptimizer = SMNLMSOptimizer<SampleT, CoeffT, WorkT>;

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
using SMAffineProjectionOptimizer = SMAPAOptimizer<SampleT, CoeffT, WorkT>;

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
std::unique_ptr<AdaptiveOptimizer<SampleT, CoeffT, WorkT>> make_optimizer(const json &params) {
  const std::string type = to_lower(params.value("otype", "lms"));

  if (type == "lms" || type == "leaky_lms") {
    json config = params;
    if (type == "leaky_lms" && !config.contains("leakage")) {
      config["leakage"] = 0.99;
    }
    return std::make_unique<LMSOptimizer<SampleT, CoeffT, WorkT>>(config);
  }
  if (type == "nlms") {
    return std::make_unique<NLMSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "apa" || type == "affineprojection" || type == "affine_projection") {
    return std::make_unique<APAOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "sm_puap" || type == "smpuap" || type == "sm_partial_update_affine_projection") {
    return std::make_unique<SMPUAPOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "sm_nlms" || type == "smpnlms") {
    return std::make_unique<SMNLMSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "sm_apa" || type == "smap" || type == "sm_affine_projection") {
    return std::make_unique<SMAPAOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "sm_bnlms" || type == "smbnlms") {
    return std::make_unique<SMBNLMSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "signerror" || type == "sign_error") {
    return std::make_unique<SignErrorOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "signdata" || type == "sign_data") {
    return std::make_unique<SignDataOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "signsign" || type == "sign_sign") {
    return std::make_unique<SignSignOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "dualsign" || type == "dual_sign") {
    return std::make_unique<DualSignOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "powerof2" || type == "power_of_two_error") {
    return std::make_unique<PowerOfTwoErrorOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "quantized_lms") {
    return std::make_unique<QuantizedLMSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "lms_newton") {
    return std::make_unique<LMSNewtonOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "rls") {
    return std::make_unique<RLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "rls_alt") {
    return std::make_unique<RLSAltOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "quantized_rls" || type == "quantized_rls_alt") {
    return std::make_unique<QuantizedRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "qr_rls" || type == "qrd_rls") {
    return std::make_unique<QRRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "transform_domain" || type == "td_lms" || type == "dct_lms" || type == "dft_lms") {
    json config = params;
    if (type == "dct_lms" || type == "dft_lms") {
      config["matrix"] = (type == "dft_lms") ? "dft" : "dct";
    }
    return std::make_unique<TransformDomainOptimizer<SampleT, CoeffT, WorkT>>(config);
  }
  if (type == "sliding_dct" || type == "sliding_dct_lms") {
    return std::make_unique<SlidingDctOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "lattice_rls" || type == "lrls") {
    return std::make_unique<LatticeRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "normalized_lattice_rls" || type == "nlrls") {
    return std::make_unique<NormalizedLatticeRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "error_feedback_lattice_rls" || type == "ef_lrls") {
    return std::make_unique<ErrorFeedbackLatticeRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "apriori_lattice_rls" || type == "a_priori_lattice_rls") {
    return std::make_unique<APrioriLatticeRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "quantized_lattice_rls") {
    return std::make_unique<QuantizedLatticeRLSOptimizer<SampleT, CoeffT, WorkT>>(params);
  }
  if (type == "fdaf" || type == "fdaf_optimizer" || type == "overlap_save_fdaf") {
    return std::make_unique<FDAFOptimizer<SampleT, CoeffT, WorkT>>(params);
  }

  throw std::invalid_argument("invalid adaptive optimizer type: " + type);
}

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
AdaptiveOptimizer<SampleT, CoeffT, WorkT> *create_optimizer(const json &params) {
  return make_optimizer<SampleT, CoeffT, WorkT>(params).release();
}

} // namespace adptsysc
