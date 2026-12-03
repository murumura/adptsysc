#include <gtest/gtest.h>
#include <adptsysc/adpt-optimizer.hh>
#include <adptsysc/adpt-filter.hh>

using namespace adptsysc;

TEST(AdaptiveDomains, EveryFactoryTypeSupportsIndependentSampleCoefficientAndWorkTypes) {
  const std::vector<std::string> types{
      "lms",
      "nlms",
      "apa",
      "sign_error",
      "sign_data",
      "sign_sign",
      "dual_sign",
      "power_of_two_error",
      "quantized_lms",
      "lms_newton",
      "transform_domain",
      "sliding_dct",
      "sm_nlms",
      "sm_apa",
      "sm_puap",
      "sm_bnlms",
      "rls",
      "rls_alt",
      "quantized_rls",
      "qr_rls",
      "lattice_rls",
      "normalized_lattice_rls",
      "error_feedback_lattice_rls",
      "apriori_lattice_rls",
      "quantized_lattice_rls",
      "fdaf",
  };
  for (const auto &type : types) {
    SCOPED_TRACE(type);
    auto optimizer = make_optimizer<float, std::int16_t, double>({{"otype", type}, {"max_update", 2}});
    optimizer->allocate(3);
    LMSFilter<float, std::int16_t, double> filter(3);
    auto weights = filter.train_weights();
    auto coeffs = filter.coeffs();
    Eigen::VectorXf x = Eigen::VectorXf::Zero(3);
    for (int k = 0; k < 20; ++k) {
      x.tail(2) = x.head(2).eval();
      x[0] = std::sin(float(k) * 0.71f);
      AFStepState<float> state{x, 0.5f * x[0] - 0.25f * x[1]};
      optimizer->step_update(state, weights, &coeffs);
      ASSERT_TRUE(weights.allFinite());
      for (Eigen::Index i = 0; i < weights.size(); ++i) {
        EXPECT_EQ(coeffs[i], adaptive_detail::deploy_value<std::int16_t>(weights[i]));
      }
    }
  }
}

TEST(AdaptiveDomains, NewtonSmoothingAndForgettingModesDescribeTheSameCovarianceUpdate) {
  LMSNewtonOptimizer<double> smoothing({{"alpha", 0.05}});
  LMSNewtonOptimizer<double> forgetting({{"alpha", 0.95}, {"alpha_mode", "forgetting"}});
  smoothing.allocate(2);
  forgetting.allocate(2);
  Eigen::VectorXd a = Eigen::VectorXd::Zero(2), b = a, x(2);
  for (int k = 0; k < 50; ++k) {
    x << std::sin(0.4 * k), std::cos(0.7 * k);
    AFStepState<double> state{x, 0.3 * x[0] - 0.1 * x[1]};
    smoothing.step_update(state, a);
    forgetting.step_update(state, b);
    EXPECT_LT((a - b).norm(), 1e-11);
  }
}

TEST(AdaptiveDomains, UnallocatedConfigurationsCanBeSerializedAndRestored) {
  QRRLSOptimizer<double> original({{"lambda", 0.98}});
  QRRLSOptimizer<double> restored;
  restored.deserialize(original.serialize());
  EXPECT_EQ(restored.get_n_weights(), 0);
  EXPECT_DOUBLE_EQ(restored.get_step_size(), 0.98);
  restored.allocate(3);
  EXPECT_EQ(restored.get_n_weights(), 3);
}

TEST(AdaptiveDomains, ComplexFactoryInstantiatesEverySupportedFamily) {
  using Complex = std::complex<double>;
  for (const std::string &type : {"lms",
                                  "nlms",
                                  "apa",
                                  "sm_nlms",
                                  "sm_apa",
                                  "sm_bnlms",
                                  "sm_puap",
                                  "sign_error",
                                  "sign_data",
                                  "sign_sign",
                                  "dual_sign",
                                  "power_of_two_error",
                                  "quantized_lms",
                                  "lms_newton",
                                  "transform_domain",
                                  "sliding_dct",
                                  "rls",
                                  "rls_alt",
                                  "quantized_rls",
                                  "qr_rls",
                                  "fdaf",
                                  "lattice_rls",
                                  "normalized_lattice_rls",
                                  "error_feedback_lattice_rls",
                                  "apriori_lattice_rls",
                                  "quantized_lattice_rls"}) {
    SCOPED_TRACE(type);
    auto model = make_optimizer<Complex>({{"otype", type}, {"max_update", 2}});
    model->allocate(3);
    Eigen::VectorXcd x = Eigen::VectorXcd::Zero(3), weights = x;
    x[0] = Complex(1.0, 0.2);
    AFStepState<Complex> state{x, Complex(0.5, -0.1)};
    if (type.find("lattice") != std::string::npos) {
      EXPECT_THROW(model->step_update(state, weights), std::invalid_argument);
    } else {
      model->step_update(state, weights);
      EXPECT_TRUE(weights.allFinite());
    }
  }
}

TEST(AdaptiveDomains, IntegerSamplesDoNotTruncateTheWorkDomainPredictionError) {
  using Vector = Eigen::Matrix<std::int16_t, Eigen::Dynamic, 1>;
  AdaptiveFIRFilter<std::int16_t, std::int16_t, double> filter(3);
  NLMSOptimizer<std::int16_t, std::int16_t, double> model({{"mu", 0.4}, {"tau", 0.001}});
  model.allocate(3);
  auto weights = filter.train_weights();
  auto coefficients = filter.coeffs();
  weights << 0.125, 0.25, 0.1;
  Vector x(3);
  x << 2, 1, -1;
  EXPECT_NEAR(filter.forward(x), 0.4, 1e-12);
  AFStepState<std::int16_t> state{x, 1};
  model.step_update(state, weights, &coefficients);
  EXPECT_NEAR(model.get_last_error(), 0.6, 1e-12);
  EXPECT_NEAR(weights[0], 0.125 + 0.4 * 0.6 * 2.0 / 6.001, 1e-12);
}
