#include <gtest/gtest.h>
#include <adptsysc/adpt-lms.hh>
#include <adptsysc/adpt-projection.hh>
#include <adptsysc/adpt-rls.hh>
#include <adptsysc/adpt-filter.hh>

using namespace adptsysc;

namespace {

using Complex = std::complex<double>;
using CVector = Eigen::VectorXcd;
using CMatrix = Eigen::MatrixXcd;

CVector complex_input(std::mt19937 &rng, Eigen::Index count) {
  std::normal_distribution<double> normal;
  CVector result(count);
  for (auto &item : result) {
    item = Complex(normal(rng), normal(rng)) / std::sqrt(2.0);
  }
  return result;
}

template <typename Optimizer>
void verify_complex_convergence(Optimizer &optimizer, double tolerance) {
  optimizer.allocate(3);
  CVector weights = CVector::Zero(3);
  CVector reference(3);
  reference << Complex(0.5, 0.2), Complex(-0.25, 0.1), Complex(0.125, -0.25);
  std::mt19937 rng(51);
  for (int k = 0; k < 1600; ++k) {
    CVector x = complex_input(rng, 3);
    AFStepState<Complex> state{x, reference.dot(x)};
    optimizer.step_update(state, weights);
  }
  EXPECT_LT((weights - reference).norm(), tolerance);
}

} // namespace

TEST(AdaptiveNumerics, EveryLMSFamilyHandlesComplexGradientDirection) {
  LMSOptimizer<Complex> lms({{"mu", 0.02}});
  SignErrorOptimizer<Complex> sign_error({{"mu", 0.002}});
  SignDataOptimizer<Complex> sign_data({{"mu", 0.02}});
  SignSignOptimizer<Complex> sign_sign({{"mu", 0.002}});
  DualSignOptimizer<Complex> dual_sign({{"mu", 0.002}});
  PowerOfTwoErrorOptimizer<Complex> power_of_two({{"mu", 0.03}, {"bd", 18}});
  NLMSOptimizer<Complex> nlms({{"mu", 0.5}});
  verify_complex_convergence(lms, 1e-8);
  verify_complex_convergence(sign_error, 0.04);
  verify_complex_convergence(sign_data, 1e-8);
  verify_complex_convergence(sign_sign, 0.04);
  verify_complex_convergence(dual_sign, 0.04);
  verify_complex_convergence(power_of_two, 1e-4);
  verify_complex_convergence(nlms, 1e-8);
}

TEST(AdaptiveNumerics, ComplexPowerOfTwoConjugatesErrorOnce) {
  PowerOfTwoErrorOptimizer<Complex> optimizer({{"mu", 0.1}, {"bd", 12}});
  optimizer.allocate(1);
  CVector x(1), weights = CVector::Zero(1);
  x[0] = Complex(1, 2);
  AFStepState<Complex> state{x, Complex(0.3, 0.4)};
  optimizer.step_update(state, weights);
  EXPECT_NEAR(std::abs(weights[0] - 0.2 * optimizer.p2e(state.d) * x[0]), 0.0, 1e-12);
}

TEST(AdaptiveNumerics, RLSVariantsMatchExponentiallyWeightedBatchLeastSquares) {
  constexpr int count = 4;
  const double lambda = 0.985;
  const double delta = 0.4;
  RLSOptimizer<Complex> conventional({{"lambda", lambda}, {"delta", delta}});
  RLSAltOptimizer<Complex> alternate({{"lambda", lambda}, {"delta", delta}});
  QRRLSOptimizer<Complex> qr({{"lambda", lambda}, {"delta", delta}});
  conventional.allocate(count);
  alternate.allocate(count);
  qr.allocate(count);
  CVector prior(count);
  prior << Complex(0.2, 0.1), Complex(-0.1, 0.2), Complex(0.05, 0), Complex(0.1, -0.1);
  CVector a = prior, b = prior, c = prior;
  CMatrix covariance = delta * CMatrix::Identity(count, count);
  CVector cross = covariance * prior;
  std::mt19937 rng(64);
  for (int k = 0; k < 160; ++k) {
    CVector x = complex_input(rng, count);
    Complex desired = Complex(0.2, -0.3) * x[0] + Complex(0.1, 0.2) * x[2];
    covariance = (lambda * covariance + x * x.adjoint()).eval();
    cross = (lambda * cross + x * std::conj(desired)).eval();
    const CVector expected = covariance.ldlt().solve(cross);
    AFStepState<Complex> state{x, desired};
    conventional.step_update(state, a);
    alternate.step_update(state, b);
    qr.step_update(state, c);
    EXPECT_LT((a - expected).norm(), 1e-10) << k;
    EXPECT_LT((b - expected).norm(), 1e-10) << k;
    EXPECT_LT((c - expected).norm(), 1e-10) << k;
    EXPECT_TRUE(conventional.get_inverse_covariance().isApprox(conventional.get_inverse_covariance().adjoint()));
  }
}

TEST(AdaptiveNumerics, NewtonMatchesExplicitCovarianceEMAAndSupportsAlphaOne) {
  LMSNewtonOptimizer<Complex> optimizer({{"alpha", 0.95}, {"alpha_mode", "forgetting"}, {"delta", 0.5}, {"mu", 0.01}});
  optimizer.allocate(2);
  CMatrix covariance = 0.5 * CMatrix::Identity(2, 2);
  CVector weights = CVector::Zero(2), expected = weights;
  std::mt19937 rng(19);
  for (int k = 0; k < 50; ++k) {
    CVector x = complex_input(rng, 2);
    const Complex desired(0.3, -0.4);
    const Complex error = desired - expected.dot(x);
    covariance = (0.95 * covariance + 0.05 * x * x.adjoint()).eval();
    expected += 0.02 * std::conj(error) * covariance.ldlt().solve(x);
    AFStepState<Complex> state{x, desired};
    optimizer.step_update(state, weights);
    EXPECT_LT((weights - expected).norm(), 1e-11);
    EXPECT_LT((optimizer.get_inverse_covariance() - covariance.inverse()).norm(), 1e-10);
  }
  optimizer.update_hyperparams({{"alpha", 1.0}});
  const CMatrix frozen = optimizer.get_inverse_covariance();
  CVector x = complex_input(rng, 2);
  AFStepState<Complex> state{x, Complex(0.1, 0.2)};
  optimizer.step_update(state, weights);
  EXPECT_TRUE(optimizer.get_inverse_covariance().isApprox(frozen));
}

TEST(AdaptiveNumerics, APAHistoryAvoidsAliasingAndP0MatchesNLMS) {
  APAOptimizer<Complex> apa({{"P", 0}, {"gamma", 0.01}, {"mu", 0.4}});
  NLMSOptimizer<Complex> nlms({{"tau", 0.01}, {"mu", 0.4}});
  apa.allocate(3);
  nlms.allocate(3);
  CVector a = CVector::Zero(3), b = a;
  std::mt19937 rng(2);
  for (int k = 0; k < 50; ++k) {
    CVector x = complex_input(rng, 3);
    AFStepState<Complex> state{x, Complex(0.2, 0.1) * x[0]};
    apa.step_update(state, a);
    nlms.step_update(state, b);
    EXPECT_LT((a - b).norm(), 1e-12);
  }
  apa.update_hyperparams({{"P", 4}});
  apa.reset();
  CVector x(3);
  x << 1, 2, 3;
  for (int k = 0; k < 3; ++k) {
    x.array() += 1;
    AFStepState<Complex> state{x, Complex(k + 1, 0.5)};
    apa.step_update(state, a);
  }
  const auto saved = apa.serialize().at("state");
  const CMatrix history = adaptive_detail::matrix_value<CMatrix>(saved.at("X_hist"), 3, 5);
  EXPECT_EQ(history(0, 0), Complex(4, 0));
  EXPECT_EQ(history(0, 1), Complex(3, 0));
  EXPECT_EQ(history(0, 2), Complex(2, 0));
}

TEST(AdaptiveNumerics, SingularProjectionHistoryRemainsFinite) {
  APAOptimizer<double> optimizer({{"P", 5}, {"gamma", 0.0}, {"mu", 0.5}});
  optimizer.allocate(2);
  Eigen::VectorXd x = Eigen::VectorXd::Ones(2);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(2);
  AFStepState<double> state{x, 1.0};
  for (int k = 0; k < 30; ++k) {
    optimizer.step_update(state, weights);
    EXPECT_TRUE(weights.allFinite());
  }
}

TEST(AdaptiveNumerics, DctAndDftExportOrdinaryDirectFormWeights) {
  TransformDomainOptimizer<Complex> dct({{"matrix", "dct"}, {"mu", 0.01}});
  TransformDomainOptimizer<Complex> dft({{"matrix", "dft"}, {"mu", 0.01}});
  verify_complex_convergence(dct, 1e-7);
  verify_complex_convergence(dft, 1e-7);
}

TEST(AdaptiveNumerics, CoefficientDeploymentSaturatesWithoutChangingWorkWeights) {
  LMSFilter<double, std::int16_t, double> filter(2);
  LMSOptimizer<double, std::int16_t, double> optimizer({{"mu", 0.5}});
  optimizer.allocate(2);
  Eigen::VectorXd x(2);
  x << 1.0, -1.0;
  auto weights = filter.train_weights();
  auto coeffs = filter.coeffs();
  AFStepState<double> state{x, 100000.0};
  optimizer.step_update(state, weights, &coeffs);
  EXPECT_DOUBLE_EQ(weights[0], 100000.0);
  EXPECT_DOUBLE_EQ(weights[1], -100000.0);
  EXPECT_EQ(coeffs[0], std::numeric_limits<std::int16_t>::max());
  EXPECT_EQ(coeffs[1], std::numeric_limits<std::int16_t>::min());
}

TEST(AdaptiveNumerics, BoundParameterBufferReceivesDeployedWeights) {
  LMSFilter<double> filter(2);
  double parameters[] = {0.0, 0.0};
  double inference[] = {0.0, 0.0};
  filter.set_params(parameters, inference);
  LMSOptimizer<double> optimizer({{"mu", 0.1}});
  optimizer.allocate(2);
  Eigen::VectorXd x(2);
  x << 1.0, 2.0;
  auto weights = filter.train_weights();
  auto coeffs = filter.coeffs();
  AFStepState<double> state{x, 1.0};
  optimizer.step_update(state, weights, &coeffs);
  EXPECT_DOUBLE_EQ(inference[0], 0.2);
  EXPECT_DOUBLE_EQ(inference[1], 0.4);
  EXPECT_DOUBLE_EQ(filter.forward(x), 1.0);
}

TEST(AdaptiveNumerics, SharedObjectAllocationOverloadIsVisibleOnDerivedOptimizers) {
  auto filter = std::make_shared<LMSFilter<double>>(3);
  LMSOptimizer<double> lms;
  APAOptimizer<double> apa;
  RLSOptimizer<double> rls;
  lms.allocate(filter);
  apa.allocate(filter);
  rls.allocate(filter);
  EXPECT_EQ(lms.get_n_weights(), 3);
  EXPECT_EQ(apa.get_n_weights(), 3);
  EXPECT_EQ(rls.get_n_weights(), 3);
}

TEST(AdaptiveNumerics, FixedArithmeticUsesNearestEvenAndSaturation) {
  AdaptiveQuantizer<double> q(8, 4);
  EXPECT_DOUBLE_EQ(q.real(0.03125), 0.0);
  EXPECT_DOUBLE_EQ(q.real(0.09375), 0.125);
  EXPECT_DOUBLE_EQ(q.real(-0.09375), -0.125);
  EXPECT_DOUBLE_EQ(q.real(100.0), 7.9375);
  EXPECT_DOUBLE_EQ(q.real(-100.0), -8.0);
  QuantizedLMSOptimizer<Complex> lms({{"mu", 0.02}, {"q_total_bits", 24}, {"q_frac_bits", 18}});
  QuantizedRLSOptimizer<Complex> rls({{"delta", 0.5}, {"q_total_bits", 24}, {"q_frac_bits", 18}});
  verify_complex_convergence(lms, 1e-3);
  verify_complex_convergence(rls, 1e-3);
}

TEST(AdaptiveNumerics, LeakyLmsAnalysisUsesTheActualMeanTransition) {
  LMSOptimizer<double> model({{"mu", 0.6}, {"leakage", 0.1}});
  const Eigen::MatrixXd covariance = Eigen::MatrixXd::Identity(1, 1);
  const auto analysis = model.analyze(&covariance);
  EXPECT_NEAR(analysis.mu_max, 0.55, 1e-12);
  EXPECT_FALSE(analysis.is_stable);
  EXPECT_TRUE(std::isnan(analysis.theor_misadj));
}
