#include <gtest/gtest.h>
#include <adptsysc/adpt-filter.hh>
#include <adptsysc/adpt-lattice.hh>
#include <adptsysc/adpt-sliding-dct.hh>
#include <adptsysc/adpt-fdaf.hh>

using namespace adptsysc;

TEST(AdaptiveStream, FloatingLatticeFormsExportConsistentPhysicalCoefficients) {
  LatticeRLSOptimizer<double> posterior;
  ErrorFeedbackLatticeRLSOptimizer<double> feedback;
  APrioriLatticeRLSOptimizer<double> prior;
  NormalizedLatticeRLSOptimizer<double> normalized;
  std::vector<AdaptiveOptimizer<double> *> models{&posterior, &feedback, &prior, &normalized};
  std::vector<Eigen::VectorXd> weights(4, Eigen::VectorXd::Zero(3));
  for (auto *model : models) {
    model->allocate(3);
  }
  Eigen::VectorXd regressor = Eigen::VectorXd::Zero(3);
  Eigen::Vector3d reference(0.5, -0.3, 0.15);
  std::mt19937 rng(42);
  std::normal_distribution<double> normal;
  for (int k = 0; k < 350; ++k) {
    regressor.tail(2) = regressor.head(2).eval();
    regressor[0] = normal(rng);
    const double desired = reference.dot(regressor) + 0.01 * normal(rng);
    const double expected_prior = desired - weights[0].dot(regressor);
    for (std::size_t i = 0; i < models.size(); ++i) {
      AFStepState<double> state{regressor, desired};
      models[i]->step_update(state, weights[i]);
      EXPECT_TRUE(weights[i].allFinite());
      EXPECT_NEAR(models[i]->get_last_error(), expected_prior, 2e-8) << "model=" << i << " k=" << k;
      EXPECT_LT((weights[i] - weights[0]).norm(), 2e-7) << "model=" << i << " k=" << k;
    }
    EXPECT_NEAR(posterior.get_posterior_error(), desired - weights[0].dot(regressor), 2e-8);
    EXPECT_NEAR(feedback.get_posterior_error(), posterior.get_posterior_error(), 2e-8);
    EXPECT_NEAR(prior.get_lattice_error(), expected_prior, 2e-8);
    EXPECT_NEAR(normalized.get_posterior_error(), posterior.get_posterior_error(), 2e-8);
  }
  for (const auto &value : weights) {
    EXPECT_LT((value - reference).norm(), 0.005);
  }
}

TEST(AdaptiveStream, LatticeRejectsNoncausalRegressorsAndComplexTextbookInput) {
  LatticeRLSOptimizer<double> real;
  real.allocate(3);
  Eigen::VectorXd x = Eigen::VectorXd::Ones(3);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(3);
  AFStepState<double> state{x, 0.5};
  EXPECT_THROW(real.step_update(state, weights), std::invalid_argument);
  using Complex = std::complex<double>;
  LatticeRLSOptimizer<Complex> complex;
  complex.allocate(1);
  Eigen::VectorXcd cx(1), cw = Eigen::VectorXcd::Zero(1);
  cx[0] = Complex(1, 1);
  AFStepState<Complex> cs{cx, Complex(1, 0)};
  EXPECT_THROW(complex.step_update(cs, cw), std::invalid_argument);
}

TEST(AdaptiveStream, QuantizedLatticeHasDistinctFiniteStateAndConverges) {
  QuantizedLatticeRLSOptimizer<double> model;
  model.allocate(3);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(3);
  Eigen::VectorXd x = weights;
  const Eigen::Vector3d reference(0.5, -0.25, 0.125);
  std::mt19937 rng(26);
  std::normal_distribution<double> normal;
  for (int k = 0; k < 700; ++k) {
    x.tail(2) = x.head(2).eval();
    x[0] = normal(rng);
    AFStepState<double> state{x, reference.dot(x)};
    model.step_update(state, weights);
    ASSERT_TRUE(weights.allFinite());
  }
  EXPECT_LT((weights - reference).norm(), 0.025);
}

TEST(AdaptiveStream, SlidingDctRecurrenceMatchesItsDampedFiniteWindow) {
  constexpr int count = 5;
  const double beta = 0.93;
  SlidingDctOptimizer<double> optimizer({{"beta", beta}, {"mu", 0.01}});
  optimizer.allocate(count);
  Eigen::VectorXd x = Eigen::VectorXd::Zero(count);
  Eigen::VectorXd weights = x;
  Eigen::MatrixXd transform(count, count);
  const double pi = std::acos(-1.0);
  for (int m = 0; m < count; ++m) {
    const double scale = (m == 0 ? 1 / std::sqrt(2.0) : 1.0) * (m % 2 ? -1 : 1);
    for (int r = 0; r < count; ++r) {
      transform(m, r) = scale * std::pow(beta, r) * std::cos(pi * m * (r + 0.5) / count);
    }
  }
  std::mt19937 rng(82);
  std::normal_distribution<double> normal;
  for (int k = 0; k < 200; ++k) {
    x.tail(count - 1) = x.head(count - 1).eval();
    x[0] = normal(rng);
    AFStepState<double> state{x, 0.4 * x[0] - 0.2 * x[1]};
    optimizer.step_update(state, weights);
    EXPECT_LT((optimizer.get_transformed_input() - transform * x).norm(), 1e-11);
  }
  EXPECT_LT(std::abs(weights[0] - 0.4), 0.08);
}

TEST(AdaptiveStream, ComplexFdafFrozenBlocksMatchDirectConvolutionIncludingTail) {
  using Complex = std::complex<double>;
  constexpr int count = 4;
  const int length = 19;
  Eigen::VectorXcd physical(count);
  physical << Complex(0.5, 0.1), Complex(-0.3, 0.2), Complex(0.1, 0), Complex(0, -0.2);
  std::vector<Complex> padded(2 * count, Complex(0));
  for (int i = 0; i < count; ++i) {
    padded[i] = physical[i];
  }
  AdaptiveFFT<double> fft;
  const auto frequency = fft.forward(padded);
  OverlapSaveFdaf<Complex> filter(count);
  filter.update_weight_cache(frequency);
  Eigen::VectorXcd input(length);
  for (int i = 0; i < length; ++i) {
    input[i] = Complex(std::sin(0.4 * i), std::cos(0.3 * i));
  }
  Eigen::VectorXcd output(length);
  for (int start = 0; start < length; start += count) {
    const int size = std::min(count, length - start);
    Eigen::VectorXcd block = input.segment(start, size);
    Eigen::VectorXcd result(size);
    filter.forward_block(block, frequency, result);
    output.segment(start, size) = result;
  }
  for (int k = 0; k < length; ++k) {
    Complex expected(0);
    Eigen::VectorXcd regressor = Eigen::VectorXcd::Zero(count);
    for (int tap = 0; tap < count && tap <= k; ++tap) {
      expected += physical[tap] * input[k - tap];
      regressor[tap] = input[k - tap];
    }
    EXPECT_NEAR(std::abs(output[k] - expected), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(filter.forward(regressor) - expected), 0.0, 1e-12);
  }
}

TEST(AdaptiveStream, FdafScalarTrainingFlushesLastPartialBlock) {
  using Complex = std::complex<double>;
  FDAFOptimizer<Complex> optimizer({{"mu", 0.15}});
  optimizer.allocate(4);
  Eigen::VectorXcd weights = Eigen::VectorXcd::Zero(4);
  Eigen::VectorXcd x = weights;
  Eigen::VectorXcd reference(4);
  reference << Complex(0.5, -0.2), Complex(-0.3, 0.1), Complex(0.1, 0), Complex(0.03, 0.01);
  std::mt19937 rng(5);
  std::normal_distribution<double> normal;
  for (int k = 0; k < 2003; ++k) {
    x.tail(3) = x.head(3).eval();
    x[0] = Complex(normal(rng), normal(rng));
    AFStepState<Complex> state{x, reference.dot(x)};
    optimizer.step_update(state, weights);
  }
  EXPECT_EQ(optimizer.get_n_block_updates(), 500);
  optimizer.flush(weights);
  EXPECT_EQ(optimizer.get_n_block_updates(), 501);
  EXPECT_EQ(optimizer.get_n_iterations(), 2003);
  EXPECT_LT((weights - reference).norm(), 1e-5);
}

TEST(AdaptiveStream, FdafBlockTrainingUsesTheInjectedBackend) {
  struct Backend {
    int forward_calls = 0;
    int inverse_calls = 0;
    Eigen::FFT<double> fft;

    void get_cmplxfft(std::vector<std::complex<double>> &input, std::vector<std::complex<double>> &output) {
      ++forward_calls;
      fft.fwd(output, input);
    }

    void get_cmplxifft(std::vector<std::complex<double>> &input, std::vector<std::complex<double>> &output) {
      ++inverse_calls;
      fft.inv(output, input);
    }
  };

  auto backend = std::make_shared<Backend>();
  FDAFOptimizer<double> optimizer({{"mu", 0.2}}, backend);
  optimizer.allocate(2);
  OverlapSaveFdaf<double> filter(2);
  Eigen::Vector2d input(1, -1), desired(0.5, -0.75), output;
  filter.forward_block(input, optimizer.get_weight_freq(), output);
  Eigen::VectorXd error = desired - output;
  optimizer.step_update_block(filter.last_input_freq(), error);
  filter.update_weight_cache(optimizer.get_weight_freq());
  EXPECT_GT(backend->forward_calls, 0);
  EXPECT_GT(backend->inverse_calls, 0);
  EXPECT_GT(filter.train_weights().norm(), 0.0);
}
