#include <gtest/gtest.h>
#include <adptsysc/adpt-optimizer.hh>
#include <adptsysc/adpt-filter.hh>

using namespace adptsysc;

class AdaptiveInventoryTest : public ::testing::TestWithParam<std::string> {
protected:
  json config() const {
    return {{"otype", GetParam()}, {"max_update", 2}, {"seed", 73}};
  }

  std::vector<Eigen::VectorXd> inputs(int count) const {
    std::vector<Eigen::VectorXd> result;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(4);
    std::mt19937 rng(88);
    std::normal_distribution<double> normal;
    for (int k = 0; k < count; ++k) {
      x.tail(3) = x.head(3).eval();
      x[0] = normal(rng);
      result.push_back(x);
    }
    return result;
  }

  void update(AdaptiveOptimizer<double>& optimizer, const Eigen::VectorXd& x, Eigen::VectorXd& weights) const {
    const double desired = 0.5 * x[0] - 0.25 * x[1] + 0.125 * x[2];
    AFStepState<double> state{x, desired};
    optimizer.step_update(state, weights);
  }
};

TEST_P(AdaptiveInventoryTest, CheckpointResumesEveryRecurrenceIncludingPartialBlocks) {
  const auto data = inputs(64);
  auto original = make_optimizer<double>(config());
  original->allocate(4);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(4);
  for (int k = 0; k < 11; ++k) {
    update(*original, data[k], weights);
  }
  const json checkpoint = json::parse(original->serialize().dump());
  auto restored = make_optimizer<double>(checkpoint.at("hyperparams"));
  restored->deserialize(checkpoint);
  Eigen::VectorXd resumed = weights;
  for (int k = 11; k < 64; ++k) {
    update(*original, data[k], weights);
    update(*restored, data[k], resumed);
    ASSERT_TRUE(resumed.allFinite());
    EXPECT_LT((weights - resumed).norm(), 1e-12) << k;
    EXPECT_NEAR(original->get_last_error(), restored->get_last_error(), 1e-12);
    EXPECT_EQ(original->get_n_iterations(), restored->get_n_iterations());
    EXPECT_EQ(original->get_n_updates(), restored->get_n_updates());
  }
}

TEST_P(AdaptiveInventoryTest, ResetReproducesFreshOptimizerState) {
  const auto data = inputs(36);
  auto model = make_optimizer<double>(config());
  auto fresh = make_optimizer<double>(config());
  model->allocate(4);
  fresh->allocate(4);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(4);
  for (int k = 0; k < 15; ++k) {
    update(*model, data[k], weights);
  }
  model->reset();
  weights.setZero();
  Eigen::VectorXd expected = weights;
  for (const auto& x : data) {
    update(*model, x, weights);
    update(*fresh, x, expected);
    EXPECT_LT((weights - expected).norm(), 1e-12);
  }
}

INSTANTIATE_TEST_SUITE_P(AllImplementedAlgorithms,
                         AdaptiveInventoryTest,
                         ::testing::Values("lms",
                                           "leaky_lms",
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
                                           "dft_lms",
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
                                           "fdaf"));

TEST(AdaptiveState, BernoulliPartialSelectorRestoresItsGeneratorPosition) {
  SMPUAPOptimizer<double> original({{"selector_mode", "random"}, {"P", 1}, {"max_update", 2}, {"seed", 99}});
  original.allocate(4);
  Eigen::VectorXd x(4), weights = Eigen::VectorXd::Zero(4);
  x << 1, 0.5, -0.5, 0.3;
  AFStepState<double> state{x, 0.7};
  for (int k = 0; k < 7; ++k) {
    original.step_update(state, weights);
  }
  SMPUAPOptimizer<double> restored;
  restored.deserialize(json::parse(original.serialize().dump()));
  Eigen::VectorXd copy = weights;
  for (int k = 0; k < 40; ++k) {
    original.step_update(state, weights);
    restored.step_update(state, copy);
    EXPECT_TRUE(original.get_last_selected_mask().isApprox(restored.get_last_selected_mask()));
    EXPECT_LT((weights - copy).norm(), 1e-12);
  }
}

TEST(AdaptiveState, InvalidHyperparameterUpdatePreservesThePreviousConfiguration) {
  APAOptimizer<double> apa({{"mu", 0.4}, {"P", 2}});
  apa.allocate(4);
  const json previous = apa.get_hyperparams();
  EXPECT_THROW(apa.update_hyperparams({{"mu", 0.8}, {"gamma", -1.0}, {"P", 3}}), std::invalid_argument);
  EXPECT_EQ(apa.get_hyperparams(), previous);
  EXPECT_THROW(apa.update_hyperparams({{"P", -1}}), std::invalid_argument);
  RLSOptimizer<double> rls;
  EXPECT_THROW(rls.set_step_size(0.0), std::invalid_argument);
  EXPECT_THROW(rls.update_hyperparams({{"delta", 0.0}}), std::invalid_argument);
}

TEST(AdaptiveState, InvalidSizesAreCheckedWithoutDependingOnAssertions) {
  LMSOptimizer<double> optimizer;
  EXPECT_THROW(optimizer.allocate(0), std::invalid_argument);
  optimizer.allocate(3);
  Eigen::VectorXd input = Eigen::VectorXd::Ones(2);
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(3);
  AFStepState<double> state{input, 1.0};
  EXPECT_THROW(optimizer.step_update(state, weights), std::invalid_argument);
  EXPECT_EQ(optimizer.get_n_iterations(), 0);
}

TEST(AdaptiveState, BnlmsBothAlgorithmsPreserveTheCurrentConstraintAfterCorrection) {
  for (int algorithm : {1, 2}) {
    SMBNLMSOptimizer<double> optimizer({{"algorithm", algorithm}, {"gamma_bar", 0.1}, {"delta", 0.0}});
    optimizer.allocate(2);
    Eigen::Vector2d previous(1.0, 0.0), current(1.0, 1.0);
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(2);
    AFStepState<double> first{previous, 1.0};
    optimizer.step_update(first, weights);
    const double old_posterior = first.d - weights.dot(previous);
    AFStepState<double> second{current, -1.0};
    optimizer.step_update(second, weights);
    EXPECT_NEAR(std::abs(second.d - weights.dot(current)), 0.1, 1e-12);
    if (algorithm == 2) {
      EXPECT_NEAR(first.d - weights.dot(previous), old_posterior, 1e-12);
    }
  }
}

TEST(AdaptiveState, RealFFTWrapperInjectionRemainsSourceCompatible) {
  struct RealBackend {
    int calls = 0;
    Eigen::FFT<double> fft_engine;

    std::vector<std::complex<double>> fft(const Eigen::Ref<const Eigen::VectorXd>& input) {
      ++calls;
      std::vector<std::complex<double>> result;
      std::vector<double> work(input.data(), input.data() + input.size());
      fft_engine.fwd(result, work);
      return result;
    }

    Eigen::VectorXcd ifft(const std::vector<std::complex<double>>& input) {
      std::vector<std::complex<double>> result;
      fft_engine.inv(result, input);
      return Eigen::Map<const Eigen::VectorXcd>(result.data(), result.size());
    }
  };

  auto backend = std::make_shared<RealBackend>();
  OverlapSaveFdaf<double> filter(2, backend);
  std::vector<std::complex<double>> physical{0.5, -0.25, 0.0, 0.0};
  const auto frequency = AdaptiveFFT<double>().forward(physical);
  Eigen::VectorXd input(2), output(2);
  input << 1.0, 2.0;
  filter.forward_block(input, frequency, output);
  EXPECT_GT(backend->calls, 0);
  EXPECT_NEAR(output[0], 0.5, 1e-12);
  EXPECT_NEAR(output[1], 0.75, 1e-12);
}
