#pragma once

#include <adptsysc/adpt-optimizer-base.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SlidingDctOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using RealVec = typename Base::RealVec;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using Complex = std::complex<RealT>;
  using ComplexVec = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
  using RealMat = Eigen::Matrix<RealT, Eigen::Dynamic, Eigen::Dynamic>;
  using Base::allocate;

  explicit SlidingDctOptimizer(const json &params = json::object()) {
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    const Eigen::Index count = this->n_weights;
    A1 = ComplexVec::Zero(count);
    A2 = A1;
    lambda_hat = RealVec::Zero(count);
    input_history = WorkVec::Zero(count);
    transformed_input = input_history;
    Wm.resize(count);
    transform.resize(count, count);

    const RealT pi = std::acos(RealT(-1));
    for (Eigen::Index m = 0; m < count; ++m) {
      Wm[m] = std::polar(RealT(1), -pi * RealT(m) / RealT(count));
      const RealT km = (m == 0) ? (RealT(1) / std::sqrt(RealT(2))) : RealT(1);
      const RealT sign = (m % 2 != 0) ? RealT(-1) : RealT(1);
      const RealT scale = km * sign;

      for (Eigen::Index r = 0; r < count; ++r) {
        const RealT angle = pi * RealT(m) * (RealT(r) + RealT(0.5)) / RealT(count);
        transform(m, r) = scale * std::pow(beta, RealT(r)) * std::cos(angle);
      }
    }
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    if (x.size() > 1) {
      const RealT tol = std::sqrt(std::numeric_limits<RealT>::epsilon());
      const bool is_causal = x.tail(x.size() - 1).isApprox(input_history.head(x.size() - 1), tol);
      require_arg(is_causal, "sliding DCT requires a causal stream regressor");
    }

    const WorkT error = WorkT(state.d) - weights.dot(x);
    this->last_error = error;
    const WorkT old = input_history[x.size() - 1];
    input_history = x;

    const RealT pi = std::acos(RealT(-1));
    const RealT beta_pow_n = std::pow(beta, RealT(x.size()));
    const RealT step_count = RealT(this->n_iters + 1);

    for (Eigen::Index m = 0; m < x.size(); ++m) {
      const RealT sign = (m % 2 != 0) ? RealT(-1) : RealT(1);
      const Complex innovation = Complex(x[0]) - beta_pow_n * sign * Complex(old);

      A1[m] = beta * Wm[m] * A1[m] + innovation;
      A2[m] = beta * std::conj(Wm[m]) * A2[m] + std::conj(Wm[m]) * innovation;

      const RealT km = (m == 0) ? (RealT(1) / std::sqrt(RealT(2))) : RealT(1);
      const Complex phase = std::polar(RealT(1), -pi * RealT(m) / (RealT(2) * RealT(x.size())));
      const Complex feature = RealT(0.5) * km * sign * phase * (A1[m] + A2[m]);

      if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
        transformed_input[m] = feature;
      } else {
        transformed_input[m] = feature.real();
      }

      const RealT decayed_power = gamma * lambda_hat[m];
      const RealT updated_power = decayed_power + (std::norm(transformed_input[m]) - decayed_power) / step_count;
      lambda_hat[m] = std::max(updated_power, this->eps);
    }

    WorkVec transformed_update = transformed_input;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      transformed_update[i] *= this->mu * Eigen::numext::conj(error) / lambda_hat[i];
    }

    // C=T*x and w_direct=T^H*w_dct. Export direct weights for AdaptiveFilter::forward().
    weights.noalias() += transform.transpose().template cast<WorkT>() * transformed_update;
    this->finish_step(weights, coeffs, this->mu > 0);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_beta = adaptive_detail::real_param(params, "beta", beta);
    const RealT next_gamma = adaptive_detail::real_param(params, "gamma", gamma);

    const bool valid_beta = (next_beta >= 0) && (next_beta <= 1);
    const bool valid_gamma = (next_gamma >= 0) && (next_gamma <= 1);
    require_arg(valid_beta && valid_gamma, "sliding DCT beta and gamma must lie in [0,1]");

    const bool restart = (next_beta != beta);
    this->apply_step_params(common);
    beta = next_beta;
    gamma = next_gamma;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    return {
        {"otype", "sliding_dct"}, {"mu", this->mu}, {"eps", this->eps},
        {"beta", beta},           {"gamma", gamma}, {"n_weights", this->n_weights},
    };
  }

  const WorkVec &get_transformed_input() const {
    return transformed_input;
  }

protected:
  json save_state() const override {
    return {
        {"A1", adaptive_detail::matrix_json(A1)},
        {"A2", adaptive_detail::matrix_json(A2)},
        {"lambda_hat", adaptive_detail::matrix_json(lambda_hat)},
        {"input_history", adaptive_detail::matrix_json(input_history)},
        {"transformed_input", adaptive_detail::matrix_json(transformed_input)},
    };
  }

  void restore_state(const json &saved) override {
    const Eigen::Index count = this->n_weights;
    A1 = adaptive_detail::matrix_value<ComplexVec>(saved.at("A1"), count, 1);
    A2 = adaptive_detail::matrix_value<ComplexVec>(saved.at("A2"), count, 1);
    lambda_hat = adaptive_detail::matrix_value<RealVec>(saved.at("lambda_hat"), count, 1);
    input_history = adaptive_detail::matrix_value<WorkVec>(saved.at("input_history"), count, 1);
    transformed_input = adaptive_detail::matrix_value<WorkVec>(saved.at("transformed_input"), count, 1);

    require_arg(lambda_hat.minCoeff() >= 0, "sliding DCT checkpoint powers must be nonnegative");
  }

private:
  RealT beta = RealT(0.99);
  RealT gamma = RealT(0.98);
  ComplexVec Wm;
  ComplexVec A1;
  ComplexVec A2;
  RealVec lambda_hat;
  RealMat transform;
  WorkVec input_history;
  WorkVec transformed_input;
};

} // namespace adptsysc
