#pragma once

#include <adptsysc/adpt-optimizer-base.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class LatticeRLSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using RealVec = typename Base::RealVec;
  using RealMat = Eigen::Matrix<RealT, Eigen::Dynamic, Eigen::Dynamic>;
  using Base::allocate;

  explicit LatticeRLSOptimizer(const json &params = json::object())
      : LatticeRLSOptimizer(params, Method::Posterior, "lattice_rls") {}

  void reset() override {
    Base::reset();
    const Eigen::Index count = this->n_weights;
    delta = RealVec::Zero(count);
    delta_d = RealVec::Zero(count);
    xi_f = RealVec::Constant(count + 1, qs(epsilon));
    xi_b = xi_f;
    xi_b_previous = xi_b;
    gamma = RealVec::Ones(count + 1);
    backward_error = RealVec::Zero(count + 1);
    forward_reflection = RealVec::Zero(count);
    backward_reflection = RealVec::Zero(count);
    lattice_weights = RealVec::Zero(count);
    backward_basis = RealMat::Zero(count + 1, count + 1);
    previous_input = WorkVec::Zero(count);
    sigma_x2 = epsilon;
    sigma_d2 = epsilon;
    native_error = RealT(0);
    normalized_error = RealT(0);
    posterior_error = RealT(0);
  }

  RealT get_step_size() const override {
    return lambda;
  }

  void set_step_size(RealT value) override {
    update_hyperparams({{"lambda", value}});
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);

    const bool is_x_real = (x.imag().cwiseAbs().maxCoeff() <= this->eps);
    const bool is_d_real = (std::abs(std::imag(WorkT(state.d))) <= this->eps);
    require_arg(is_x_real && is_d_real, "these Diniz lattice recursions require real-valued data");

    if (check_history && this->n_weights > 1) {
      const RealT tolerance = std::sqrt(std::numeric_limits<RealT>::epsilon());
      const bool is_causal = x.tail(x.size() - 1).isApprox(previous_input.head(x.size() - 1), tolerance);
      require_arg(is_causal, "lattice input must be a causal stream regressor with zero initial history");
    }

    if (this->n_iters == 0) {
      require_arg(weights.isZero(this->eps), "lattice initial direct weights must be zero");
    }

    this->last_error = WorkT(state.d) - weights.dot(x);
    RealVec direct;
    if (method == Method::Normalized) {
      direct = normalized_step(std::real(x[0]), std::real(WorkT(state.d)));
    } else {
      direct = unnormalized_step(qd(std::real(x[0])), qd(std::real(WorkT(state.d))));
    }

    weights = direct.template cast<WorkT>();
    previous_input = x;
    this->finish_step(weights, coeffs);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    RealT next_lambda = adaptive_detail::real_param(params, "lambda", lambda);
    next_lambda = adaptive_detail::real_param(params, "lam", next_lambda);
    const RealT next_epsilon = adaptive_detail::real_param(params, "epsilon", epsilon);

    AdaptiveQuantizer<RealT> next_data(params.value("data_bits", data_quantizer.bits()),
                                       params.value("data_frac_bits", data_quantizer.fractional_bits()));
    AdaptiveQuantizer<RealT> next_coef(params.value("coef_bits", coef_quantizer.bits()),
                                       params.value("coef_frac_bits", coef_quantizer.fractional_bits()));
    AdaptiveQuantizer<RealT> next_state(params.value("state_bits", state_quantizer.bits()),
                                        params.value("state_frac_bits", state_quantizer.fractional_bits()));

    const bool next_history = params.value("check_history", check_history);
    const bool valid_params = (next_lambda > 0) && (next_lambda <= 1) && (next_epsilon > 0);
    require_arg(valid_params, "lattice RLS requires 0 < lambda <= 1 and epsilon > 0");

    if (method == Method::Quantized) {
      const bool positive_quantized = (next_state.real(next_epsilon) > 0) && (next_coef.real(next_lambda) > 0);
      require_arg(positive_quantized, "epsilon and lambda must remain positive in the selected quantization formats");
    }

    const bool quantizer_changed = (next_data != data_quantizer) || (next_coef != coef_quantizer) || (next_state != state_quantizer);
    const bool restart = (next_epsilon != epsilon) || quantizer_changed;

    this->apply_step_params(common);
    lambda = next_lambda;
    epsilon = next_epsilon;
    data_quantizer = next_data;
    coef_quantizer = next_coef;
    state_quantizer = next_state;
    check_history = next_history;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    json result = {
        {"otype", type_name},
        {"lambda", lambda},
        {"epsilon", epsilon},
        {"eps", this->eps},
        {"check_history", check_history},
        {"n_weights", this->n_weights},
    };
    if (method == Method::Quantized) {
      result.update({
          {"data_bits", data_quantizer.bits()},
          {"data_frac_bits", data_quantizer.fractional_bits()},
          {"coef_bits", coef_quantizer.bits()},
          {"coef_frac_bits", coef_quantizer.fractional_bits()},
          {"state_bits", state_quantizer.bits()},
          {"state_frac_bits", state_quantizer.fractional_bits()},
      });
    }
    return result;
  }

  const RealVec &get_lattice_weights() const {
    if (method == Method::Normalized) {
      throw std::logic_error("normalized lattice uses normalized joint correlations, not unnormalized v weights");
    }
    return lattice_weights;
  }

  const RealVec &get_normalized_joint_correlations() const {
    if (method != Method::Normalized) {
      throw std::logic_error("normalized joint correlations are available only in normalized lattice RLS");
    }
    return delta_d;
  }

  const RealVec &get_forward_reflection() const {
    return forward_reflection;
  }

  const RealVec &get_backward_reflection() const {
    return backward_reflection;
  }

  RealT get_lattice_error() const {
    return native_error;
  }

  RealT get_normalized_error() const {
    return normalized_error;
  }

  RealT get_posterior_error() const {
    return posterior_error;
  }

protected:
  enum class Method {
    Posterior,
    Normalized,
    ErrorFeedback,
    Prior,
    Quantized,
  };

  LatticeRLSOptimizer(const json &params, Method method, std::string name)
      : method(method), type_name(std::move(name)) {
    update_hyperparams(params);
  }

  json save_state() const override {
    return {
        {"delta", adaptive_detail::matrix_json(delta)},
        {"delta_d", adaptive_detail::matrix_json(delta_d)},
        {"xi_f", adaptive_detail::matrix_json(xi_f)},
        {"xi_b", adaptive_detail::matrix_json(xi_b)},
        {"xi_b_previous", adaptive_detail::matrix_json(xi_b_previous)},
        {"gamma", adaptive_detail::matrix_json(gamma)},
        {"backward_error", adaptive_detail::matrix_json(backward_error)},
        {"forward_reflection", adaptive_detail::matrix_json(forward_reflection)},
        {"backward_reflection", adaptive_detail::matrix_json(backward_reflection)},
        {"lattice_weights", adaptive_detail::matrix_json(lattice_weights)},
        {"backward_basis", adaptive_detail::matrix_json(backward_basis)},
        {"previous_input", adaptive_detail::matrix_json(previous_input)},
        {"sigma_x2", sigma_x2},
        {"sigma_d2", sigma_d2},
        {"native_error", native_error},
        {"normalized_error", normalized_error},
        {"posterior_error", posterior_error},
    };
  }

  void restore_state(const json &saved) override {
    const Eigen::Index count = this->n_weights;
    delta = adaptive_detail::matrix_value<RealVec>(saved.at("delta"), count, 1);
    delta_d = adaptive_detail::matrix_value<RealVec>(saved.at("delta_d"), count, 1);
    xi_f = adaptive_detail::matrix_value<RealVec>(saved.at("xi_f"), count + 1, 1);
    xi_b = adaptive_detail::matrix_value<RealVec>(saved.at("xi_b"), count + 1, 1);
    xi_b_previous = adaptive_detail::matrix_value<RealVec>(saved.at("xi_b_previous"), count + 1, 1);
    gamma = adaptive_detail::matrix_value<RealVec>(saved.at("gamma"), count + 1, 1);
    backward_error = adaptive_detail::matrix_value<RealVec>(saved.at("backward_error"), count + 1, 1);
    forward_reflection = adaptive_detail::matrix_value<RealVec>(saved.at("forward_reflection"), count, 1);
    backward_reflection = adaptive_detail::matrix_value<RealVec>(saved.at("backward_reflection"), count, 1);
    lattice_weights = adaptive_detail::matrix_value<RealVec>(saved.at("lattice_weights"), count, 1);
    backward_basis = adaptive_detail::matrix_value<RealMat>(saved.at("backward_basis"), count + 1, count + 1);
    previous_input = adaptive_detail::matrix_value<WorkVec>(saved.at("previous_input"), count, 1);
    sigma_x2 = adaptive_detail::real_param(saved, "sigma_x2", epsilon);
    sigma_d2 = adaptive_detail::real_param(saved, "sigma_d2", epsilon);
    native_error = adaptive_detail::real_param(saved, "native_error", RealT(0));
    normalized_error = adaptive_detail::real_param(saved, "normalized_error", RealT(0));
    posterior_error = adaptive_detail::real_param(saved, "posterior_error", RealT(0));

    require_arg(sigma_x2 > 0 && sigma_d2 > 0, "normalized checkpoint energies must be positive");
  }

private:
  RealT qd(RealT value) const {
    return (method == Method::Quantized) ? data_quantizer.real(value) : value;
  }

  RealT qc(RealT value) const {
    return (method == Method::Quantized) ? coef_quantizer.real(value) : value;
  }

  RealT qs(RealT value) const {
    return (method == Method::Quantized) ? state_quantizer.real(value) : value;
  }

  RealT positive(RealT value, bool coefficient = false) const {
    RealT guard = this->eps;
    if (method == Method::Quantized) {
      const RealT q_lsb = coefficient ? coef_quantizer.lsb() : state_quantizer.lsb();
      guard = std::max(guard, q_lsb);
    }
    return std::max(value, guard);
  }

  RealT root_complement(RealT value) const {
    return std::sqrt(std::max(RealT(1) - value * value, this->eps));
  }

  RealVec direct_coefficients(const RealVec &kf, const RealVec &kb, const RealVec &feedforward) {
    const Eigen::Index count = this->n_weights;
    RealMat forward = RealMat::Zero(count + 1, count + 1);
    RealMat backward = RealMat::Zero(count + 1, count + 1);
    forward(0, 0) = RealT(1);
    backward(0, 0) = RealT(1);

    RealVec direct = RealVec::Zero(count + 1);
    for (Eigen::Index i = 0; i < count; ++i) {
      direct += feedforward[i] * backward.row(i).transpose();
      RealVec previous = RealVec::Zero(count + 1);
      previous.tail(count) = backward_basis.row(i).head(count).transpose();
      backward.row(i + 1) = (previous - kb[i] * forward.row(i).transpose()).transpose();
      forward.row(i + 1) = forward.row(i) - kf[i] * previous.transpose();
    }
    backward_basis = std::move(backward);
    return direct.head(count);
  }

  RealVec unnormalized_step(RealT x, RealT desired) {
    const Eigen::Index count = this->n_weights;
    const RealT lam = qc(lambda);
    RealVec ef = RealVec::Zero(count + 1);
    RealVec eb = ef;
    RealVec error = ef;
    RealVec conversion = RealVec::Ones(count + 1);
    RealVec energy_f = RealVec::Zero(count + 1);
    RealVec energy_b = energy_f;
    RealVec correlation(count);
    RealVec desired_correlation(count);
    RealVec kf(count);
    RealVec kb(count);
    RealVec feedforward(count);

    ef[0] = x;
    eb[0] = x;
    error[0] = desired;
    const RealT init_energy = qs(x * x + lam * xi_f[0]);
    energy_f[0] = init_energy;
    energy_b[0] = init_energy;

    for (Eigen::Index i = 0; i < count; ++i) {
      const RealT old_gamma = positive(gamma[i], true);
      const RealT current_gamma = positive(conversion[i], true);

      if (method == Method::Prior) {
        correlation[i] = lam * delta[i] + old_gamma * backward_error[i] * ef[i];
        conversion[i + 1] = conversion[i] - current_gamma * current_gamma * eb[i] * eb[i] / positive(energy_b[i]);
        eb[i + 1] = backward_error[i] - backward_reflection[i] * ef[i];
        ef[i + 1] = ef[i] - forward_reflection[i] * backward_error[i];
        kf[i] = correlation[i] / positive(xi_b[i]);
        kb[i] = correlation[i] / positive(energy_f[i]);
        desired_correlation[i] = lam * delta_d[i] + current_gamma * eb[i] * error[i];
        error[i + 1] = error[i] - lattice_weights[i] * eb[i];
        feedforward[i] = desired_correlation[i] / positive(energy_b[i]);
      } else {
        const RealT prediction = backward_error[i] * ef[i] / old_gamma;
        correlation[i] = qs(lam * delta[i] + prediction);
        conversion[i + 1] = qc(conversion[i] - eb[i] * eb[i] / positive(energy_b[i]));

        if (method == Method::ErrorFeedback) {
          kf[i] =
              (gamma[i + 1] / old_gamma) * (forward_reflection[i] + prediction / (lam * positive(xi_b_previous[i])));
          kb[i] = (conversion[i + 1] / old_gamma) * (backward_reflection[i] + prediction / (lam * positive(xi_f[i])));
          feedforward[i] = (conversion[i + 1] / current_gamma) *
                           (lattice_weights[i] + error[i] * eb[i] / (current_gamma * lam * positive(xi_b[i])));
          desired_correlation[i] = RealT(0);
        } else {
          kf[i] = qc(correlation[i] / positive(xi_b[i]));
          kb[i] = qc(correlation[i] / positive(energy_f[i]));
          desired_correlation[i] = qs(lam * delta_d[i] + eb[i] * error[i] / current_gamma);
          feedforward[i] = qc(desired_correlation[i] / positive(energy_b[i]));
        }

        eb[i + 1] = qd(backward_error[i] - kb[i] * ef[i]);
        ef[i + 1] = qd(ef[i] - kf[i] * backward_error[i]);
        error[i + 1] = qd(error[i] - feedforward[i] * eb[i]);
      }

      energy_f[i + 1] = qs(energy_f[i] - correlation[i] * kf[i]);
      energy_b[i + 1] = qs(xi_b[i] - correlation[i] * kb[i]);
    }

    native_error = error[count];
    posterior_error = (method == Method::Prior) ? (native_error * conversion[count]) : native_error;
    RealVec direct = direct_coefficients(kf, kb, feedforward);

    delta = correlation;
    delta_d = desired_correlation;
    xi_b_previous = xi_b;
    xi_b = energy_b;
    xi_f = energy_f;
    gamma = conversion;
    backward_error = eb;
    forward_reflection = kf;
    backward_reflection = kb;
    lattice_weights = feedforward;
    return direct;
  }

  RealVec normalized_step(RealT x, RealT desired) {
    const Eigen::Index count = this->n_weights;
    sigma_x2 = lambda * sigma_x2 + x * x;
    sigma_d2 = lambda * sigma_d2 + desired * desired;
    const RealT sigma_x = std::sqrt(positive(sigma_x2));
    const RealT sigma_d = std::sqrt(positive(sigma_d2));

    RealVec ef = RealVec::Zero(count + 1);
    RealVec eb = ef;
    RealVec error = ef;
    RealVec correlation(count);
    RealVec desired_correlation(count);
    RealMat forward = RealMat::Zero(count + 1, count + 1);
    RealMat backward = forward;
    RealVec direct = RealVec::Zero(count + 1);

    ef[0] = x / sigma_x;
    eb[0] = ef[0];
    error[0] = desired / sigma_d;
    forward(0, 0) = RealT(1) / sigma_x;
    backward(0, 0) = forward(0, 0);

    RealT residual_energy = sigma_d2;
    RealT conversion = RealT(1);

    for (Eigen::Index i = 0; i < count; ++i) {
      const RealT root_previous = root_complement(backward_error[i]);
      const RealT root_forward = root_complement(ef[i]);
      correlation[i] = delta[i] * root_previous * root_forward + backward_error[i] * ef[i];

      const RealT root_delta = root_complement(correlation[i]);
      const RealT eta_f = RealT(1) / (root_delta * root_previous);
      const RealT eta_b = RealT(1) / (root_delta * root_forward);
      eb[i + 1] = eta_b * (backward_error[i] - correlation[i] * ef[i]);
      ef[i + 1] = eta_f * (ef[i] - correlation[i] * backward_error[i]);

      RealVec previous = RealVec::Zero(count + 1);
      previous.tail(count) = backward_basis.row(i).head(count).transpose();
      backward.row(i + 1) = (eta_b * (previous - correlation[i] * forward.row(i).transpose())).transpose();
      forward.row(i + 1) = eta_f * (forward.row(i) - correlation[i] * previous.transpose());

      const RealT root_backward = root_complement(eb[i]);
      desired_correlation[i] = delta_d[i] * root_backward * root_complement(error[i]) + error[i] * eb[i];
      const RealT root_desired = root_complement(desired_correlation[i]);
      const RealT eta_d = RealT(1) / (root_backward * root_desired);
      error[i + 1] = eta_d * (error[i] - desired_correlation[i] * eb[i]);
      direct = (eta_d * (direct + desired_correlation[i] * backward.row(i).transpose())).eval();
      residual_energy *= root_desired * root_desired;
      conversion *= root_backward * root_backward;
    }

    normalized_error = error[count];
    native_error = normalized_error;
    const RealT scale = std::sqrt(std::max(residual_energy * conversion, this->eps));
    posterior_error = native_error * scale;
    direct *= scale;

    delta = correlation;
    delta_d = desired_correlation;
    backward_error = eb;
    backward_basis = backward;
    return direct.head(count);
  }

  Method method;
  std::string type_name;
  RealT lambda = RealT(0.99);
  RealT epsilon = RealT(0.1);
  bool check_history = true;
  RealVec delta;
  RealVec delta_d;
  RealVec xi_f;
  RealVec xi_b;
  RealVec xi_b_previous;
  RealVec gamma;
  RealVec backward_error;
  RealVec forward_reflection;
  RealVec backward_reflection;
  RealVec lattice_weights;
  RealMat backward_basis;
  WorkVec previous_input;
  RealT sigma_x2 = RealT(0.1);
  RealT sigma_d2 = RealT(0.1);
  RealT native_error = RealT(0);
  RealT normalized_error = RealT(0);
  RealT posterior_error = RealT(0);
  AdaptiveQuantizer<RealT> data_quantizer{16, 12};
  AdaptiveQuantizer<RealT> coef_quantizer{16, 13};
  AdaptiveQuantizer<RealT> state_quantizer{32, 12};
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class NormalizedLatticeRLSOptimizer : public LatticeRLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LatticeRLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit NormalizedLatticeRLSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::Normalized, "normalized_lattice_rls") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class ErrorFeedbackLatticeRLSOptimizer : public LatticeRLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LatticeRLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit ErrorFeedbackLatticeRLSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::ErrorFeedback, "error_feedback_lattice_rls") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class APrioriLatticeRLSOptimizer : public LatticeRLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LatticeRLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit APrioriLatticeRLSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::Prior, "apriori_lattice_rls") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class QuantizedLatticeRLSOptimizer : public LatticeRLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LatticeRLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit QuantizedLatticeRLSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::Quantized, "quantized_lattice_rls") {}
};

} // namespace adptsysc
