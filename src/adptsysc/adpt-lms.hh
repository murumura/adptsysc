#pragma once

#include <adptsysc/adpt-optimizer-base.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class LMSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using WorkMat = typename Base::WorkMat;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  struct AnalysisInfo {
    bool is_stable = false;
    RealT mu_max = 0;
    RealT mu_trace = 0;
    RealT theor_misadj = 0;
    RealT mu_conservative = 0;
    RealT mu_aggressive = 0;
  };

  explicit LMSOptimizer(const json &params = json::object()) : LMSOptimizer(params, Method::LMS, "lms") {}

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    WorkVec x = this->check_step(state, weights, coeffs);

    if (method == Method::Quantized) {
      quantized_update(state, x, weights);
    } else {
      const WorkT error = WorkT(state.d) - weights.dot(x);
      this->last_error = error;

      WorkVec direction = x;
      WorkT correction = Eigen::numext::conj(error);

      const bool uses_sign_error = (method == Method::SignError) || (method == Method::SignSign) || (method == Method::DualSign);
      if (uses_sign_error) {
        correction = get_scalar_sign(error, this->eps);
      }

      const bool uses_sign_data = (method == Method::SignData) || (method == Method::SignSign);
      if (uses_sign_data) {
        direction = get_vector_sign(x, this->eps);
      }

      const bool uses_dual_sign_gain = (method == Method::DualSign) && (std::abs(error) > rho);
      if (uses_dual_sign_gain) {
        correction *= epsilon_gain;
      }

      if (method == Method::PowerOfTwo) {
        correction = p2e(error);
      }

      weights *= leakage;
      weights.noalias() += (gradient_scale * this->mu * correction) * direction;
    }

    this->finish_step(weights, coeffs, this->mu != RealT(0));
  }

  WorkT p2e(const WorkT &error) const {
    const RealT magnitude = std::abs(error);
    const WorkT phase = get_scalar_sign(error, this->eps);
    if (magnitude >= RealT(1)) {
      return phase;
    }
    const RealT lower_threshold = std::ldexp(RealT(1), 1 - bd);
    if (magnitude >= lower_threshold) {
      return std::exp2(std::floor(std::log2(magnitude))) * phase;
    }
    return tau_floor * phase;
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_scale = adaptive_detail::real_param(params, "gradient_scale", gradient_scale);
    const RealT next_leakage = adaptive_detail::real_param(params, "leakage", leakage);
    const RealT next_rho = adaptive_detail::real_param(params, "rho", rho);
    const RealT next_gain = adaptive_detail::real_param(params, "epsilon", epsilon_gain);
    const RealT next_floor = adaptive_detail::real_param(params, "tau", tau_floor);
    const int next_bd = params.value("bd", bd);
    const int next_bits = params.value("q_total_bits", quantizer.bits());
    const int next_frac = params.value("q_frac_bits", quantizer.fractional_bits());
    const std::string next_mode = params.value("q_inner_mode", q_inner_mode);
    AdaptiveQuantizer<RealT> next_quantizer(next_bits, next_frac);

    const bool valid_leakage = (next_leakage > 0) && (next_leakage <= 1);
    const bool valid_nonnegative = (next_rho >= 0) && (next_gain >= 0) && (next_floor >= 0);
    const bool valid_bd = (next_bd > 0) && (next_bd <= 1024);
    const bool valid_inner_mode = (next_mode == "after_add") || (next_mode == "after_product");

    require_arg(next_scale > 0, "gradient_scale must be positive");
    require_arg(valid_leakage, "leakage must lie in (0,1]");
    require_arg(valid_nonnegative, "rho, epsilon and tau must be nonnegative");
    require_arg(valid_bd, "bd must lie in [1,1024]");
    require_arg(valid_inner_mode, "invalid q_inner_mode");

    const bool next_store = params.value("q_store_inputs", q_store_inputs);

    this->apply_step_params(common);
    gradient_scale = next_scale;
    leakage = next_leakage;
    rho = next_rho;
    epsilon_gain = next_gain;
    tau_floor = next_floor;
    bd = next_bd;
    quantizer = next_quantizer;
    q_inner_mode = next_mode;
    q_store_inputs = next_store;
  }

  json get_hyperparams() const override {
    json result = {
        {"otype", type_name}, {"mu", this->mu},
        {"eps", this->eps},   {"gradient_scale", gradient_scale},
        {"leakage", leakage}, {"n_weights", this->n_weights},
    };
    if (method == Method::DualSign) {
      result.update({
          {"rho", rho},
          {"epsilon", epsilon_gain},
      });
    }
    if (method == Method::PowerOfTwo) {
      result.update({
          {"bd", bd},
          {"tau", tau_floor},
      });
    }
    if (method == Method::Quantized) {
      result.update({
          {"q_total_bits", quantizer.bits()},
          {"q_frac_bits", quantizer.fractional_bits()},
          {"q_inner_mode", q_inner_mode},
          {"q_store_inputs", q_store_inputs},
      });
    }
    return result;
  }

  AnalysisInfo analyze(const WorkMat *correlation = nullptr) const {
    if (method != Method::LMS) {
      throw std::logic_error("linear LMS analysis does not apply to sign or quantized update rules");
    }
    AnalysisInfo result;
    if (!correlation || correlation->rows() == 0) {
      return result;
    }

    const bool is_square_finite = (correlation->rows() == correlation->cols()) && correlation->allFinite();
    require_arg(is_square_finite, "correlation must be a finite square matrix");

    const RealT herm_tol = std::sqrt(std::numeric_limits<RealT>::epsilon());
    require_arg(correlation->isApprox(correlation->adjoint(), herm_tol), "correlation must be Hermitian");

    Eigen::SelfAdjointEigenSolver<WorkMat> solver(*correlation);
    const bool valid_spectrum = (solver.info() == Eigen::Success) && (solver.eigenvalues().minCoeff() >= -this->eps);
    require_arg(valid_spectrum, "correlation must be positive semidefinite Hermitian");

    const RealT maximum = solver.eigenvalues().maxCoeff();
    const RealT trace = std::real(correlation->trace());
    if (maximum <= this->eps || trace <= this->eps) {
      return result;
    }

    result.mu_max = (RealT(1) + leakage) / (gradient_scale * maximum);
    result.mu_trace = RealT(1) / trace;
    result.is_stable = (this->mu > 0) && (this->mu < result.mu_max);

    const RealT ratio = gradient_scale * this->mu * trace / RealT(2);
    result.theor_misadj = (ratio < 1) ? (ratio / (RealT(1) - ratio)) : std::numeric_limits<RealT>::infinity();
    if (leakage != RealT(1)) {
      result.theor_misadj = std::numeric_limits<RealT>::quiet_NaN();
    }

    result.mu_conservative = RealT(0.1) * result.mu_trace;
    result.mu_aggressive = RealT(0.5) * result.mu_trace;
    return result;
  }

protected:
  enum class Method {
    LMS,
    SignError,
    SignData,
    SignSign,
    DualSign,
    PowerOfTwo,
    Quantized,
  };

  LMSOptimizer(const json &params, Method method, std::string name) : method(method), type_name(std::move(name)) {
    if (method == Method::LMS && Eigen::NumTraits<WorkT>::IsComplex) {
      gradient_scale = RealT(1);
    }
    update_hyperparams(params);
  }

private:
  void quantized_update(const AFStepState<SampleT> &state, WorkVec &x, Eigen::Ref<WorkVec> weights) {
    weights = quantizer.matrix(weights);
    if (q_store_inputs) {
      x = quantizer.matrix(x);
    }

    WorkT output = WorkT(0);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      const WorkT product = Eigen::numext::conj(weights[i]) * x[i];
      if (q_inner_mode == "after_product") {
        output += quantizer.scalar(product);
      } else {
        output = quantizer.scalar(output + product);
      }
    }

    output = quantizer.scalar(output);
    const WorkT quantized_desired = quantizer.scalar(WorkT(state.d));
    const WorkT error = quantizer.scalar(quantized_desired - output);
    this->last_error = WorkT(state.d) - output;

    for (Eigen::Index i = 0; i < x.size(); ++i) {
      const WorkT raw_update = gradient_scale * this->mu * Eigen::numext::conj(error) * x[i];
      const WorkT update = quantizer.scalar(raw_update);
      weights[i] = quantizer.scalar(leakage * weights[i] + update);
    }
  }

  Method method;
  std::string type_name;
  RealT gradient_scale = RealT(2);
  RealT leakage = RealT(1);
  RealT rho = RealT(1);
  RealT epsilon_gain = RealT(2);
  RealT tau_floor = RealT(0);
  int bd = 8;
  AdaptiveQuantizer<RealT> quantizer;
  std::string q_inner_mode = "after_add";
  bool q_store_inputs = false;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SignErrorOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit SignErrorOptimizer(const json &params = json::object())
      : Base(params, Base::Method::SignError, "sign_error") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SignDataOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit SignDataOptimizer(const json &params = json::object()) : Base(params, Base::Method::SignData, "sign_data") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SignSignOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit SignSignOptimizer(const json &params = json::object()) : Base(params, Base::Method::SignSign, "sign_sign") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class DualSignOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit DualSignOptimizer(const json &params = json::object()) : Base(params, Base::Method::DualSign, "dual_sign") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class PowerOfTwoErrorOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit PowerOfTwoErrorOptimizer(const json &params = json::object())
      : Base(params, Base::Method::PowerOfTwo, "power_of_two_error") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class QuantizedLMSOptimizer : public LMSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = LMSOptimizer<SampleT, CoeffT, WorkT>;

  explicit QuantizedLMSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::Quantized, "quantized_lms") {}
};

template <typename RealT>
struct NLMSController {
  RealT gamma_u = RealT(0.95);
  RealT gamma_e = RealT(0.95);
  RealT sigma_v2 = RealT(0);
  RealT mu_max = RealT(1);
  RealT u_power = RealT(0);
  RealT e_power = RealT(0);

  void reset() {
    u_power = RealT(0);
    e_power = RealT(0);
  }

  RealT step(RealT input_power, RealT error_power, RealT eps) {
    u_power = gamma_u * u_power + (RealT(1) - gamma_u) * input_power;
    e_power = gamma_e * e_power + (RealT(1) - gamma_e) * error_power;
    const RealT scale = RealT(1) - sigma_v2 / std::max(e_power, eps);
    return mu_max * std::clamp(scale, RealT(0), RealT(1));
  }
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class NLMSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  explicit NLMSOptimizer(const json &params = json::object()) {
    this->mu = RealT(1);
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    controller.reset();
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    const WorkT error = WorkT(state.d) - weights.dot(x);
    this->last_error = error;

    const RealT energy = x.squaredNorm();
    RealT step = this->mu;
    if (controlled) {
      step = controller.step(energy, std::norm(error), this->eps);
    }

    const bool updated = (energy > 0) && (step > 0);
    if (updated) {
      const RealT norm_denom = std::max(tau + energy, this->eps);
      weights.noalias() += step * Eigen::numext::conj(error) * x / norm_denom;
    }

    this->finish_step(weights, coeffs, updated);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_tau = adaptive_detail::real_param(params, "tau", tau);
    const bool next_controlled = params.value("controller", controlled);

    auto next = controller;
    next.gamma_u = adaptive_detail::real_param(params, "gamma_u", next.gamma_u);
    next.gamma_e = adaptive_detail::real_param(params, "gamma_e", next.gamma_e);
    next.sigma_v2 = adaptive_detail::real_param(params, "sigma_v2", next.sigma_v2);
    next.mu_max = adaptive_detail::real_param(params, "mu_max", next.mu_max);

    const bool valid_memories = (next.gamma_u >= 0) && (next.gamma_u < 1) && (next.gamma_e >= 0) && (next.gamma_e < 1);
    const bool valid_bounds = (next.sigma_v2 >= 0) && (next.mu_max >= 0) && (next.mu_max <= 2);

    require_arg(next_tau >= 0, "tau must be nonnegative");
    require_arg(valid_memories, "controller memories must lie in [0,1)");
    require_arg(valid_bounds, "controller noise variance must be nonnegative and mu_max must lie in [0,2]");

    this->apply_step_params(common);
    tau = next_tau;
    controlled = next_controlled;
    controller = next;
  }

  json get_hyperparams() const override {
    return {
        {"otype", "nlms"},
        {"mu", this->mu},
        {"eps", this->eps},
        {"tau", tau},
        {"controller", controlled},
        {"gamma_u", controller.gamma_u},
        {"gamma_e", controller.gamma_e},
        {"sigma_v2", controller.sigma_v2},
        {"mu_max", controller.mu_max},
        {"n_weights", this->n_weights},
    };
  }

protected:
  json save_state() const override {
    return {
        {"u_power", controller.u_power},
        {"e_power", controller.e_power},
    };
  }

  void restore_state(const json &saved) override {
    const RealT u = adaptive_detail::real_param(saved, "u_power", RealT(0));
    const RealT e = adaptive_detail::real_param(saved, "e_power", RealT(0));
    require_arg(u >= 0 && e >= 0, "controller checkpoint powers must be nonnegative");
    controller.u_power = u;
    controller.e_power = e;
  }

private:
  RealT tau = RealT(1e-3);
  bool controlled = false;
  NLMSController<RealT> controller;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class TransformDomainOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using RealVec = typename Base::RealVec;
  using Complex = std::complex<RealT>;
  using ComplexVec = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
  using ComplexMat = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic>;
  using Base::allocate;

  explicit TransformDomainOptimizer(const json &params = json::object()) {
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    const Eigen::Index count = this->n_weights;
    power = RealVec::Constant(count, init_power);
    transform.resize(count, count);

    const RealT pi = std::acos(RealT(-1));
    const RealT inv_sqrt_n = RealT(1) / std::sqrt(RealT(count));

    for (Eigen::Index k = 0; k < count; ++k) {
      const RealT dct_scale = std::sqrt((k == 0 ? RealT(1) : RealT(2)) / RealT(count));
      for (Eigen::Index n = 0; n < count; ++n) {
        if (matrix == "dft") {
          const RealT angle = -RealT(2) * pi * RealT(k) * RealT(n) / RealT(count);
          transform(k, n) = std::polar(inv_sqrt_n, angle);
        } else {
          const RealT angle = pi * RealT(k) * (RealT(n) + RealT(0.5)) / RealT(count);
          transform(k, n) = dct_scale * std::cos(angle);
        }
      }
    }
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    const WorkT error = WorkT(state.d) - weights.dot(x);
    this->last_error = error;

    const ComplexVec transformed = transform * x.template cast<Complex>();
    power = (RealT(1) - alpha) * power + alpha * transformed.cwiseAbs2();

    ComplexVec update = transformed;
    for (Eigen::Index i = 0; i < update.size(); ++i) {
      const RealT denom = std::max(gamma + power[i], this->eps);
      update[i] *= gradient_scale * this->mu * Complex(Eigen::numext::conj(error)) / denom;
    }

    const ComplexVec direct_update = transform.adjoint() * update;
    if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
      weights += direct_update;
    } else {
      weights += direct_update.real();
    }

    this->finish_step(weights, coeffs, this->mu > 0);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_alpha = adaptive_detail::real_param(params, "alpha", alpha);
    const RealT next_gamma = adaptive_detail::real_param(params, "gamma", gamma);
    const RealT next_power = adaptive_detail::real_param(params, "init_power", init_power);
    const RealT next_scale = adaptive_detail::real_param(params, "gradient_scale", gradient_scale);
    const std::string next_matrix = to_lower(params.value("matrix", matrix));

    const bool valid_alpha = (next_alpha >= 0) && (next_alpha <= 1);
    const bool valid_positive = (next_gamma >= 0) && (next_power > 0) && (next_scale > 0);
    const bool valid_matrix = (next_matrix == "dct") || (next_matrix == "dft");

    require_arg(valid_alpha, "alpha must lie in [0,1]");
    require_arg(valid_positive, "gamma must be nonnegative; init_power and gradient_scale must be positive");
    require_arg(valid_matrix, "matrix must be dct or dft");

    const bool restart = (matrix != next_matrix) || (init_power != next_power);
    this->apply_step_params(common);
    alpha = next_alpha;
    gamma = next_gamma;
    init_power = next_power;
    gradient_scale = next_scale;
    matrix = next_matrix;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    return {
        {"otype", "transform_domain"},
        {"mu", this->mu},
        {"eps", this->eps},
        {"matrix", matrix},
        {"alpha", alpha},
        {"gamma", gamma},
        {"init_power", init_power},
        {"gradient_scale", gradient_scale},
        {"n_weights", this->n_weights},
    };
  }

protected:
  json save_state() const override {
    return {
        {"power", adaptive_detail::matrix_json(power)},
    };
  }

  void restore_state(const json &saved) override {
    auto value = adaptive_detail::matrix_value<RealVec>(saved.at("power"), this->n_weights, 1);
    require_arg(value.minCoeff() >= 0, "transform checkpoint powers must be nonnegative");
    power = value;
  }

private:
  std::string matrix = "dct";
  RealT alpha = RealT(0.01);
  RealT gamma = RealT(1e-8);
  RealT init_power = RealT(1);
  RealT gradient_scale = RealT(2);
  RealVec power;
  ComplexMat transform;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class LMSNewtonOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using WorkMat = typename Base::WorkMat;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  explicit LMSNewtonOptimizer(const json &params = json::object()) {
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    R_hat = delta * WorkMat::Identity(this->n_weights, this->n_weights);
    R_hat_inv = WorkMat::Identity(this->n_weights, this->n_weights) / delta;
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    const WorkT error = WorkT(state.d) - weights.dot(x);
    this->last_error = error;

    // Keep the uploaded smoothing-alpha convention; an explicit forgetting mode is also available.
    const RealT forgetting = (alpha_mode == "smoothing") ? (RealT(1) - alpha) : alpha;
    if (forgetting < RealT(1)) {
      R_hat = (forgetting * R_hat + (RealT(1) - forgetting) * x * x.adjoint()).eval();
      R_hat = ((R_hat + R_hat.adjoint()) / RealT(2)).eval();

      const WorkVec projected = R_hat_inv * x;
      const RealT denominator = forgetting / (RealT(1) - forgetting) + std::real(x.dot(projected));
      const RealT avg_trace = std::real(R_hat.trace()) / RealT(x.size());
      const RealT scale = std::max(RealT(1), avg_trace);
      const RealT loading = std::max({
          diagonal_loading,
          this->eps * scale,
          RealT(100) * std::numeric_limits<RealT>::epsilon() * scale,
      });

      bool stable = (denominator > 0) && std::isfinite(denominator);
      WorkMat next;
      if (stable) {
        next = (R_hat_inv - projected * projected.adjoint() / denominator) / forgetting;
        next = ((next + next.adjoint()) / RealT(2)).eval();

        const bool is_finite = next.allFinite();
        const bool has_positive_diag = (next.diagonal().real().minCoeff() > 0);
        const bool is_bounded = (next.cwiseAbs().maxCoeff() <= (RealT(1) / loading));
        stable = is_finite && has_positive_diag && is_bounded;

        if (stable) {
          const RealT residual = (R_hat * (next * x) - x).norm();
          const RealT residual_limit =
              RealT(10) * std::sqrt(std::numeric_limits<RealT>::epsilon()) * (RealT(1) + x.norm());
          stable = (residual <= residual_limit);
        }
      }

      if (!stable || diagonal_loading > 0) {
        // The EMA covariance is an independent numerical anchor when inverse updates lose precision.
        WorkMat conditioned = R_hat;
        conditioned.diagonal().array() += WorkT(loading);
        const auto factor = conditioned.ldlt();
        const bool factor_ok = (factor.info() == Eigen::Success) && factor.isPositive();
        require_runtime(factor_ok, "Newton covariance factorization failed");
        next = factor.solve(WorkMat::Identity(x.size(), x.size()));
      }

      R_hat_inv = std::move(next);
    }

    weights.noalias() += RealT(2) * this->mu * Eigen::numext::conj(error) * (R_hat_inv * x);
    this->finish_step(weights, coeffs, this->mu > 0);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_alpha = adaptive_detail::real_param(params, "alpha", alpha);
    const RealT next_delta = adaptive_detail::real_param(params, "delta", delta);
    const RealT next_loading = adaptive_detail::real_param(params, "diagonal_loading", diagonal_loading);
    const std::string next_mode = params.value("alpha_mode", alpha_mode);

    const bool valid_mode = (next_mode == "smoothing") || (next_mode == "forgetting");
    require_arg(valid_mode, "invalid Newton alpha_mode");

    const bool is_valid_smoothing = (next_mode == "smoothing") && (next_alpha >= 0) && (next_alpha < 1);
    const bool is_valid_forgetting = (next_mode == "forgetting") && (next_alpha > 0) && (next_alpha <= 1);
    const bool has_valid_memory = is_valid_smoothing || is_valid_forgetting;

    require_arg((next_delta > 0) && (next_loading >= 0) && has_valid_memory,
                "Newton requires positive delta and an admissible covariance memory");

    const bool restart = (next_delta != delta);
    this->apply_step_params(common);
    alpha = next_alpha;
    delta = next_delta;
    alpha_mode = next_mode;
    diagonal_loading = next_loading;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    return {
        {"otype", "lms_newton"},
        {"mu", this->mu},
        {"eps", this->eps},
        {"alpha", alpha},
        {"alpha_mode", alpha_mode},
        {"delta", delta},
        {"diagonal_loading", diagonal_loading},
        {"n_weights", this->n_weights},
    };
  }

  const WorkMat &get_inverse_covariance() const {
    return R_hat_inv;
  }

protected:
  json save_state() const override {
    return {
        {"inverse_covariance", adaptive_detail::matrix_json(R_hat_inv)},
        {"covariance", adaptive_detail::matrix_json(R_hat)},
    };
  }

  void restore_state(const json &saved) override {
    R_hat_inv =
        adaptive_detail::matrix_value<WorkMat>(saved.at("inverse_covariance"), this->n_weights, this->n_weights);
    R_hat = adaptive_detail::matrix_value<WorkMat>(saved.at("covariance"), this->n_weights, this->n_weights);
  }

private:
  std::string alpha_mode = "smoothing";
  RealT alpha = RealT(0.99);
  RealT delta = RealT(1e-2);
  RealT diagonal_loading = RealT(0);
  WorkMat R_hat;
  WorkMat R_hat_inv;
};

} // namespace adptsysc