#pragma once

#include <adptsysc/adpt-optimizer-base.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class RLSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using WorkMat = typename Base::WorkMat;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  struct AnalysisInfo {
    bool is_stable = false;
    RealT eff_mem = 0;
    RealT theor_misadj = 0;
    RealT P_cond_num = 0;
    RealT lam_slow = RealT(0.995);
    RealT lam_fast = RealT(0.98);
  };

  explicit RLSOptimizer(const json &params = json::object()) : RLSOptimizer(params, Method::Conventional, "rls") {}

  void reset() override {
    Base::reset();
    S_D = WorkMat::Identity(this->n_weights, this->n_weights) / delta;
    if (method == Method::Quantized) {
      S_D = quantizer.matrix(S_D);
    }
  }

  RealT get_step_size() const override {
    return lambda;
  }

  void set_step_size(RealT value) override {
    update_hyperparams({{"lambda", value}});
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    WorkVec x = this->check_step(state, weights, coeffs);
    const bool is_quantized = (method == Method::Quantized);

    if (is_quantized) {
      weights = quantizer.matrix(weights);
      if (q_store_inputs) {
        x = quantizer.matrix(x);
      }
    }

    WorkT output = weights.dot(x);
    if (is_quantized) {
      output = quantizer.scalar(output);
    }

    const WorkT physical_error = WorkT(state.d) - output;
    WorkT error = physical_error;
    if (is_quantized) {
      const WorkT quantized_desired = quantizer.scalar(WorkT(state.d));
      error = quantizer.scalar(quantized_desired - output);
    }
    this->last_error = physical_error;

    const WorkVec projected = S_D * x;
    const RealT denominator = lambda + std::real(x.dot(projected));
    require_arg((denominator > 0) && std::isfinite(denominator), "invalid RLS denominator");

    WorkVec gain = projected / std::max(denominator, this->eps);
    if (is_quantized) {
      gain = quantizer.matrix(gain);
    }

    const WorkVec increment = gain * Eigen::numext::conj(error);
    weights += is_quantized ? quantizer.matrix(increment) : increment;

    WorkMat next;
    if (method == Method::Alternate) {
      const WorkMat predicted = S_D / lambda;
      const WorkVec p = predicted * x;
      const RealT alt_denom = RealT(1) + std::real(x.dot(p));
      next = predicted - p * (x.adjoint() * predicted) / alt_denom;
    } else {
      // Evaluate before assigning to S_D: the expression reads S_D on both sides.
      next = (S_D - gain * (x.adjoint() * S_D)) / lambda;
    }

    if (is_quantized) {
      next = quantizer.matrix(next);
      weights = quantizer.matrix(weights);
    }

    S_D = ((next + next.adjoint()) / RealT(2)).eval();
    require_runtime(S_D.allFinite(), "RLS inverse covariance became nonfinite");

    this->finish_step(weights, coeffs);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    RealT next_lambda = adaptive_detail::real_param(params, "lambda", lambda);
    next_lambda = adaptive_detail::real_param(params, "lam", next_lambda);
    const RealT next_delta = adaptive_detail::real_param(params, "delta", delta);
    const AdaptiveQuantizer<RealT> next_quantizer(params.value("q_total_bits", quantizer.bits()),
                                                  params.value("q_frac_bits", quantizer.fractional_bits()));
    const bool next_store = params.value("q_store_inputs", q_store_inputs);

    const bool valid_rls_params = (next_lambda > 0) && (next_lambda <= 1) && (next_delta > 0);
    require_arg(valid_rls_params, "RLS requires 0 < lambda <= 1 and delta > 0");

    if (method == Method::Quantized) {
      const RealT quantized_init = next_quantizer.real(RealT(1) / next_delta);
      require_arg(quantized_init > 0, "quantized inverse-covariance initialization must remain positive");
    }

    const bool restart = (next_delta != delta) || (next_quantizer != quantizer);
    this->apply_step_params(common);
    lambda = next_lambda;
    delta = next_delta;
    quantizer = next_quantizer;
    q_store_inputs = next_store;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    json result = {
        {"otype", type_name}, {"lambda", lambda}, {"delta", delta}, {"eps", this->eps}, {"n_weights", this->n_weights},
    };
    if (method == Method::Quantized) {
      result.update({
          {"q_total_bits", quantizer.bits()},
          {"q_frac_bits", quantizer.fractional_bits()},
          {"q_store_inputs", q_store_inputs},
      });
    }
    return result;
  }

  AnalysisInfo analyze(const WorkMat *correlation = nullptr) const {
    AnalysisInfo result;
    result.is_stable = (lambda > 0) && (lambda <= 1);
    result.eff_mem = (lambda < 1) ? (RealT(1) / (RealT(1) - lambda)) : std::numeric_limits<RealT>::infinity();

    const Eigen::Index count = correlation ? correlation->rows() : Eigen::Index(this->n_weights);
    if (correlation) {
      const bool is_square_finite = (correlation->rows() == correlation->cols()) && correlation->allFinite();
      require_arg(is_square_finite, "correlation must be a finite square matrix");
    }

    // First-order stationary RLS misadjustment depends on model dimension, not input-power units.
    result.theor_misadj = RealT(count) * (RealT(1) - lambda) / (RealT(1) + lambda);
    if (S_D.size() != 0) {
      Eigen::SelfAdjointEigenSolver<WorkMat> solver(S_D);
      const bool valid_eigs = (solver.info() == Eigen::Success) && (solver.eigenvalues().minCoeff() > 0);
      if (valid_eigs) {
        result.P_cond_num = solver.eigenvalues().maxCoeff() / solver.eigenvalues().minCoeff();
      } else {
        result.P_cond_num = std::numeric_limits<RealT>::infinity();
      }
    }
    return result;
  }

  const WorkMat &get_inverse_covariance() const {
    return S_D;
  }

protected:
  enum class Method {
    Conventional,
    Alternate,
    Quantized,
  };

  RLSOptimizer(const json &params, Method method, std::string name) : method(method), type_name(std::move(name)) {
    if (method == Method::Quantized) {
      delta = RealT(0.5);
    }
    update_hyperparams(params);
  }

  json save_state() const override {
    return {
        {"inverse_covariance", adaptive_detail::matrix_json(S_D)},
    };
  }

  void restore_state(const json &saved) override {
    const WorkMat value =
        adaptive_detail::matrix_value<WorkMat>(saved.at("inverse_covariance"), this->n_weights, this->n_weights);
    require_arg(value.isApprox(value.adjoint(), RealT(1e-5)), "RLS checkpoint must be Hermitian");
    S_D = value;
  }

private:
  Method method;
  std::string type_name;
  RealT lambda = RealT(0.99);
  RealT delta = RealT(1e-2);
  WorkMat S_D;
  AdaptiveQuantizer<RealT> quantizer;
  bool q_store_inputs = false;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class RLSAltOptimizer : public RLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = RLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit RLSAltOptimizer(const json &params = json::object()) : Base(params, Base::Method::Alternate, "rls_alt") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class QuantizedRLSOptimizer : public RLSOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = RLSOptimizer<SampleT, CoeffT, WorkT>;

  explicit QuantizedRLSOptimizer(const json &params = json::object())
      : Base(params, Base::Method::Quantized, "quantized_rls") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class QRRLSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using WorkMat = typename Base::WorkMat;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  explicit QRRLSOptimizer(const json &params = json::object()) {
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    upper = std::sqrt(delta) * WorkMat::Identity(this->n_weights, this->n_weights);
    transformed_desired = WorkVec::Zero(this->n_weights);
    initialized = false;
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
    this->last_error = WorkT(state.d) - weights.dot(x);

    if (!initialized) {
      transformed_desired = upper * weights;
      initialized = true;
    }

    const RealT forget_root = std::sqrt(lambda);
    upper *= forget_root;
    transformed_desired *= forget_root;

    WorkVec row = x.conjugate();
    WorkT desired = Eigen::numext::conj(WorkT(state.d));

    // Complex Givens rotations update the triangular information factor in O(M^2).
    for (Eigen::Index j = 0; j < x.size(); ++j) {
      const WorkT a = upper(j, j);
      const WorkT b = row[j];
      if (std::abs(b) == 0) {
        continue;
      }

      const RealT abs_a = std::abs(a);
      const RealT abs_b = std::abs(b);
      const RealT length = std::hypot(abs_a, abs_b);
      const WorkT phase = (abs_a > 0) ? (a / abs_a) : WorkT(1);
      const RealT cosine = abs_a / length;
      const WorkT sine = phase * Eigen::numext::conj(b) / length;

      for (Eigen::Index k = j; k < x.size(); ++k) {
        const WorkT previous = upper(j, k);
        upper(j, k) = cosine * previous + sine * row[k];
        row[k] = -Eigen::numext::conj(sine) * previous + cosine * row[k];
      }

      const WorkT previous_desired = transformed_desired[j];
      transformed_desired[j] = cosine * previous_desired + sine * desired;
      desired = -Eigen::numext::conj(sine) * previous_desired + cosine * desired;
    }

    weights = upper.template triangularView<Eigen::Upper>().solve(transformed_desired);
    this->finish_step(weights, coeffs);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    RealT next_lambda = adaptive_detail::real_param(params, "lambda", lambda);
    next_lambda = adaptive_detail::real_param(params, "lam", next_lambda);
    const RealT next_delta = adaptive_detail::real_param(params, "delta", delta);

    const bool valid_params = (next_lambda > 0) && (next_lambda <= 1) && (next_delta > 0);
    require_arg(valid_params, "QR-RLS requires 0 < lambda <= 1 and delta > 0");

    const bool restart = (next_delta != delta);
    this->apply_step_params(common);
    lambda = next_lambda;
    delta = next_delta;

    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    return {
        {"otype", "qr_rls"}, {"lambda", lambda}, {"delta", delta}, {"eps", this->eps}, {"n_weights", this->n_weights},
    };
  }

protected:
  json save_state() const override {
    return {
        {"upper", adaptive_detail::matrix_json(upper)},
        {"desired", adaptive_detail::matrix_json(transformed_desired)},
        {"initialized", initialized},
    };
  }

  void restore_state(const json &saved) override {
    upper = adaptive_detail::matrix_value<WorkMat>(saved.at("upper"), this->n_weights, this->n_weights);
    transformed_desired = adaptive_detail::matrix_value<WorkVec>(saved.at("desired"), this->n_weights, 1);
    initialized = saved.at("initialized").get<bool>();

    const bool non_singular = (upper.diagonal().cwiseAbs().minCoeff() > 0);
    require_arg(non_singular, "QR checkpoint has a singular factor");
  }

private:
  RealT lambda = RealT(0.99);
  RealT delta = RealT(1e-2);
  WorkMat upper;
  WorkVec transformed_desired;
  bool initialized = false;
};

} // namespace adptsysc