#pragma once

#include <adptsysc/adpt-adaptive-common.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class AdaptiveOptimizer : public ObjectWithMutableHyperparams {
public:
  using SampleVec = Eigen::Matrix<SampleT, Eigen::Dynamic, 1>;
  using WorkVec = Eigen::Matrix<WorkT, Eigen::Dynamic, 1>;
  using WorkMat = Eigen::Matrix<WorkT, Eigen::Dynamic, Eigen::Dynamic>;
  using CoeffVec = Eigen::Matrix<CoeffT, Eigen::Dynamic, 1>;
  using RealT = typename Eigen::NumTraits<WorkT>::Real;
  using RealVec = Eigen::Matrix<RealT, Eigen::Dynamic, 1>;

  using DataVec = WorkVec;
  using DataMatrix = WorkMat;
  using AccVec = WorkVec;
  using ParamVec = CoeffVec;

  static_assert(std::is_floating_point_v<RealT>, "WorkT must have a floating-point real component");
  static_assert(!Eigen::NumTraits<SampleT>::IsComplex || Eigen::NumTraits<WorkT>::IsComplex,
                "complex samples require a complex WorkT");

  ~AdaptiveOptimizer() override = default;

  virtual void allocate(std::size_t count) {
    const auto max_dim = static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() / 2);
    const bool valid_count = (count > 0) && (count <= max_dim);
    require_arg(valid_count, "n_weights must be a positive supported dimension");

    n_weights = count;
    reset();
  }

  virtual void allocate(const std::shared_ptr<ParametricObject<CoeffT>> &target) {
    require_arg(static_cast<bool>(target), "optimizer target must not be null");
    allocate(target->n_params());
  }

  virtual void reset() {
    n_iters = 0;
    n_updates = 0;
    last_error = WorkT(0);
  }

  virtual std::size_t get_n_iterations() const {
    return n_iters;
  }

  virtual std::size_t get_n_weights() const {
    return n_weights;
  }

  virtual RealT get_step_size() const {
    return mu;
  }

  virtual void set_step_size(RealT value) {
    update_hyperparams({{"mu", value}});
  }

  std::size_t get_n_updates() const {
    return n_updates;
  }

  RealT get_update_rate() const {
    if (n_iters == 0) {
      return RealT(0);
    }
    return RealT(n_updates) / RealT(n_iters);
  }

  WorkT get_last_error() const {
    return last_error;
  }

  virtual void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> train_weights,
                           Eigen::Ref<CoeffVec> *coeffs = nullptr) = 0;

  virtual json serialize() const {
    return {
        {"version", 1},
        {"hyperparams", get_hyperparams()},
        {"n_weights", n_weights},
        {"n_iterations", n_iters},
        {"n_updates", n_updates},
        {"last_error", adaptive_detail::scalar_json(last_error)},
        {"state", n_weights == 0 ? json(nullptr) : save_state()},
    };
  }

  virtual void deserialize(const json &saved) {
    require_arg(saved.at("version") == 1, "unsupported optimizer checkpoint version");

    const auto &config = saved.at("hyperparams");
    const bool matching_type = (config.at("otype") == get_hyperparams().at("otype"));
    require_arg(matching_type, "optimizer checkpoint type mismatch");

    const auto count = adaptive_detail::size_param(saved, "n_weights", 0);
    const auto iterations = adaptive_detail::size_param(saved, "n_iterations", 0);
    const auto updates = adaptive_detail::size_param(saved, "n_updates", 0);

    const bool valid_counts = (updates <= iterations) && ((count > 0) || (iterations == 0));
    require_arg(valid_counts, "invalid checkpoint iteration counts");

    const WorkT error = adaptive_detail::scalar_value<WorkT>(saved.at("last_error"));
    update_hyperparams(config);

    if (count == 0) {
      n_weights = 0;
      reset();
      return;
    }

    allocate(count);
    restore_state(saved.at("state"));
    n_iters = iterations;
    n_updates = updates;
    last_error = error;
  }

protected:
  struct StepParams {
    RealT mu;
    RealT eps;
  };

  StepParams read_step_params(const json &params) const {
    require_arg(params.is_object(), "hyperparameters must be a JSON object");
    StepParams next{
        adaptive_detail::real_param(params, "mu", mu),
        adaptive_detail::real_param(params, "eps", eps),
    };
    require_arg(next.mu >= RealT(0), "mu must be nonnegative");
    require_arg(next.eps > RealT(0), "eps must be positive");
    return next;
  }

  void apply_step_params(const StepParams &next) {
    mu = next.mu;
    eps = next.eps;
  }

  WorkVec check_step(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                     Eigen::Ref<CoeffVec> *coeffs) const {
    require_arg(n_weights > 0, "allocate the optimizer before step_update");

    const bool matching_input_size = (state.x.size() == Eigen::Index(n_weights));
    const bool matching_weight_size = (weights.size() == state.x.size());
    require_arg(matching_input_size && matching_weight_size, "input and training weights must have n_weights elements");

    const bool matching_coeff_size = (!coeffs) || (coeffs->size() == weights.size());
    require_arg(matching_coeff_size, "deployed coefficient size mismatch");

    WorkVec input = state.x.template cast<WorkT>();
    const bool all_finite = input.allFinite() && weights.allFinite() && std::isfinite(std::abs(WorkT(state.d)));
    require_arg(all_finite, "adaptive input, desired value and weights must be finite");

    return input;
  }

  void finish_step(Eigen::Ref<WorkVec> weights, Eigen::Ref<CoeffVec> *coeffs, bool updated = true) {
    require_runtime(weights.allFinite(), "adaptive weights became nonfinite");

    if (coeffs) {
      CoeffVec deployed(weights.size());
      for (Eigen::Index i = 0; i < weights.size(); ++i) {
        deployed[i] = adaptive_detail::deploy_value<CoeffT>(weights[i]);
      }
      *coeffs = deployed;
    }

    ++n_iters;
    if (updated) {
      ++n_updates;
    }
  }

  virtual json save_state() const {
    return json::object();
  }

  virtual void restore_state(const json &) {}

  std::size_t n_weights = 0;
  std::size_t n_iters = 0;
  std::size_t n_updates = 0;
  RealT mu = RealT(1e-2);
  RealT eps = RealT(1e-12);
  WorkT last_error = WorkT(0);
};

} // namespace adptsysc