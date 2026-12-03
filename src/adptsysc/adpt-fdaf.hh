#pragma once

#include <adptsysc/adpt-adaptive-fft.hh>
#include <adptsysc/adpt-optimizer-base.hh>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class FDAFOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using RealVec = typename Base::RealVec;
  using CxT = std::complex<RealT>;
  using ComplexVec = Eigen::Matrix<CxT, Eigen::Dynamic, 1>;
  using Base::allocate;

  explicit FDAFOptimizer(const json &params = json::object()) {
    update_hyperparams(params);
  }

  template <typename Backend>
  FDAFOptimizer(const json &params, std::shared_ptr<Backend> backend) : fft(std::move(backend)) {
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    w_freq.assign(2 * this->n_weights, CxT(0));
    pow_est = RealVec::Constant(2 * this->n_weights, this->eps);
    input_history = WorkVec::Zero(this->n_weights);
    pending_input = input_history;
    pending_error = input_history;
    previous_regressor = input_history;
    pending = 0;
    block_updates = 0;
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    if (x.size() > 1) {
      const RealT tol = std::sqrt(std::numeric_limits<RealT>::epsilon());
      const bool is_causal_regressor = x.tail(x.size() - 1).isApprox(previous_regressor.head(x.size() - 1), tol);
      require_arg(is_causal_regressor, "FDAF sample updates require a causal stream regressor");
    }

    if (pending == 0) {
      import_weights(weights);
    }

    this->last_error = WorkT(state.d) - weights.dot(x);
    pending_input[Eigen::Index(pending)] = x[0];
    pending_error[Eigen::Index(pending)] = this->last_error;
    previous_regressor = x;
    ++pending;

    bool updated = false;
    if (pending == this->n_weights) {
      update_pending(weights);
      updated = true;
    }
    this->finish_step(weights, coeffs, updated);
  }

  void step_update_block(const std::vector<CxT> &x_freq, const Eigen::Ref<const WorkVec> &e_block) {
    require_arg(this->n_weights > 0, "allocate FDAF before a block update");
    require_arg(pending == 0, "flush pending scalar samples before using the block API");
    update_frequency(x_freq, e_block);
    ++this->n_iters;
    ++this->n_updates;
  }

  void flush(Eigen::Ref<WorkVec> weights, Eigen::Ref<CoeffVec> *coeffs = nullptr) {
    const bool valid_weights = (this->n_weights > 0) && (weights.size() == Eigen::Index(this->n_weights));
    const bool valid_coeffs = (!coeffs) || (coeffs->size() == weights.size());

    require_arg(valid_weights, "flush weights must match the allocated FDAF length");
    require_arg(valid_coeffs, "flush coefficient size mismatch");

    if (pending == 0) {
      return;
    }

    update_pending(weights);
    // A flush consumes no new sample. It does complete one pending block update.
    if (coeffs) {
      for (Eigen::Index i = 0; i < weights.size(); ++i) {
        (*coeffs)[i] = adaptive_detail::deploy_value<CoeffT>(weights[i]);
      }
    }
    ++this->n_updates;
  }

  const std::vector<CxT> &get_weight_freq() const {
    return w_freq;
  }

  std::size_t get_n_block_updates() const {
    return block_updates;
  }

  void set_weight_freq(const std::vector<CxT> &frequency_weights) {
    const bool valid_freq_size = (this->n_weights > 0) && (frequency_weights.size() == 2 * this->n_weights);
    require_arg(valid_freq_size, "frequency weights must match the allocated FFT length");
    require_arg(pending == 0, "cannot replace frequency weights with a pending block");

    auto physical = fft.inverse(frequency_weights);
    for (std::size_t i = this->n_weights; i < physical.size(); ++i) {
      physical[i] = CxT(0);
    }
    w_freq = fft.forward(physical);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_alpha = adaptive_detail::real_param(params, "alpha", alpha);
    require_arg(next_alpha >= 0 && next_alpha < 1, "FDAF alpha must lie in [0,1)");
    this->apply_step_params(common);
    alpha = next_alpha;
  }

  json get_hyperparams() const override {
    return {
        {"otype", "fdaf_optimizer"},    {"mu", this->mu}, {"alpha", alpha}, {"eps", this->eps},
        {"n_weights", this->n_weights},
    };
  }

protected:
  json save_state() const override {
    const Eigen::Map<const ComplexVec> frequency(w_freq.data(), w_freq.size());
    return {
        {"frequency_weights", adaptive_detail::matrix_json(frequency)},
        {"power", adaptive_detail::matrix_json(pow_est)},
        {"input_history", adaptive_detail::matrix_json(input_history)},
        {"pending_input", adaptive_detail::matrix_json(pending_input)},
        {"pending_error", adaptive_detail::matrix_json(pending_error)},
        {"previous_regressor", adaptive_detail::matrix_json(previous_regressor)},
        {"pending", pending},
        {"block_updates", block_updates},
    };
  }

  void restore_state(const json &saved) override {
    const Eigen::Index count = this->n_weights;
    const ComplexVec frequency = adaptive_detail::matrix_value<ComplexVec>(saved.at("frequency_weights"), 2 * count, 1);
    w_freq.assign(frequency.data(), frequency.data() + frequency.size());
    pow_est = adaptive_detail::matrix_value<RealVec>(saved.at("power"), 2 * count, 1);
    input_history = adaptive_detail::matrix_value<WorkVec>(saved.at("input_history"), count, 1);
    pending_input = adaptive_detail::matrix_value<WorkVec>(saved.at("pending_input"), count, 1);
    pending_error = adaptive_detail::matrix_value<WorkVec>(saved.at("pending_error"), count, 1);
    previous_regressor = adaptive_detail::matrix_value<WorkVec>(saved.at("previous_regressor"), count, 1);
    pending = adaptive_detail::size_param(saved, "pending", 0);
    block_updates = adaptive_detail::size_param(saved, "block_updates", 0);

    const bool valid_checkpoint = (pending < this->n_weights) && (pow_est.minCoeff() >= 0);
    require_arg(valid_checkpoint, "invalid FDAF checkpoint state");
  }

private:
  void import_weights(Eigen::Ref<WorkVec> weights) {
    std::vector<CxT> physical(2 * this->n_weights, CxT(0));
    for (std::size_t i = 0; i < this->n_weights; ++i) {
      physical[i] = CxT(Eigen::numext::conj(weights[Eigen::Index(i)]));
    }
    w_freq = fft.forward(physical);
  }

  void export_weights(Eigen::Ref<WorkVec> weights) {
    const auto physical = fft.inverse(w_freq);
    for (std::size_t i = 0; i < this->n_weights; ++i) {
      if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
        weights[Eigen::Index(i)] = std::conj(physical[i]);
      } else {
        weights[Eigen::Index(i)] = physical[i].real();
      }
    }
  }

  void update_pending(Eigen::Ref<WorkVec> weights) {
    std::vector<CxT> input(2 * this->n_weights, CxT(0));
    for (std::size_t i = 0; i < this->n_weights; ++i) {
      input[i] = CxT(input_history[Eigen::Index(i)]);
    }
    for (std::size_t i = 0; i < pending; ++i) {
      input[this->n_weights + i] = CxT(pending_input[Eigen::Index(i)]);
    }

    WorkVec error = pending_error.head(Eigen::Index(pending));
    update_frequency(fft.forward(input), error);

    if (pending < this->n_weights) {
      const std::size_t keep_len = this->n_weights - pending;
      input_history.head(keep_len) = input_history.tail(keep_len).eval();
    }
    input_history.tail(pending) = pending_input.head(pending);

    export_weights(weights);
    pending = 0;
    pending_input.setZero();
    pending_error.setZero();
  }

  void update_frequency(const std::vector<CxT> &input, const Eigen::Ref<const WorkVec> &error) {
    const std::size_t count = this->n_weights;
    const bool valid_input_size = (input.size() == 2 * count);
    const bool valid_error_size = (error.size() > 0) && (error.size() <= Eigen::Index(count));
    require_arg(valid_input_size && valid_error_size, "FDAF frequency or error block size mismatch");
    require_arg(error.allFinite(), "FDAF error block must be finite");

    std::vector<CxT> padded(2 * count, CxT(0));
    for (Eigen::Index i = 0; i < error.size(); ++i) {
      padded[count + static_cast<std::size_t>(i)] = CxT(error[i]);
    }

    auto gradient = fft.forward(padded);
    for (std::size_t i = 0; i < 2 * count; ++i) {
      require_arg(std::isfinite(std::abs(input[i])), "FDAF input spectrum must be finite");
      pow_est[Eigen::Index(i)] = alpha * pow_est[Eigen::Index(i)] + (RealT(1) - alpha) * std::norm(input[i]);
      gradient[i] *= std::conj(input[i]) / (pow_est[Eigen::Index(i)] + this->eps);
    }

    auto constrained = fft.inverse(gradient);
    std::fill(constrained.begin() + count, constrained.end(), CxT(0));
    gradient = fft.forward(constrained);

    for (std::size_t i = 0; i < 2 * count; ++i) {
      w_freq[i] += this->mu * gradient[i];
    }
    ++block_updates;
  }

  RealT alpha = RealT(0.9);
  AdaptiveFFT<RealT> fft;
  std::vector<CxT> w_freq;
  RealVec pow_est;
  WorkVec input_history;
  WorkVec pending_input;
  WorkVec pending_error;
  WorkVec previous_regressor;
  std::size_t pending = 0;
  std::size_t block_updates = 0;
};

} // namespace adptsysc
