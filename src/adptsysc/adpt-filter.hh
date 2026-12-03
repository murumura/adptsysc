#pragma once

#include <adptsysc/adpt-adaptive-common.hh>
#include <adptsysc/adpt-adaptive-fft.hh>

#if __has_include(<adptsysc/design-lib.hh>)
#include <adptsysc/design-lib.hh>
#endif

namespace adptsysc {

// SampleT is the I/O domain, CoeffT is the deployed domain, WorkT is the training domain.
// All adaptive filters store w for y=w^H*x, including the complex FDAF adapter.
template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class AdaptiveFilter : public ParametricObject<CoeffT> {
public:
  using SampleVec = Eigen::Matrix<SampleT, Eigen::Dynamic, 1>;
  using WorkVec = Eigen::Matrix<WorkT, Eigen::Dynamic, 1>;
  using WorkMat = Eigen::Matrix<WorkT, Eigen::Dynamic, Eigen::Dynamic>;
  using CoeffVec = Eigen::Matrix<CoeffT, Eigen::Dynamic, 1>;
  using RealT = typename Eigen::NumTraits<WorkT>::Real;
  using DataVec = WorkVec;
  using DataMatrix = WorkMat;
  using AccVec = WorkVec;
  using ParamVec = CoeffVec;

  static_assert(std::is_floating_point_v<RealT>, "WorkT must have a floating-point real component");
  static_assert(!Eigen::NumTraits<SampleT>::IsComplex || Eigen::NumTraits<WorkT>::IsComplex,
                "complex samples require a complex WorkT");
  static_assert(!Eigen::NumTraits<CoeffT>::IsComplex || Eigen::NumTraits<WorkT>::IsComplex,
                "complex deployed coefficients require a complex WorkT");

  ~AdaptiveFilter() override = default;
  virtual std::size_t get_n_weights() const = 0;
  virtual void reset() = 0;
  virtual WorkT forward(const Eigen::Ref<const SampleVec> &input) const = 0;
  virtual Eigen::Ref<WorkVec> train_weights() = 0;
  virtual Eigen::Ref<CoeffVec> coeffs() = 0;

  std::size_t n_params() const override {
    return get_n_weights();
  }

  void init_params(float *full_precision) override {
    require_arg(full_precision != nullptr, "initial parameter buffer must not be null");
    std::fill_n(full_precision, get_n_weights(), 0.0f);
  }

  Eigen::Ref<WorkVec> get_weights_acc() {
    return train_weights();
  }

  Eigen::Ref<CoeffVec> get_weights_q() {
    return coeffs();
  }
};

// Storage and prediction are independent of the selected optimization rule.
template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class AdaptiveFIRFilter : public AdaptiveFilter<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveFilter<SampleT, CoeffT, WorkT>;
  using SampleVec = typename Base::SampleVec;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;

  explicit AdaptiveFIRFilter(std::size_t count, std::string type_name = "fir_filter")
      : n_weights(count), type_name(std::move(type_name)) {
    const auto max_dim = static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() / 2);
    const bool valid_count = (count > 0) && (count <= max_dim);
    require_arg(valid_count, "filter length must be a positive supported dimension");

    training_weights = WorkVec::Zero(count);
    deployed_coeffs = CoeffVec::Zero(count);
  }

  std::size_t get_n_weights() const override {
    return n_weights;
  }

  void reset() override {
    training_weights.setZero();
    deployed_coeffs.setZero();
    if (this->params) {
      std::fill_n(this->params, n_weights, CoeffT(0));
    }
    if (this->infer_params) {
      std::fill_n(this->infer_params, n_weights, CoeffT(0));
    }
  }

  WorkT forward(const Eigen::Ref<const SampleVec> &input) const override {
    require_arg(input.size() == Eigen::Index(n_weights), "filter input size mismatch");
    const WorkVec work_input = input.template cast<WorkT>();
    require_arg(work_input.allFinite(), "filter input must be finite");
    return training_weights.dot(work_input);
  }

  void set_params_impl(CoeffT *input_coeffs, CoeffT *inference_coeffs, CoeffT *) override {
    if (!input_coeffs) {
      return;
    }
    deployed_coeffs = Eigen::Map<const CoeffVec>(input_coeffs, Eigen::Index(n_weights));
    training_weights = deployed_coeffs.template cast<WorkT>();
    if (inference_coeffs) {
      Eigen::Map<CoeffVec>(inference_coeffs, Eigen::Index(n_weights)) = deployed_coeffs;
    }
  }

  Eigen::Ref<WorkVec> train_weights() override {
    return training_weights;
  }

  Eigen::Ref<CoeffVec> coeffs() override {
    // A bound ParametricObject buffer remains the deployment destination.
    CoeffT *destination = this->infer_params ? this->infer_params : this->params;
    if (!destination) {
      destination = deployed_coeffs.data();
    }
    return Eigen::Map<CoeffVec>(destination, Eigen::Index(n_weights));
  }

  json get_hyperparams() const override {
    return {
        {"otype", type_name},
        {"n_taps", n_weights},
    };
  }

protected:
  std::size_t n_weights;
  std::string type_name;
  WorkVec training_weights;
  CoeffVec deployed_coeffs;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class LMSFilter : public AdaptiveFIRFilter<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveFIRFilter<SampleT, CoeffT, WorkT>;

  explicit LMSFilter(std::size_t count) : Base(count, "lms_filter") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class RLSFilter : public AdaptiveFIRFilter<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveFIRFilter<SampleT, CoeffT, WorkT>;

  explicit RLSFilter(std::size_t count) : Base(count, "rls_filter") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class APAFilter : public AdaptiveFIRFilter<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveFIRFilter<SampleT, CoeffT, WorkT>;

  explicit APAFilter(std::size_t count) : Base(count, "affine_projection_filter") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class OverlapSaveFdaf : public AdaptiveFIRFilter<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveFIRFilter<SampleT, CoeffT, WorkT>;
  using SampleVec = typename Base::SampleVec;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using RealT = typename Base::RealT;
  using CxT = std::complex<RealT>;

  explicit OverlapSaveFdaf(std::size_t count) : Base(count, "overlap_save_fdaf") {
    reset();
  }

  template <typename Backend>
  OverlapSaveFdaf(std::size_t count, std::shared_ptr<Backend> backend)
      : Base(count, "overlap_save_fdaf"), fft(std::move(backend)) {
    reset();
  }

  void reset() override {
    Base::reset();
    input_history = WorkVec::Zero(this->n_weights);
    last_output = WorkVec::Zero(this->n_weights);
    last_input_frequency.clear();
  }

  void forward_block(const Eigen::Ref<const SampleVec> &input, const std::vector<CxT> &frequency_weights,
                     Eigen::Ref<WorkVec> output) {
    const std::size_t count = this->n_weights;
    const bool valid_input_size = (input.size() > 0) && (input.size() <= Eigen::Index(count));
    const bool matching_output_size = (output.size() == input.size());
    require_arg(valid_input_size && matching_output_size,
                "FDAF input and output must be matching nonempty blocks of at most n_weights samples");
    require_arg(frequency_weights.size() == 2 * count, "FDAF frequency weight size mismatch");

    const WorkVec x = input.template cast<WorkT>();
    require_arg(x.allFinite(), "FDAF input block must be finite");

    std::vector<CxT> padded(2 * count, CxT(0));
    for (std::size_t i = 0; i < count; ++i) {
      padded[i] = CxT(input_history[Eigen::Index(i)]);
    }
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      padded[count + static_cast<std::size_t>(i)] = CxT(x[i]);
    }

    last_input_frequency = fft.forward(padded);
    auto product = last_input_frequency;
    for (std::size_t i = 0; i < product.size(); ++i) {
      product[i] *= frequency_weights[i];
    }

    const auto filtered = fft.inverse(product);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      const std::size_t valid_idx = count + static_cast<std::size_t>(i);
      if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
        output[i] = filtered[valid_idx];
      } else {
        output[i] = filtered[valid_idx].real();
      }
    }

    last_output = output;
    if (x.size() < Eigen::Index(count)) {
      const Eigen::Index keep_len = Eigen::Index(count) - x.size();
      input_history.head(keep_len) = input_history.tail(keep_len).eval();
    }
    input_history.tail(x.size()) = x;
  }

  const std::vector<CxT> &last_input_freq() const {
    return last_input_frequency;
  }

  const WorkVec &get_last_output() const {
    return last_output;
  }

  void update_weight_cache(const std::vector<CxT> &frequency_weights) {
    require_arg(frequency_weights.size() == 2 * this->n_weights, "FDAF frequency weight size mismatch");

    const auto physical = fft.inverse(frequency_weights);
    for (std::size_t i = 0; i < this->n_weights; ++i) {
      if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
        this->training_weights[Eigen::Index(i)] = std::conj(physical[i]);
      } else {
        this->training_weights[Eigen::Index(i)] = physical[i].real();
      }
    }

    auto deployed = this->coeffs();
    for (Eigen::Index i = 0; i < deployed.size(); ++i) {
      deployed[i] = adaptive_detail::deploy_value<CoeffT>(this->training_weights[i]);
    }
  }

  json get_hyperparams() const override {
    return {
        {"otype", "overlap_save_fdaf"},
        {"n_taps", this->n_weights},
        {"block_size", this->n_weights},
        {"fft_size", 2 * this->n_weights},
    };
  }

private:
  AdaptiveFFT<RealT> fft;
  WorkVec input_history;
  WorkVec last_output;
  std::vector<CxT> last_input_frequency;
};

} // namespace adptsysc