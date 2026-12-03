#pragma once

#include <adptsysc/object.hh>

#include <Eigen/Dense>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace adptsysc {
namespace fs = std::filesystem;
using cfloat = std::complex<float>;
using cdouble = std::complex<double>;
inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr double kPiDouble = std::numbers::pi_v<double>;

template <typename T>
struct is_complex : std::false_type {};

template <typename T>
struct is_complex<std::complex<T>> : std::true_type {};

template <typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

template <typename T>
struct scalar_of {
  using type = T;
};

template <typename T>
struct scalar_of<std::complex<T>> {
  using type = T;
};

template <typename T>
concept Number = std::integral<T> || std::floating_point<T> || is_complex_v<T>;

// Integer filtering needs an explicit quantization/overflow policy.
template <typename T>
concept DspSampleT = std::same_as<T, float> || std::same_as<T, double> || std::same_as<T, cfloat> || std::same_as<T, cdouble>;

enum class FilterType { Lowpass, Highpass, Bandpass, Bandstop };
enum class WindowType {
  Rect,
  Hann,
  Hamming,
  Bartlett,
  Blackman,
  Blackman2,
  Blackman3,
  Blackman4,
  BlackmanHarris,
  Kaiser,
  None
};

class Window {
public:
  // parameter: Kaiser beta or Blackman-Harris attenuation (61/67/74/92).
  // Negative selects the default (beta=3 or attenuation=92 dB).
  Window(std::size_t size, WindowType type = WindowType::Hann, double parameter = -1.0, bool periodic = false);
  explicit Window(std::vector<double> samples);
  static Window named(std::string_view name, std::size_t size, double parameter = -1.0, bool periodic = false);

  [[nodiscard]] const std::vector<double> &samples() const noexcept {
    return window_samples;
  }

  [[nodiscard]] std::size_t size() const noexcept {
    return window_samples.size();
  }

  [[nodiscard]] double energy() const noexcept;
  [[nodiscard]] double sum() const noexcept;
  [[nodiscard]] Window rms_normalized() const;

private:
  std::vector<double> window_samples;
};

// Fixed-filter parameters use ordinary convolution coefficients (no conjugation).
// JSON snapshots contain coefficients, not delay registers or bound buffer pointers.
// set_params copies caller-owned buffers; later edits are applied by calling it again.
// Fixed filters retain an optional gradient binding but do not compute gradients.
template <DspSampleT T = double>
class FirFilter : public ParametricObject<T> {
public:
  using Base = ParametricObject<T>;

  explicit FirFilter(std::vector<T> input_taps) {
    set_taps(std::move(input_taps));
  }

  // A constrained JSON constructor leaves brace-initialized tap vectors unambiguous.
  template <typename ConfigT> requires std::same_as<std::remove_cvref_t<ConfigT>, json>
  explicit FirFilter(ConfigT &&config) : FirFilter(from_json(config)) {}

  // Copies retain their numerical state and detach external parameter buffers.
  FirFilter(const FirFilter &other) : taps(other.taps), state(other.state), head(other.head) {}

  FirFilter &operator=(const FirFilter &other) {
    if (this != &other) {
      FirFilter replacement(other);
      taps.swap(replacement.taps);
      state.swap(replacement.state);
      head = replacement.head;
      clear_parameter_binding();
    }
    return *this;
  }

  static FirFilter design(FilterType type, std::size_t ntaps, double f1, double f2 = 0.0,
                          WindowType window = WindowType::Hamming, double fs = 1.0, bool normalize = true,
                          double window_parameter = -1.0);
  static FirFilter design(FilterType type, double f1, double f2, const Window &window, double fs = 1.0,
                          bool normalize = true);

  static FirFilter from_json(const json &config) {
    FirFilter filter(std::vector<T>{T{}});
    filter.update_hyperparams(config);
    return filter;
  }

  // {"otype":"fir_filter", "n_taps":N, "taps":[...]}; complex taps use [real,imag].
  json get_hyperparams() const override;
  void update_hyperparams(const json &config);
  void set_params_impl(T *parameters, T *inference_params, T *gradients) override;
  // Export the current real coefficients to the base interface's float buffer.
  // Non-real taps require JSON or set_params(T*) instead.
  void init_params(float *full_precision) override;

  std::size_t n_params() const override {
    return taps.size();
  }

  void set_taps(std::vector<T> input_taps);

  T process(T input) noexcept {
    head = head == 0 ? taps.size() - 1 : head - 1;
    state[head] = input;
    T output{};
    std::size_t index = head;
    for (const auto &tap : taps) {
      output += tap * state[index];
      if (++index == state.size())
        index = 0;
    }
    return output;
  }

  void process(std::span<T> data) noexcept {
    for (auto &sample : data)
      sample = process(sample);
  }

  void process(std::vector<T> &data) noexcept {
    process(std::span<T>(data));
  }

  void reset() noexcept {
    std::fill(state.begin(), state.end(), T{});
    head = 0;
  }

  [[nodiscard]] const std::vector<T> &get_taps() const noexcept {
    return taps;
  }

  // Most recent sample first; the circular-buffer layout stays private.
  [[nodiscard]] std::vector<T> get_state() const {
    std::vector<T> result(state.size());
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = state[(head + i) % state.size()];
    return result;
  }

  [[nodiscard]] cdouble response(double frequency, double fs = 1.0) const;

private:
  void clear_parameter_binding() noexcept {
    this->params = nullptr;
    this->infer_params = nullptr;
    this->grads = nullptr;
    bound_buffers.fill(nullptr);
  }

  void sync_parameter_buffers() noexcept {
    if (this->params)
      std::copy(taps.begin(), taps.end(), this->params);
    if (this->infer_params)
      std::copy(taps.begin(), taps.end(), this->infer_params);
  }

  std::vector<T> taps;
  std::vector<T> state;
  std::size_t head = 0;
  // Keep the last successful binding to roll back the base set_params preassignment.
  std::array<T *, 3> bound_buffers{};
};

template <DspSampleT T = double>
class IirFilter : public ParametricObject<T> {
public:
  using Base = ParametricObject<T>;
  enum class Domain { Analog, Digital };
  enum class Prototype { Butterworth, Chebyshev1 };
  using Sos = std::array<double, 6>; // b0, b1, b2, a0, a1, a2
  using Roots = std::vector<cdouble>;

  IirFilter() = default; // digital identity

  explicit IirFilter(std::vector<Sos> sections) {
    set_sos(std::move(sections));
  }

  template <typename ConfigT>
    requires std::same_as<std::remove_cvref_t<ConfigT>, json>
  explicit IirFilter(ConfigT &&config) : IirFilter(from_json(config)) {}

  IirFilter(const IirFilter &other)
      : domain(other.domain), zeros(other.zeros), poles(other.poles), gain(other.gain), delay(other.delay),
        sos(other.sos), state(other.state) {}

  IirFilter &operator=(const IirFilter &other) {
    if (this != &other) {
      IirFilter replacement(other);
      zeros.swap(replacement.zeros);
      poles.swap(replacement.poles);
      sos.swap(replacement.sos);
      state.swap(replacement.state);
      domain = replacement.domain;
      gain = replacement.gain;
      delay = replacement.delay;
      clear_parameter_binding();
    }
    return *this;
  }

  static IirFilter from_roots(Roots input_zeros, Roots input_poles, double input_gain,
                              Domain input_domain = Domain::Digital);
  static IirFilter butterworth(std::size_t order);
  static IirFilter chebyshev1(std::size_t order, double ripple_db);
  static IirFilter design(Prototype prototype, FilterType type, std::size_t order, double f1, double f2 = 0.0,
                          double fs = 1.0, double ripple_db = 1.0);

  static IirFilter from_json(const json &config) {
    IirFilter filter;
    filter.update_hyperparams(config);
    return filter;
  }

  // Digital JSON stores normalized SOS; analog JSON stores finite roots and gain.
  // Parameter buffers flatten digital SOS rows in b0,b1,b2,a0,a1,a2 order.
  json get_hyperparams() const override;
  void update_hyperparams(const json &config);
  void set_params_impl(T *parameters, T *inference_params, T *gradients) override;
  void init_params(float *full_precision) override;

  std::size_t n_params() const override {
    return 6 * sos.size();
  }

  // Analog transformations use rad/s and return independent, unbound objects.
  [[nodiscard]] IirFilter lowpass(double cutoff) const;
  [[nodiscard]] IirFilter highpass(double cutoff) const;
  [[nodiscard]] IirFilter bandpass(double center, double bandwidth) const;
  [[nodiscard]] IirFilter bandstop(double center, double bandwidth) const;
  [[nodiscard]] IirFilter bilinear(double fs) const;
  [[nodiscard]] IirFilter retune(FilterType type, double source_cutoff, double source_fs, double f1, double f2 = 0.0,
                                 double fs = 1.0) const;
  [[nodiscard]] static double prewarp(double frequency, double fs);
  void set_sos(std::vector<Sos> sections);

  void reset() noexcept {
    std::fill(state.begin(), state.end(), std::array<T, 2>{});
  }

  T process(T input) {
    require_domain(Domain::Digital);
    using Scalar = typename scalar_of<T>::type;
    for (std::size_t i = 0; i < sos.size(); ++i) {
      const auto &row = sos[i];
      const T output = static_cast<Scalar>(row[0]) * input + state[i][0];
      const T feedforward = static_cast<Scalar>(row[1]) * input;
      const T feedback = static_cast<Scalar>(row[4]) * output;
      state[i][0] = feedforward - feedback + state[i][1];
      state[i][1] = static_cast<Scalar>(row[2]) * input - static_cast<Scalar>(row[5]) * output;
      input = output;
    }
    return input;
  }

  void process(std::span<T> data) {
    require_domain(Domain::Digital);
    for (auto &sample : data)
      sample = process(sample);
  }

  void process(std::vector<T> &data) {
    process(std::span<T>(data));
  }

  [[nodiscard]] Domain get_domain() const noexcept {
    return domain;
  }

  [[nodiscard]] const Roots &get_zeros() const noexcept {
    return zeros;
  }

  [[nodiscard]] const Roots &get_poles() const noexcept {
    return poles;
  }

  [[nodiscard]] double get_gain() const noexcept {
    return gain;
  }

  [[nodiscard]] std::size_t get_delay() const noexcept {
    return delay;
  }

  [[nodiscard]] const std::vector<Sos> &get_sos() const noexcept {
    return sos;
  }

  [[nodiscard]] const std::vector<std::array<T, 2>> &get_state() const noexcept {
    return state;
  }

  [[nodiscard]] std::size_t get_num_sections() const noexcept {
    return sos.size();
  }

  [[nodiscard]] bool is_stable() const noexcept;
  [[nodiscard]] cdouble evaluate(cdouble point) const;
  [[nodiscard]] cdouble response(double frequency, double fs = 1.0) const;
  void export_zpk(const fs::path &prefix) const;

private:
  void require_domain(Domain expected_domain) const;
  void build_sos();
  [[nodiscard]] IirFilter inverse_bilinear(double fs) const;

  void clear_parameter_binding() noexcept {
    this->params = nullptr;
    this->infer_params = nullptr;
    this->grads = nullptr;
    bound_buffers.fill(nullptr);
  }

  void sync_parameter_buffers() noexcept {
    for (std::size_t section = 0; section < sos.size(); ++section) {
      for (std::size_t coefficient = 0; coefficient < 6; ++coefficient) {
        const std::size_t index = 6 * section + coefficient;
        const T value(sos[section][coefficient]);
        if (this->params)
          this->params[index] = value;
        if (this->infer_params)
          this->infer_params[index] = value;
      }
    }
  }

  Domain domain = Domain::Digital;
  Roots zeros;
  Roots poles;
  double gain = 1.0;
  std::size_t delay = 0;
  std::vector<Sos> sos{{1.0, 0.0, 0.0, 1.0, 0.0, 0.0}};
  std::vector<std::array<T, 2>> state{1};
  std::array<T *, 3> bound_buffers{};
};

class Stft {
public:
  using Spectrum = std::vector<std::vector<cdouble>>;
  Stft(Window window, std::size_t hop_size);
  // Complete frames only, no implicit padding. Short/empty input gives no frames.
  [[nodiscard]] Spectrum analyze(std::span<const double> input) const;
  // Covers (frames-1)*hop+window.size() samples; zero coverage returns zero.
  [[nodiscard]] std::vector<double> synthesize(const Spectrum &spectra) const;

  [[nodiscard]] const Window &window() const noexcept {
    return analysis_window;
  }

  [[nodiscard]] std::size_t hop_size() const noexcept {
    return hop;
  }

private:
  Window analysis_window;
  std::size_t hop;
};

class WelchPsd {
public:
  enum class Scale { Density, Spectrum };
  WelchPsd(Window window, std::size_t fft_size, std::size_t hop_size, double fs = 1.0, Scale scale = Scale::Density,
           bool detrend = true, bool two_sided = false, bool average = true);

  template <DspSampleT T>
  void estimate(std::span<const T> input) {
    std::vector<cdouble> converted(input.begin(), input.end());
    estimate_impl(converted, is_complex_v<T>);
  }

  template <DspSampleT T>
  void estimate(const std::vector<T> &input) {
    estimate(std::span<const T>(input));
  }

  [[nodiscard]] const std::vector<double> &frequencies() const noexcept {
    return frequency_bins;
  }

  [[nodiscard]] const std::vector<double> &power() const noexcept {
    return power_values;
  }

  [[nodiscard]] double sample_rate() const noexcept {
    return sample_rate_hz;
  }

  [[nodiscard]] std::size_t frames() const noexcept {
    return frame_count;
  }

  void export_csv(const fs::path &prefix) const;

private:
  void estimate_impl(std::span<const cdouble> input, bool complex_input);
  Window analysis_window;
  std::size_t fft_size;
  std::size_t hop;
  double sample_rate_hz;
  Scale scaling;
  bool detrend_mean;
  bool return_two_sided;
  bool average_segments;
  std::vector<double> frequency_bins;
  std::vector<double> power_values;
  std::size_t frame_count = 0;
};

template <DspSampleT T = double>
class Correlation {
public:
  enum class Scale { None, Biased, Unbiased, Coefficient };

  Correlation(std::span<const T> x, std::span<const T> y, int max_lag = -1, Scale scale = Scale::None,
              bool positive_lags = false) {
    if (x.empty() || y.empty() || x.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        y.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("Correlation: invalid input length");
    if (scale != Scale::None && scale != Scale::Biased && scale != Scale::Unbiased && scale != Scale::Coefficient)
      throw std::invalid_argument("Correlation: unknown scale");
    const int nx = static_cast<int>(x.size());
    const int ny = static_cast<int>(y.size());
    const int size = std::max(nx, ny);
    if (max_lag < -1 || max_lag >= size)
      throw std::invalid_argument("Correlation: invalid max_lag");
    int first = -(ny - 1);
    int last = nx - 1;
    if (max_lag >= 0) {
      first = std::max(first, -max_lag);
      last = std::min(last, max_lag);
    }
    if (positive_lags)
      first = std::max(first, 0);
    double norm = 1.0;
    if (scale == Scale::Coefficient) {
      double px = 0.0;
      double py = 0.0;
      for (const auto &value : x)
        px += std::norm(value);
      for (const auto &value : y)
        py += std::norm(value);
      norm = std::sqrt(px) * std::sqrt(py);
      if (!(norm > 0.0) || !std::isfinite(norm))
        throw std::invalid_argument("Correlation: invalid normalization energy");
    }
    using Scalar = typename scalar_of<T>::type;
    for (int lag = first; lag <= last; ++lag) {
      T sum{};
      for (int n = std::max(0, lag); n < nx && n - lag < ny; ++n) {
        if constexpr (is_complex_v<T>)
          sum += x[n] * std::conj(y[n - lag]);
        else
          sum += x[n] * y[n - lag];
      }
      // Equal-length zero padding to max(nx,ny), matching the legacy convention.
      const double divisor = scale == Scale::Biased ? size : scale == Scale::Unbiased ? size - std::abs(lag) : norm;
      correlations.push_back(sum / static_cast<Scalar>(divisor));
      lag_indices.push_back(lag);
    }
  }

  explicit Correlation(std::span<const T> x, int max_lag = -1, Scale scale = Scale::None, bool positive_lags = false)
      : Correlation(x, x, max_lag, scale, positive_lags) {}

  [[nodiscard]] const std::vector<T> &values() const noexcept {
    return correlations;
  }

  [[nodiscard]] const std::vector<int> &lags() const noexcept {
    return lag_indices;
  }

private:
  std::vector<T> correlations;
  std::vector<int> lag_indices;
};

template <DspSampleT T = double>
class YuleWalker {
public:
  // r[k] = E{x[n] conj(x[n-k])}. Solve R*a[1:p] = -r[1:p].
  explicit YuleWalker(std::span<const T> correlation) {
    if (correlation.empty() || !std::isfinite(std::real(correlation[0])) ||
        std::abs(std::imag(correlation[0])) > 1e-10 || !(std::real(correlation[0]) > 0.0))
      throw std::invalid_argument("YuleWalker: r[0] must be positive and real");
    pred_coeffs = {T(1)};
    pred_errors = {std::real(correlation[0])};
    using Scalar = typename scalar_of<T>::type;
    for (std::size_t order = 1; order < correlation.size(); ++order) {
      T numerator = correlation[order];
      for (std::size_t j = 1; j < order; ++j)
        numerator += pred_coeffs[j] * correlation[order - j];
      const T reflection = -numerator / static_cast<Scalar>(pred_errors.back());
      const double error = pred_errors.back() * (1.0 - std::norm(reflection));
      if (!(error > 0.0) || !std::isfinite(error))
        throw std::invalid_argument("YuleWalker: correlation must be positive definite");
      auto next = pred_coeffs;
      next.push_back(reflection);
      for (std::size_t j = 1; j < order; ++j) {
        if constexpr (is_complex_v<T>)
          next[j] += reflection * std::conj(pred_coeffs[order - j]);
        else
          next[j] += reflection * pred_coeffs[order - j];
      }
      pred_coeffs.swap(next);
      refl_coeffs.push_back(reflection);
      pred_errors.push_back(error);
    }
  }

  [[nodiscard]] const std::vector<T> &coefficients() const noexcept {
    return pred_coeffs;
  }

  [[nodiscard]] const std::vector<T> &reflections() const noexcept {
    return refl_coeffs;
  }

  [[nodiscard]] const std::vector<double> &errors() const noexcept {
    return pred_errors;
  }

private:
  std::vector<T> pred_coeffs;
  std::vector<T> refl_coeffs;
  std::vector<double> pred_errors;
};

template <typename T>
Eigen::Map<const Eigen::VectorX<T>> map_vector_to_eigen(const std::vector<T> &v) {
  return Eigen::Map<const Eigen::VectorX<T>>(v.data(), v.size());
}

template <std::floating_point T>
std::vector<T> linspace(T start, T end, std::size_t size) {
  std::vector<T> output(size, start);
  if (size < 2)
    return output;
  for (std::size_t i = 0; i + 1 < size; ++i)
    output[i] = start + (end - start) * (static_cast<T>(i) / static_cast<T>(size - 1));
  output.back() = end;
  return output;
}

template <DspSampleT T>
std::vector<T> fftshift_1d(const std::vector<T> &input) {
  auto result = input;
  std::rotate(result.begin(), result.begin() + (result.size() + 1) / 2, result.end());
  return result;
}

template <DspSampleT T>
std::vector<T> ifftshift_1d(const std::vector<T> &input) {
  auto result = input;
  std::rotate(result.begin(), result.begin() + result.size() / 2, result.end());
  return result;
}

template <std::floating_point T = double>
class ArProcess {
public:
  ArProcess(std::vector<T> coefficients, T noise_variance, std::optional<uint64_t> seed = std::nullopt);
  T process();
  std::vector<T> generate(std::size_t count);
  void reset();
  void reset(uint64_t seed);

  [[nodiscard]] const std::vector<T> &coefficients() const noexcept {
    return coeffs;
  }

  [[nodiscard]] std::vector<T> get_state() const;

private:
  std::vector<T> coeffs;
  std::vector<T> state;
  std::size_t head = 0;
  uint64_t seed;
  std::mt19937_64 rng;
  std::normal_distribution<T> innovation;
};

// Source-compatible adapter; new code can keep an ArProcess object between blocks.
template <std::floating_point T>
std::vector<T> ar_process(std::span<const T> a, T noise_var, int count, std::optional<uint64_t> seed = std::nullopt) {
  if (count < 0)
    throw std::invalid_argument("ar_process: count must not be negative");
  return ArProcess<T>(std::vector<T>(a.begin(), a.end()), noise_var, seed).generate(static_cast<std::size_t>(count));
}
} // namespace adptsysc
