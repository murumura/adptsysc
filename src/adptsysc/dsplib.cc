#include <adptsysc/dsplib.hh>
#include <cctype>
#include <fstream>
#include <iomanip>

namespace adptsysc {
namespace {
inline void require_supported_fft_length(std::size_t size) {
  if (size == 0 || size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("DSP: FFT length outside supported int range");
}

inline std::ofstream open_numeric_csv(const fs::path &path) {
  std::ofstream stream(path);
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream << std::setprecision(17);
  return stream;
}
} // namespace

Window::Window(std::vector<double> samples) : window_samples(std::move(samples)) {
  for (double sample : window_samples) {
    if (!std::isfinite(sample))
      throw std::invalid_argument("Window: non-finite sample");
  }
}

Window::Window(std::size_t size, WindowType type, double parameter, bool periodic) {
  if (!std::isfinite(parameter))
    throw std::invalid_argument("Window: non-finite parameter");
  std::vector<double> cosine;
  double beta = parameter < 0.0 ? 3.0 : parameter;
  if (type == WindowType::Kaiser && beta > 700.0)
    throw std::invalid_argument("Window: Kaiser beta must be in [0,700]");
  switch (type) {
  case WindowType::Rect:
  case WindowType::None:
    break;
  case WindowType::Hann:
    cosine = {0.5, 0.5};
    break;
  case WindowType::Hamming:
    cosine = {0.54, 0.46};
    break;
  case WindowType::Bartlett:
    break;
  case WindowType::Blackman:
    cosine = {0.42, 0.5, 0.08};
    break;
  case WindowType::Blackman2:
    cosine = {0.34401, 0.49755, 0.15844};
    break;
  case WindowType::Blackman3:
    cosine = {0.21747, 0.45325, 0.28256, 0.04672};
    break;
  case WindowType::Blackman4:
    cosine = {0.084037, 0.29145, 0.375696, 0.20762, 0.041194};
    break;
  case WindowType::BlackmanHarris:
    if (parameter < 0.0 || parameter == 92.0)
      cosine = {0.35875, 0.48829, 0.14128, 0.01168};
    else if (parameter == 61.0)
      cosine = {0.42323, 0.49755, 0.07922};
    else if (parameter == 67.0)
      cosine = {0.44959, 0.49364, 0.05677};
    else if (parameter == 74.0)
      cosine = {0.40271, 0.49703, 0.09392, 0.00183};
    else
      throw std::invalid_argument("Window: Blackman-Harris attenuation must be 61,67,74,92");
    break;
  case WindowType::Kaiser:
    break;
  default:
    throw std::invalid_argument("Window: unknown type");
  }
  window_samples.assign(size, 1.0);
  if (size < 2)
    return;
  const double denominator = static_cast<double>(periodic ? size : size - 1);
  const double bessel = type == WindowType::Kaiser ? std::cyl_bessel_i(0.0, beta) : 1.0;
  for (std::size_t n = 0; n < size; ++n) {
    const double x = static_cast<double>(n) / denominator;
    if (!cosine.empty()) {
      double sum = 0.0;
      for (std::size_t k = 0; k < cosine.size(); ++k)
        sum += (k % 2 == 0 ? 1.0 : -1.0) * cosine[k] * std::cos(2.0 * kPiDouble * k * x);
      window_samples[n] = sum;
    } else if (type == WindowType::Bartlett) {
      window_samples[n] = 1.0 - std::abs(2.0 * x - 1.0);
    } else if (type == WindowType::Kaiser) {
      const double r = 2.0 * x - 1.0;
      window_samples[n] = std::cyl_bessel_i(0.0, beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / bessel;
    }
  }
}

Window Window::named(std::string_view name, std::size_t size, double parameter, bool periodic) {
  std::string lower(name);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
    return std::tolower(c);
  });
  const std::array names{"rect",      "hann",      "hamming",         "bartlett", "blackman", "blackman2",
                         "blackman3", "blackman4", "blackman_harris", "kaiser",   "none"};
  const std::array types{WindowType::Rect,      WindowType::Hann,      WindowType::Hamming,
                         WindowType::Bartlett,  WindowType::Blackman,  WindowType::Blackman2,
                         WindowType::Blackman3, WindowType::Blackman4, WindowType::BlackmanHarris,
                         WindowType::Kaiser,    WindowType::None};
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (lower == names[i])
      return Window(size, types[i], parameter, periodic);
  }
  throw std::invalid_argument("Window: unknown name " + std::string(name));
}

double Window::energy() const noexcept {
  return std::inner_product(window_samples.begin(), window_samples.end(), window_samples.begin(), 0.0);
}

double Window::sum() const noexcept {
  return std::accumulate(window_samples.begin(), window_samples.end(), 0.0);
}

Window Window::rms_normalized() const {
  const double rms = std::sqrt(energy() / static_cast<double>(size()));
  if (!(rms > 0.0) || !std::isfinite(rms))
    throw std::invalid_argument("Window: zero/invalid RMS energy");
  auto normalized = window_samples;
  for (auto &sample : normalized)
    sample /= rms;
  return Window(std::move(normalized));
}

Stft::Stft(Window window, std::size_t hop_size) : analysis_window(std::move(window)), hop(hop_size) {
  require_supported_fft_length(analysis_window.size());
  if (hop == 0 || hop > analysis_window.size() || !(analysis_window.energy() > 0.0) ||
      !std::isfinite(analysis_window.energy()))
    throw std::invalid_argument("Stft: invalid hop/window energy");
}

Stft::Spectrum Stft::analyze(std::span<const double> input) const {
  Spectrum spectra;
  if (input.size() < analysis_window.size())
    return spectra;
  const std::size_t count = 1 + (input.size() - analysis_window.size()) / hop;
  spectra.reserve(count);
  Eigen::FFT<double> fft;
  std::vector<cdouble> frame(analysis_window.size());
  for (std::size_t index = 0; index < count; ++index) {
    for (std::size_t n = 0; n < frame.size(); ++n)
      frame[n] = input[index * hop + n] * analysis_window.samples()[n];
    std::vector<cdouble> bins;
    fft.fwd(bins, frame);
    spectra.emplace_back(std::move(bins));
  }
  return spectra;
}

std::vector<double> Stft::synthesize(const Spectrum &spectra) const {
  if (spectra.empty())
    return {};
  if (spectra.size() - 1 > (std::numeric_limits<std::size_t>::max() - analysis_window.size()) / hop)
    throw std::length_error("Stft: output length overflow");
  for (const auto &frame : spectra) {
    if (frame.size() != analysis_window.size())
      throw std::invalid_argument("Stft: spectrum length mismatch");
  }
  const std::size_t size = (spectra.size() - 1) * hop + analysis_window.size();
  std::vector<double> result(size, 0.0);
  std::vector<double> coverage(size, 0.0);
  Eigen::FFT<double> fft;
  for (std::size_t index = 0; index < spectra.size(); ++index) {
    std::vector<cdouble> frame;
    fft.inv(frame, spectra[index]); // Eigen inverse includes 1/N.
    for (std::size_t n = 0; n < frame.size(); ++n) {
      const double weight = analysis_window.samples()[n];
      result[index * hop + n] += frame[n].real() * weight;
      coverage[index * hop + n] += weight * weight;
    }
  }
  for (std::size_t n = 0; n < size; ++n) {
    if (coverage[n] > 0.0)
      result[n] /= coverage[n];
  }
  return result;
}

WelchPsd::WelchPsd(Window window, std::size_t fft_size, std::size_t hop_size, double fs, Scale scale, bool detrend,
                   bool two_sided, bool average)
    : analysis_window(std::move(window)), fft_size(fft_size), hop(hop_size), sample_rate_hz(fs), scaling(scale),
      detrend_mean(detrend), return_two_sided(two_sided), average_segments(average) {
  require_supported_fft_length(fft_size);
  if (analysis_window.size() == 0 || fft_size < analysis_window.size() || hop == 0 || hop > analysis_window.size() ||
      !(sample_rate_hz > 0.0) || !std::isfinite(sample_rate_hz) || !(analysis_window.energy() > 0.0) ||
      !std::isfinite(analysis_window.energy()))
    throw std::invalid_argument("WelchPsd: invalid window/FFT/hop/sample rate");
  if (scaling != Scale::Density && scaling != Scale::Spectrum)
    throw std::invalid_argument("WelchPsd: unknown scale");
  if (scaling == Scale::Spectrum && analysis_window.sum() == 0.0)
    throw std::invalid_argument("WelchPsd: spectrum requires nonzero window sum");
}

void WelchPsd::estimate_impl(std::span<const cdouble> input, bool complex_input) {
  if (input.size() < analysis_window.size())
    throw std::invalid_argument("WelchPsd: input shorter than one window");
  const bool two_sided = return_two_sided || complex_input;
  const std::size_t bins = two_sided ? fft_size : fft_size / 2 + 1;
  const std::size_t frames = 1 + (input.size() - analysis_window.size()) / hop;
  const double denominator = scaling == Scale::Density ? sample_rate_hz * analysis_window.energy()
                                                       : analysis_window.sum() * analysis_window.sum();
  if (!(denominator > 0.0) || !std::isfinite(denominator))
    throw std::invalid_argument("WelchPsd: invalid normalization");
  std::vector<double> power(bins, 0.0);
  std::vector<double> frequencies(bins);
  Eigen::FFT<double> fft;
  std::vector<cdouble> frame(fft_size);
  for (std::size_t index = 0; index < frames; ++index) {
    cdouble mean{};
    if (detrend_mean) {
      for (std::size_t n = 0; n < analysis_window.size(); ++n)
        mean += input[index * hop + n];
      mean /= static_cast<double>(analysis_window.size());
    }
    std::fill(frame.begin(), frame.end(), cdouble{});
    for (std::size_t n = 0; n < analysis_window.size(); ++n)
      frame[n] = (input[index * hop + n] - mean) * analysis_window.samples()[n];
    std::vector<cdouble> spectrum;
    fft.fwd(spectrum, frame);
    for (std::size_t k = 0; k < bins; ++k) {
      double value = std::norm(spectrum[k]) / denominator;
      const bool nyquist = fft_size % 2 == 0 && k == fft_size / 2;
      if (!two_sided && k > 0 && !nyquist)
        value *= 2.0;
      power[k] += value;
    }
  }
  for (std::size_t k = 0; k < bins; ++k) {
    if (average_segments)
      power[k] /= static_cast<double>(frames);
    const double bin = two_sided && k >= (fft_size + 1) / 2 ? static_cast<double>(k) - static_cast<double>(fft_size)
                                                            : static_cast<double>(k);
    frequencies[k] = sample_rate_hz * bin / static_cast<double>(fft_size);
  }
  power_values.swap(power);
  frequency_bins.swap(frequencies);
  frame_count = frames;
}

void WelchPsd::export_csv(const fs::path &prefix) const {
  if (power_values.empty())
    throw std::logic_error("WelchPsd: estimate before exporting");
  auto freqs = open_numeric_csv(prefix.string() + "_freqs.csv");
  auto values = open_numeric_csv(prefix.string() + "_vals.csv");
  for (double value : frequency_bins)
    freqs << value << '\n';
  for (double value : power_values)
    values << value << '\n';
}

// x[n] = e[n] - sum(a[k] * x[n-k-1]), with zero initial history.
template <std::floating_point T>
ArProcess<T>::ArProcess(std::vector<T> coefficients, T noise_variance, std::optional<uint64_t> seed)
    : coeffs(std::move(coefficients)), state(coeffs.size(), T{}),
      seed(seed ? *seed : std::random_device{}()), rng(seed) {
  if (!(noise_variance > T{}) || !std::isfinite(noise_variance))
    throw std::invalid_argument("ArProcess: innovation variance must be finite and positive");
  for (T coefficient : coeffs) {
    if (!std::isfinite(coefficient))
      throw std::invalid_argument("ArProcess: non-finite coefficient");
  }
  innovation = std::normal_distribution<T>(T{}, std::sqrt(noise_variance));
}

template <std::floating_point T>
T ArProcess<T>::process() {
  T sample = innovation(rng);
  if (state.empty())
    return sample;
  std::size_t index = head;
  for (T coefficient : coeffs) {
    sample -= coefficient * state[index];
    if (++index == state.size())
      index = 0;
  }
  head = head == 0 ? state.size() - 1 : head - 1;
  state[head] = sample;
  return sample;
}

template <std::floating_point T>
std::vector<T> ArProcess<T>::generate(std::size_t count) {
  std::vector<T> result(count);
  for (auto &sample : result)
    sample = process();
  return result;
}

template <std::floating_point T>
void ArProcess<T>::reset() {
  std::fill(state.begin(), state.end(), T{});
  head = 0;
  rng.seed(seed);
  innovation.reset();
}

template <std::floating_point T>
void ArProcess<T>::reset(uint64_t seed) {
  seed = seed;
  reset();
}

template <std::floating_point T>
std::vector<T> ArProcess<T>::get_state() const {
  std::vector<T> result(state.size());
  for (std::size_t i = 0; i < state.size(); ++i)
    result[i] = state[(head + i) % state.size()];
  return result;
}

template class ArProcess<float>;
template class ArProcess<double>;
template class ArProcess<long double>;
} // namespace adptsysc