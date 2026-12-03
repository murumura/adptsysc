#include <adptsysc/dsplib.hh>

namespace adptsysc {

template <DspSampleT T>
void FirFilter<T>::set_taps(std::vector<T> input_taps) {
  if (input_taps.empty())
    throw std::invalid_argument("FirFilter::set_taps: taps must not be empty");
  for (const auto &tap : input_taps) {
    if (!std::isfinite(std::real(tap)) || !std::isfinite(std::imag(tap)))
      throw std::invalid_argument("FirFilter::set_taps: non-finite coefficient");
  }

  const bool size_changed = input_taps.size() != taps.size();
  std::vector<T> next_state(input_taps.size(), T{});
  taps.swap(input_taps);
  state.swap(next_state);
  head = 0;

  // Raw buffers have the old extent; a length change must detach them.
  if (size_changed)
    clear_parameter_binding();
  else
    sync_parameter_buffers();
}

template <DspSampleT T>
json FirFilter<T>::get_hyperparams() const {
  json coefficients = json::array();
  for (const auto &tap : taps) {
    if constexpr (is_complex_v<T>)
      coefficients.push_back({tap.real(), tap.imag()});
    else
      coefficients.push_back(tap);
  }
  return {{"otype", "fir_filter"}, {"n_taps", taps.size()}, {"taps", std::move(coefficients)}};
}

template <DspSampleT T>
void FirFilter<T>::update_hyperparams(const json &config) {
  if (!config.is_object() || !config.contains("taps") || !config.at("taps").is_array())
    throw std::invalid_argument("FirFilter::update_hyperparams: expected an object containing a taps array");
  if (config.contains("otype") && config.at("otype") != "fir_filter")
    throw std::invalid_argument("FirFilter::update_hyperparams: otype must be fir_filter");

  const auto &coefficients = config.at("taps");
  if (config.contains("n_taps") && config.at("n_taps") != coefficients.size())
    throw std::invalid_argument("FirFilter::update_hyperparams: n_taps does not match taps");

  const auto read_component = [](const json &value) {
    if (!value.is_number())
      throw std::invalid_argument("FirFilter::update_hyperparams: coefficient components must be numbers");
    return value.get<double>();
  };
  using Scalar = typename scalar_of<T>::type;
  std::vector<T> next_taps;
  next_taps.reserve(coefficients.size());
  for (const auto &coefficient : coefficients) {
    double real;
    double imag = 0.0;
    if (coefficient.is_array()) {
      if (coefficient.size() != 2)
        throw std::invalid_argument("FirFilter::update_hyperparams: complex taps use [real,imag]");
      real = read_component(coefficient[0]);
      imag = read_component(coefficient[1]);
    } else {
      real = read_component(coefficient);
    }
    const Scalar real_part = static_cast<Scalar>(real);
    const Scalar imag_part = static_cast<Scalar>(imag);
    if (!std::isfinite(real_part) || !std::isfinite(imag_part))
      throw std::invalid_argument("FirFilter::update_hyperparams: coefficient outside sample precision range");
    if constexpr (is_complex_v<T>) {
      next_taps.emplace_back(real_part, imag_part);
    } else {
      if (imag != 0.0)
        throw std::invalid_argument("FirFilter::update_hyperparams: non-real tap for a real filter");
      next_taps.push_back(real_part);
    }
  }
  set_taps(std::move(next_taps));
}

template <DspSampleT T>
void FirFilter<T>::set_params_impl(T *parameters, T *inference_params, T *gradients) {
  try {
    if (!parameters) {
      if (inference_params || gradients)
        throw std::invalid_argument("FirFilter::set_params: parameters must accompany inference/gradient buffers");
      clear_parameter_binding();
      return;
    }
    std::vector<T> next_taps(parameters, parameters + n_params());
    this->params = parameters;
    this->infer_params = inference_params;
    this->grads = gradients;
    set_taps(std::move(next_taps));
    bound_buffers = {parameters, inference_params, gradients};
  } catch (...) {
    this->params = bound_buffers[0];
    this->infer_params = bound_buffers[1];
    this->grads = bound_buffers[2];
    throw;
  }
}

template <DspSampleT T>
void FirFilter<T>::init_params(float *full_precision) {
  if (!full_precision)
    throw std::invalid_argument("FirFilter::init_params: null output buffer");
  std::vector<float> initial;
  initial.reserve(taps.size());
  for (const auto &tap : taps) {
    if (std::imag(tap) != 0.0)
      throw std::invalid_argument("FirFilter::init_params: use JSON or set_params(T*) for complex coefficients");
    const float coefficient = static_cast<float>(std::real(tap));
    if (!std::isfinite(coefficient))
      throw std::invalid_argument("FirFilter::init_params: coefficient outside float range");
    initial.push_back(coefficient);
  }
  std::copy(initial.begin(), initial.end(), full_precision);
}

template <DspSampleT T>
FirFilter<T> FirFilter<T>::design(FilterType type, std::size_t ntaps, double f1, double f2, WindowType window,
                                  double fs, bool normalize, double window_parameter) {
  return design(type, f1, f2, Window(ntaps, window, window_parameter), fs, normalize);
}

template <DspSampleT T>
FirFilter<T> FirFilter<T>::design(FilterType type, double f1, double f2, const Window &window, double fs,
                                  bool normalize) {
  const bool valid_sample_rate = fs > 0.0 && std::isfinite(fs);
  const bool valid_lower_edge = f1 > 0.0 && f1 < fs / 2.0;
  if (!valid_sample_rate || !valid_lower_edge || window.size() == 0)
    throw std::invalid_argument("FirFilter::design: require nonempty window and 0 < f1 < fs/2");
  const bool has_two_edges = type == FilterType::Bandpass || type == FilterType::Bandstop;
  if (has_two_edges && !(f2 > f1 && f2 < fs / 2.0))
    throw std::invalid_argument("FirFilter::design: require f1 < f2 < fs/2");
  const bool passes_nyquist = type == FilterType::Highpass || type == FilterType::Bandstop;
  if (passes_nyquist && window.size() % 2 == 0)
    throw std::invalid_argument("FirFilter::design: a Nyquist passband requires an odd number of taps");

  const auto &weights = window.samples();
  for (std::size_t n = 0; n < weights.size() / 2; ++n) {
    if (std::abs(weights[n] - weights[weights.size() - 1 - n]) > 1e-12)
      throw std::invalid_argument("FirFilter::design: window must be symmetric");
  }
  // sinc(x) = sin(pi*x)/(pi*x), including its removable singularity.
  const auto normalized_sinc = [](double x) {
    return x == 0.0 ? 1.0 : std::sin(kPiDouble * x) / (kPiDouble * x);
  };
  const double lower_cutoff = f1 / fs;
  const double upper_cutoff = f2 / fs;
  const double center_index = static_cast<double>(weights.size() - 1) / 2.0;
  std::vector<double> coefficients(weights.size());
  for (std::size_t n = 0; n < weights.size(); ++n) {
    const double centered_index = static_cast<double>(n) - center_index;
    const double lower_argument = 2.0 * lower_cutoff * centered_index;
    const double upper_argument = 2.0 * upper_cutoff * centered_index;
    const double lower_lowpass = 2.0 * lower_cutoff * normalized_sinc(lower_argument);
    const double upper_lowpass = 2.0 * upper_cutoff * normalized_sinc(upper_argument);
    const double impulse = centered_index == 0.0 ? 1.0 : 0.0;
    double value;
    switch (type) {
    case FilterType::Lowpass:
      value = lower_lowpass;
      break;
    case FilterType::Highpass:
      value = impulse - lower_lowpass;
      break;
    case FilterType::Bandpass:
      value = upper_lowpass - lower_lowpass;
      break;
    case FilterType::Bandstop:
      value = impulse - upper_lowpass + lower_lowpass;
      break;
    default:
      throw std::invalid_argument("FirFilter::design: unknown filter type");
    }
    coefficients[n] = value * weights[n];
  }
  if (normalize) {
    double reference_frequency = 0.0;
    if (type == FilterType::Highpass)
      reference_frequency = 0.5;
    else if (type == FilterType::Bandpass)
      reference_frequency = (lower_cutoff + upper_cutoff) / 2.0;
    const double reference_omega = 2.0 * kPiDouble * reference_frequency;
    double gain = 0.0;
    for (std::size_t n = 0; n < coefficients.size(); ++n) {
      const double centered_index = static_cast<double>(n) - center_index;
      gain += coefficients[n] * std::cos(reference_omega * centered_index);
    }
    if (!std::isfinite(gain) || std::abs(gain) < std::numeric_limits<double>::epsilon())
      throw std::invalid_argument("FirFilter::design: zero normalization gain");
    for (auto &value : coefficients)
      value /= gain;
  }
  std::vector<T> designed_taps;
  designed_taps.reserve(coefficients.size());
  for (double value : coefficients)
    designed_taps.emplace_back(value);
  return FirFilter(std::move(designed_taps));
}

template <DspSampleT T>
cdouble FirFilter<T>::response(double frequency, double fs) const {
  if (!(fs > 0.0) || !std::isfinite(fs) || !std::isfinite(frequency))
    throw std::invalid_argument("FirFilter::response: invalid frequency/sample rate");
  const double omega = 2.0 * kPiDouble * frequency / fs;
  const cdouble inverse_z = std::polar(1.0, -omega);
  cdouble result{};
  for (auto tap = taps.rbegin(); tap != taps.rend(); ++tap)
    result = result * inverse_z + cdouble(*tap);
  return result;
}

template class FirFilter<float>;
template class FirFilter<double>;
template class FirFilter<cfloat>;
template class FirFilter<cdouble>;
} // namespace adptsysc
