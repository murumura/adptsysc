#include <adptsysc/dsplib.hh>
#include <fstream>
#include <iomanip>

namespace adptsysc {
namespace {
inline void require_positive_finite(double value, std::string_view name) {
  if (!(value > 0.0) || !std::isfinite(value))
    throw std::invalid_argument(std::string(name) + " must be finite and positive");
}

inline bool is_finite_complex(cdouble value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

inline bool roots_close(cdouble left, cdouble right) {
  const double tolerance = 1e-10 * std::max({1.0, std::abs(left), std::abs(right)});
  return std::abs(left - right) <= tolerance;
}

inline double checked_real_coefficient(cdouble value) {
  if (!is_finite_complex(value) || std::abs(value.imag()) > 1e-9 * std::max(1.0, std::abs(value.real())))
    throw std::invalid_argument("IirFilter: coefficient must be finite and real");
  return value.real();
}

std::vector<cdouble> solve_sos_polynomial_roots(double a, double b, double c) {
  // Wider intermediates avoid b*b overflowing for finite, large-gain SOS rows.
  // The resulting roots must still fit the public double-precision root type.
  using Wide = std::complex<long double>;
  std::vector<Wide> roots;
  if (a == 0.0) {
    if (b != 0.0)
      roots.emplace_back(-static_cast<long double>(c) / b);
  } else {
    const long double leading_coefficient = a;
    const long double linear_coefficient = b;
    const long double constant_coefficient = c;
    const Wide discriminant =
        std::sqrt(Wide(linear_coefficient * linear_coefficient - 4.0L * leading_coefficient * constant_coefficient));
    const Wide negative_numerator = -0.5L * (linear_coefficient + discriminant);
    const Wide positive_numerator = -0.5L * (linear_coefficient - discriminant);
    const Wide stable_numerator =
        std::abs(negative_numerator) >= std::abs(positive_numerator) ? negative_numerator : positive_numerator;
    if (stable_numerator == Wide{}) {
      roots.assign(2, Wide{});
    } else {
      roots.push_back(stable_numerator / leading_coefficient);
      roots.push_back(constant_coefficient / stable_numerator);
    }
  }
  std::vector<cdouble> result;
  for (const auto &root : roots) {
    const cdouble converted(static_cast<double>(root.real()), static_cast<double>(root.imag()));
    if (!is_finite_complex(converted))
      throw std::invalid_argument("IirFilter::set_sos: root outside double precision range");
    result.push_back(converted);
  }
  return result;
}

using ConjugateRootPair = std::array<cdouble, 2>;

std::vector<ConjugateRootPair> pair_real_and_conjugate_roots(std::vector<cdouble> roots) {
  for (auto root : roots) {
    if (!is_finite_complex(root))
      throw std::invalid_argument("IirFilter: roots must be finite; infinity is represented by relative degree");
  }
  std::sort(roots.begin(), roots.end(), [](auto a, auto b) {
    if (std::abs(a) != std::abs(b))
      return std::abs(a) < std::abs(b);
    if (a.real() != b.real())
      return a.real() < b.real();
    return a.imag() < b.imag();
  });
  std::vector<ConjugateRootPair> pairs;
  std::vector<double> reals;
  while (!roots.empty()) {
    const cdouble root = roots.back();
    roots.pop_back();
    if (roots_close(root, cdouble(root.real()))) {
      reals.push_back(root.real());
      continue;
    }
    auto match = std::find_if(roots.begin(), roots.end(), [&](auto r) {
      return roots_close(r, std::conj(root));
    });
    if (match == roots.end())
      throw std::invalid_argument("IirFilter: a complex root lacks its conjugate");
    const cdouble average = 0.5 * (root + std::conj(*match));
    pairs.push_back({average, std::conj(average)});
    roots.erase(match);
  }
  std::sort(reals.begin(), reals.end());
  for (std::size_t i = 0; i < reals.size(); i += 2)
    pairs.push_back({cdouble(reals[i]), cdouble(i + 1 < reals.size() ? reals[i + 1] : 0.0)});
  return pairs;
}

inline std::array<double, 3> real_polynomial_from_root_pair(const ConjugateRootPair &pair) {
  const double root_sum = checked_real_coefficient(pair[0] + pair[1]);
  const double root_product = checked_real_coefficient(pair[0] * pair[1]);
  return {1.0, -root_sum, root_product};
}
} // namespace

template <DspSampleT T>
void IirFilter<T>::require_domain(Domain expected_domain) const {
  if (domain != expected_domain)
    throw std::logic_error("IirFilter: operation requires the other frequency domain");
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::from_roots(Roots next_zeros, Roots next_poles, double next_gain, Domain expected_domain) {
  if (!std::isfinite(next_gain) || (expected_domain != Domain::Analog && expected_domain != Domain::Digital))
    throw std::invalid_argument("IirFilter: invalid gain/domain");
  if (expected_domain == Domain::Analog && next_zeros.size() > next_poles.size())
    throw std::invalid_argument("IirFilter: analog transfer function must be proper");
  // Validate full conjugate pairs rather than silently dropping imaginary coefficients.
  (void)pair_real_and_conjugate_roots(next_zeros);
  (void)pair_real_and_conjugate_roots(next_poles);
  IirFilter filter;
  filter.domain = expected_domain;
  filter.zeros = std::move(next_zeros);
  filter.poles = std::move(next_poles);
  filter.gain = next_gain;
  if (expected_domain == Domain::Digital)
    filter.build_sos();
  else {
    filter.sos.clear();
    filter.state.clear();
  }
  return filter;
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::butterworth(std::size_t order) {
  if (order == 0)
    throw std::invalid_argument("IirFilter::butterworth: order must be positive");
  const double order_value = static_cast<double>(order);
  const double angle_step = kPiDouble / order_value;
  const double first_angle = 0.5 * kPiDouble + 0.5 * angle_step;
  Roots next_poles;
  next_poles.reserve(order);
  for (std::size_t i = 0; i < order; ++i) {
    const double angle = first_angle + static_cast<double>(i) * angle_step;
    next_poles.emplace_back(std::polar(1.0, angle));
  }
  return from_roots({}, std::move(next_poles), 1.0, Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::chebyshev1(std::size_t order, double ripple_db) {
  if (order == 0)
    throw std::invalid_argument("IirFilter::chebyshev1: order must be positive");
  require_positive_finite(ripple_db, "ripple_db");
  const double ripple_exponent = std::log(10.0) * ripple_db / 10.0;
  const double ripple_power = std::expm1(ripple_exponent);
  const double epsilon = std::sqrt(ripple_power);
  if (!(epsilon > 0.0) || !std::isfinite(epsilon))
    throw std::invalid_argument("IirFilter::chebyshev1: unrepresentable ripple");
  const double order_value = static_cast<double>(order);
  const double mu = std::asinh(1.0 / epsilon) / order_value;
  const double angle_step = kPiDouble / order_value;
  const double real_scale = -std::sinh(mu);
  const double imag_scale = std::cosh(mu);
  Roots next_poles;
  next_poles.reserve(order);
  for (std::size_t i = 0; i < order; ++i) {
    const double theta = (static_cast<double>(i) + 0.5) * angle_step;
    const double real_part = real_scale * std::sin(theta);
    const double imag_part = imag_scale * std::cos(theta);
    next_poles.emplace_back(real_part, imag_part);
  }
  const cdouble pole_product =
      std::accumulate(next_poles.begin(), next_poles.end(), cdouble(1.0), [](cdouble product, cdouble pole) {
        return product * (-pole);
      });
  double next_gain = checked_real_coefficient(pole_product);
  if (order % 2 == 0)
    next_gain /= std::sqrt(1.0 + epsilon * epsilon);
  return from_roots({}, std::move(next_poles), next_gain, Domain::Analog);
}

template <DspSampleT T>
double IirFilter<T>::prewarp(double frequency, double fs) {
  require_positive_finite(fs, "fs");
  if (!(frequency > 0.0 && frequency < fs / 2.0))
    throw std::invalid_argument("IirFilter::prewarp: require 0 < frequency < fs/2");
  const double normalized_frequency = frequency / fs;
  const double digital_half_angle = kPiDouble * normalized_frequency;
  const double warped = 2.0 * fs * std::tan(digital_half_angle);
  require_positive_finite(warped, "prewarped frequency");
  return warped;
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::lowpass(double cutoff) const {
  require_domain(Domain::Analog);
  require_positive_finite(cutoff, "cutoff");
  auto next_zeros = zeros;
  auto next_poles = poles;
  for (auto &root : next_zeros)
    root *= cutoff;
  for (auto &root : next_poles)
    root *= cutoff;
  const auto degree = next_poles.size() - next_zeros.size();
  return from_roots(std::move(next_zeros), std::move(next_poles), gain * std::pow(cutoff, static_cast<double>(degree)),
                    Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::highpass(double cutoff) const {
  require_domain(Domain::Analog);
  require_positive_finite(cutoff, "cutoff");
  Roots next_zeros;
  Roots next_poles;
  cdouble factor(gain);
  for (auto root : zeros) {
    if (root == cdouble{})
      factor *= cutoff;
    else {
      next_zeros.push_back(cutoff / root);
      factor *= -root;
    }
  }
  for (auto root : poles) {
    if (root == cdouble{})
      throw std::invalid_argument("IirFilter::highpass: a pole at zero maps to infinity");
    next_poles.push_back(cutoff / root);
    factor /= -root;
  }
  next_zeros.insert(next_zeros.end(), poles.size() - zeros.size(), cdouble{});
  return from_roots(std::move(next_zeros), std::move(next_poles), checked_real_coefficient(factor), Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::bandpass(double center, double bandwidth) const {
  require_domain(Domain::Analog);
  require_positive_finite(center, "center");
  require_positive_finite(bandwidth, "bandwidth");
  auto transform = [=](const Roots &roots) {
    Roots result;
    for (auto root : roots) {
      const cdouble half = 0.5 * bandwidth * root;
      const cdouble disc = std::sqrt(half * half - center * center);
      result.push_back(half + disc);
      result.push_back(half - disc);
    }
    return result;
  };
  auto next_zeros = transform(zeros);
  auto next_poles = transform(poles);
  const std::size_t degree = poles.size() - zeros.size();
  next_zeros.insert(next_zeros.end(), degree, cdouble{});
  return from_roots(std::move(next_zeros), std::move(next_poles),
                    gain * std::pow(bandwidth, static_cast<double>(degree)), Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::bandstop(double center, double bandwidth) const {
  require_domain(Domain::Analog);
  require_positive_finite(center, "center");
  require_positive_finite(bandwidth, "bandwidth");
  Roots next_zeros;
  Roots next_poles;
  cdouble factor(gain);
  auto append = [=](Roots &result, cdouble root) {
    const cdouble half = 0.5 * bandwidth / root;
    const cdouble disc = std::sqrt(half * half - center * center);
    result.push_back(half + disc);
    result.push_back(half - disc);
  };
  for (auto root : zeros) {
    if (root == cdouble{}) {
      next_zeros.emplace_back(0.0);
      factor *= bandwidth;
    } else {
      append(next_zeros, root);
      factor *= -root;
    }
  }
  for (auto root : poles) {
    if (root == cdouble{})
      throw std::invalid_argument("IirFilter::bandstop: a pole at zero maps to infinity");
    append(next_poles, root);
    factor /= -root;
  }
  for (std::size_t i = 0; i < poles.size() - zeros.size(); ++i) {
    next_zeros.emplace_back(0.0, center);
    next_zeros.emplace_back(0.0, -center);
  }
  return from_roots(std::move(next_zeros), std::move(next_poles), checked_real_coefficient(factor), Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::bilinear(double fs) const {
  require_domain(Domain::Analog);
  require_positive_finite(fs, "fs");
  Roots next_zeros;
  Roots next_poles;
  cdouble factor(gain);
  for (auto root : zeros) {
    if (2.0 * fs == root)
      throw std::invalid_argument("IirFilter::bilinear: a zero maps to infinity");
    next_zeros.push_back((2.0 * fs + root) / (2.0 * fs - root));
    factor *= 2.0 * fs - root;
  }
  for (auto root : poles) {
    next_poles.push_back((2.0 * fs + root) / (2.0 * fs - root));
    factor /= 2.0 * fs - root;
  }
  next_zeros.insert(next_zeros.end(), poles.size() - zeros.size(), cdouble(-1.0));
  return from_roots(std::move(next_zeros), std::move(next_poles), checked_real_coefficient(factor));
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::inverse_bilinear(double fs) const {
  require_domain(Domain::Digital);
  require_positive_finite(fs, "fs");
  if (delay != 0 || zeros.size() > poles.size())
    throw std::invalid_argument("IirFilter::retune: requires a proper lowpass without explicit delays");
  auto balanced = zeros;
  balanced.resize(poles.size(), cdouble{}); // zeros at z=0 are inert in the q representation.
  Roots next_zeros;
  Roots next_poles;
  cdouble factor(gain);
  for (auto root : balanced) {
    if (roots_close(root, cdouble(-1.0)))
      continue; // z=-1 is an analog zero at infinity.
    const cdouble s = 2.0 * fs * (root - 1.0) / (root + 1.0);
    next_zeros.push_back(s);
    factor /= 2.0 * fs - s;
  }
  for (auto root : poles) {
    if (roots_close(root, cdouble(-1.0)))
      throw std::invalid_argument("IirFilter::retune: pole at z=-1");
    const cdouble s = 2.0 * fs * (root - 1.0) / (root + 1.0);
    next_poles.push_back(s);
    factor *= 2.0 * fs - s;
  }
  return from_roots(std::move(next_zeros), std::move(next_poles), checked_real_coefficient(factor), Domain::Analog);
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::retune(FilterType type, double source_cutoff, double source_fs, double f1, double f2,
                                  double fs) const {
  const auto prototype = inverse_bilinear(source_fs).lowpass(1.0 / prewarp(source_cutoff, source_fs));
  const double edge = prewarp(f1, fs);
  switch (type) {
  case FilterType::Lowpass:
    return prototype.lowpass(edge).bilinear(fs);
  case FilterType::Highpass:
    return prototype.highpass(edge).bilinear(fs);
  case FilterType::Bandpass:
  case FilterType::Bandstop: {
    if (!(f2 > f1))
      throw std::invalid_argument("IirFilter::retune: require f2 > f1");
    const double upper = prewarp(f2, fs);
    const double center = std::sqrt(edge) * std::sqrt(upper);
    const double bandwidth = upper - edge;
    if (type == FilterType::Bandpass)
      return prototype.bandpass(center, bandwidth).bilinear(fs);
    return prototype.bandstop(center, bandwidth).bilinear(fs);
  }
  default:
    throw std::invalid_argument("IirFilter::retune: unknown type");
  }
}

template <DspSampleT T>
IirFilter<T> IirFilter<T>::design(Prototype prototype, FilterType type, std::size_t order, double f1, double f2,
                                  double fs, double ripple_db) {
  IirFilter analog;
  switch (prototype) {
  case Prototype::Butterworth:
    analog = butterworth(order);
    break;
  case Prototype::Chebyshev1:
    analog = chebyshev1(order, ripple_db);
    break;
  default:
    throw std::invalid_argument("IirFilter::design: unknown prototype");
  }
  const double edge = prewarp(f1, fs);
  switch (type) {
  case FilterType::Lowpass:
    return analog.lowpass(edge).bilinear(fs);
  case FilterType::Highpass:
    return analog.highpass(edge).bilinear(fs);
  case FilterType::Bandpass:
  case FilterType::Bandstop: {
    if (!(f2 > f1))
      throw std::invalid_argument("IirFilter::design: require f2 > f1");
    const double upper = prewarp(f2, fs);
    const double center = std::sqrt(edge) * std::sqrt(upper);
    const double bandwidth = upper - edge;
    if (type == FilterType::Bandpass)
      return analog.bandpass(center, bandwidth).bilinear(fs);
    return analog.bandstop(center, bandwidth).bilinear(fs);
  }
  default:
    throw std::invalid_argument("IirFilter::design: unknown type");
  }
}

template <DspSampleT T>
void IirFilter<T>::build_sos() {
  std::size_t count = std::max(zeros.size(), poles.size());
  count += count % 2;
  auto next_zeros = zeros;
  auto next_poles = poles;
  next_zeros.resize(count, cdouble{});
  next_poles.resize(count, cdouble{});
  auto numerator = pair_real_and_conjugate_roots(next_zeros);
  auto denominator = pair_real_and_conjugate_roots(next_poles);
  std::sort(denominator.begin(), denominator.end(), [](const auto &a, const auto &b) {
    return std::max(std::abs(a[0]), std::abs(a[1])) < std::max(std::abs(b[0]), std::abs(b[1]));
  });
  std::vector<Sos> sections;
  if (count == 0) {
    sections.push_back({gain, 0.0, 0.0, 1.0, 0.0, 0.0});
  } else {
    // Equal logarithmic gain per section avoids placing the full tiny gain in one row.
    const double section_gain = std::pow(std::abs(gain), 1.0 / static_cast<double>(denominator.size()));
    for (const auto &pair : denominator) {
      auto distance = [&](const ConjugateRootPair &z) {
        return std::min(std::abs(pair[0] - z[0]) + std::abs(pair[1] - z[1]),
                        std::abs(pair[0] - z[1]) + std::abs(pair[1] - z[0]));
      };
      auto closest = std::min_element(numerator.begin(), numerator.end(), [&](const auto &a, const auto &b) {
        return distance(a) < distance(b);
      });
      const auto b = real_polynomial_from_root_pair(*closest);
      const auto a = real_polynomial_from_root_pair(pair);
      const double next_gain = sections.empty() && gain < 0.0 ? -section_gain : section_gain;
      sections.push_back({next_gain * b[0], next_gain * b[1], next_gain * b[2], a[0], a[1], a[2]});
      numerator.erase(closest);
    }
  }
  using Scalar = typename scalar_of<T>::type;
  for (const auto &section : sections) {
    for (double value : section) {
      if (!std::isfinite(value) || !std::isfinite(static_cast<Scalar>(value)))
        throw std::invalid_argument("IirFilter: coefficient outside sample precision range");
    }
  }
  sos = std::move(sections);
  state.assign(sos.size(), std::array<T, 2>{});
}

template <DspSampleT T>
void IirFilter<T>::set_sos(std::vector<Sos> sections) {
  if (sections.empty())
    throw std::invalid_argument("IirFilter::set_sos: empty cascade");
  Roots next_zeros;
  Roots next_poles;
  double next_gain = 1.0;
  std::size_t next_delay = 0;
  using Scalar = typename scalar_of<T>::type;
  for (auto &row : sections) {
    if (row[3] == 0.0)
      throw std::invalid_argument("IirFilter::set_sos: a0 must not be zero");
    const double a0 = row[3];
    for (auto &value : row) {
      value /= a0;
      if (!std::isfinite(value) || !std::isfinite(static_cast<Scalar>(value)))
        throw std::invalid_argument("IirFilter::set_sos: non-finite/unrepresentable coefficient");
    }
    const auto den = solve_sos_polynomial_roots(1.0, row[4], row[5]);
    next_poles.insert(next_poles.end(), den.begin(), den.end());
    std::size_t first = 0;
    while (first < 3 && row[first] == 0.0)
      ++first;
    if (first == 3) {
      next_gain = 0.0;
      continue;
    }
    next_delay += first;
    next_gain *= row[first];
    Roots num;
    if (first == 0)
      num = solve_sos_polynomial_roots(row[0], row[1], row[2]);
    else if (first == 1)
      num = solve_sos_polynomial_roots(0.0, row[1], row[2]);
    next_zeros.insert(next_zeros.end(), num.begin(), num.end());
  }
  if (!std::isfinite(next_gain))
    throw std::invalid_argument("IirFilter::set_sos: gain overflow");
  const bool size_changed = sections.size() != sos.size();
  std::vector<std::array<T, 2>> next_state(sections.size());
  // Commit only after all validation and allocation have succeeded.
  sos.swap(sections);
  zeros.swap(next_zeros);
  poles.swap(next_poles);
  state.swap(next_state);
  gain = next_gain;
  delay = next_delay;
  domain = Domain::Digital;
  if (size_changed)
    clear_parameter_binding();
  else
    sync_parameter_buffers();
}

template <DspSampleT T>
bool IirFilter<T>::is_stable() const noexcept {
  return std::all_of(poles.begin(), poles.end(), [&](auto root) {
    return domain == Domain::Digital ? std::abs(root) < 1.0 : root.real() < 0.0;
  });
}

template <DspSampleT T>
cdouble IirFilter<T>::evaluate(cdouble point) const {
  if (!is_finite_complex(point))
    throw std::invalid_argument("IirFilter::evaluate: non-finite point");
  if (domain == Domain::Analog) {
    cdouble value(gain);
    for (auto root : zeros)
      value *= point - root;
    for (auto root : poles)
      value /= point - root;
    return value;
  }
  if (point == cdouble{})
    throw std::invalid_argument("IirFilter::evaluate: z must not be zero");
  const cdouble q = 1.0 / point;
  cdouble value(1.0);
  for (const auto &row : sos)
    value *= ((row[2] * q + row[1]) * q + row[0]) / ((row[5] * q + row[4]) * q + row[3]);
  return value;
}

template <DspSampleT T>
cdouble IirFilter<T>::response(double frequency, double fs) const {
  require_domain(Domain::Digital);
  require_positive_finite(fs, "fs");
  if (!std::isfinite(frequency))
    throw std::invalid_argument("IirFilter::response: non-finite frequency");
  return evaluate(std::polar(1.0, 2.0 * kPiDouble * frequency / fs));
}

template <DspSampleT T>
void IirFilter<T>::export_zpk(const fs::path &prefix) const {
  auto write_roots = [&](std::string_view suffix, const Roots &roots) {
    std::ofstream out(prefix.string() + std::string(suffix));
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "real,imag,mult\n";
    for (auto root : roots)
      out << root.real() << ',' << root.imag() << ",1\n";
  };
  write_roots("_zeros.csv", zeros);
  write_roots("_poles.csv", poles);
  std::ofstream meta(prefix.string() + "_meta.txt");
  meta.exceptions(std::ios::badbit | std::ios::failbit);
  meta << std::setprecision(17) << "title=IIR filter\nk=" << gain << "\ndelay=" << delay << "\n";
}

template <DspSampleT T>
json IirFilter<T>::get_hyperparams() const {
  json config = {{"otype", "iir_filter"}, {"n_params", n_params()}};
  if (domain == Domain::Digital) {
    config["domain"] = "digital";
    config["n_sections"] = sos.size();
    config["sos_order"] = "b0,b1,b2,a0,a1,a2";
    config["sos"] = sos;
  } else {
    const auto serialize_roots = [](const Roots &roots) {
      json values = json::array();
      for (cdouble root : roots)
        values.push_back({root.real(), root.imag()});
      return values;
    };
    config["domain"] = "analog";
    config["zeros"] = serialize_roots(zeros);
    config["poles"] = serialize_roots(poles);
    config["gain"] = gain;
  }
  return config;
}

template <DspSampleT T>
void IirFilter<T>::update_hyperparams(const json &config) {
  if (!config.is_object())
    throw std::invalid_argument("IirFilter::update_hyperparams: expected a coefficient object");
  if (config.contains("otype") && config.at("otype") != "iir_filter")
    throw std::invalid_argument("IirFilter::update_hyperparams: otype must be iir_filter");

  const auto read_real = [](const json &value) {
    if (!value.is_number())
      throw std::invalid_argument("IirFilter::update_hyperparams: coefficient components must be numbers");
    const double result = value.get<double>();
    if (!std::isfinite(result))
      throw std::invalid_argument("IirFilter::update_hyperparams: non-finite coefficient");
    return result;
  };
  const auto check_metadata = [&](const IirFilter &candidate) {
    if (config.contains("n_params") && config.at("n_params") != candidate.n_params())
      throw std::invalid_argument("IirFilter::update_hyperparams: n_params does not match coefficients");
    if (config.contains("n_sections") && config.at("n_sections") != candidate.get_num_sections())
      throw std::invalid_argument("IirFilter::update_hyperparams: n_sections does not match coefficients");
  };
  const json requested_domain = config.value("domain", json("digital"));
  if (requested_domain != "digital" && requested_domain != "analog")
    throw std::invalid_argument("IirFilter::update_hyperparams: domain must be digital or analog");

  if (config.contains("sos")) {
    if (requested_domain != "digital" || !config.at("sos").is_array())
      throw std::invalid_argument("IirFilter::update_hyperparams: SOS coefficients require the digital domain");
    if (config.contains("sos_order") && config.at("sos_order") != "b0,b1,b2,a0,a1,a2")
      throw std::invalid_argument("IirFilter::update_hyperparams: unsupported SOS coefficient order");
    if (config.contains("zeros") || config.contains("poles") || config.contains("gain"))
      throw std::invalid_argument("IirFilter::update_hyperparams: choose either SOS or root coefficients");
    std::vector<Sos> sections;
    for (const auto &row : config.at("sos")) {
      if (!row.is_array() || row.size() != 6)
        throw std::invalid_argument("IirFilter::update_hyperparams: each SOS row must have six coefficients");
      Sos section;
      for (std::size_t i = 0; i < section.size(); ++i)
        section[i] = read_real(row[i]);
      sections.push_back(section);
    }
    const IirFilter candidate(std::move(sections));
    check_metadata(candidate);
    set_sos(candidate.sos);
    return;
  }

  if (!config.contains("zeros") || !config.contains("poles") || !config.contains("gain"))
    throw std::invalid_argument("IirFilter::update_hyperparams: expected SOS or zeros/poles/gain coefficients");
  const auto read_roots = [&](const json &values) {
    if (!values.is_array())
      throw std::invalid_argument("IirFilter::update_hyperparams: roots must be arrays of [real,imag]");
    Roots roots;
    for (const auto &value : values) {
      if (!value.is_array() || value.size() != 2)
        throw std::invalid_argument("IirFilter::update_hyperparams: each root must be [real,imag]");
      roots.emplace_back(read_real(value[0]), read_real(value[1]));
    }
    return roots;
  };
  const Domain next_domain = requested_domain == "analog" ? Domain::Analog : Domain::Digital;
  const auto candidate = from_roots(read_roots(config.at("zeros")), read_roots(config.at("poles")),
                                    read_real(config.at("gain")), next_domain);
  check_metadata(candidate);
  if (next_domain == Domain::Digital)
    set_sos(candidate.sos);
  else
    *this = candidate;
}

template <DspSampleT T>
void IirFilter<T>::set_params_impl(T *parameters, T *inference_params, T *gradients) {
  try {
    if (!parameters) {
      if (inference_params || gradients)
        throw std::invalid_argument("IirFilter::set_params: parameters must accompany inference/gradient buffers");
      clear_parameter_binding();
      return;
    }
    require_domain(Domain::Digital);
    std::vector<Sos> sections(sos.size());
    for (std::size_t section = 0; section < sections.size(); ++section) {
      for (std::size_t coefficient = 0; coefficient < 6; ++coefficient) {
        const T value = parameters[6 * section + coefficient];
        if (std::imag(value) != 0.0)
          throw std::invalid_argument("IirFilter::set_params: SOS coefficients must be real");
        sections[section][coefficient] = static_cast<double>(std::real(value));
      }
    }
    this->params = parameters;
    this->infer_params = inference_params;
    this->grads = gradients;
    set_sos(std::move(sections));
    bound_buffers = {parameters, inference_params, gradients};
  } catch (...) {
    this->params = bound_buffers[0];
    this->infer_params = bound_buffers[1];
    this->grads = bound_buffers[2];
    throw;
  }
}

template <DspSampleT T>
void IirFilter<T>::init_params(float *full_precision) {
  require_domain(Domain::Digital);
  if (!full_precision)
    throw std::invalid_argument("IirFilter::init_params: null output buffer");
  std::vector<float> initial;
  initial.reserve(n_params());
  for (const auto &row : sos) {
    for (double value : row) {
      const float coefficient = static_cast<float>(value);
      if (!std::isfinite(coefficient))
        throw std::invalid_argument("IirFilter::init_params: coefficient outside float range");
      initial.push_back(coefficient);
    }
  }
  std::copy(initial.begin(), initial.end(), full_precision);
}

template class IirFilter<float>;
template class IirFilter<double>;
template class IirFilter<cfloat>;
template class IirFilter<cdouble>;
} // namespace adptsysc
