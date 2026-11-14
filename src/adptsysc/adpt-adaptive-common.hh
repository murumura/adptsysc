#pragma once

#include <adptsysc/object.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

namespace adptsysc {

std::string to_lower(std::string value);
std::string to_upper(std::string value);
bool eq_nocase(const std::string& lhs, const std::string& rhs);

template <typename SampleT>
struct AFStepState {
  using SampleVec = Eigen::Matrix<SampleT, Eigen::Dynamic, 1>;

  Eigen::Ref<const SampleVec> x;
  SampleT d;
};

template <typename T>
T get_scalar_sign(const T& x, double eps = 1e-12) {
  const auto magnitude = std::abs(x);
  if (magnitude <= eps) {
    return T(0);
  }
  return Eigen::numext::conj(x) / magnitude;
}

template <typename Vec>
Vec get_vector_sign(const Vec& x, double eps = 1e-12) {
  Vec result = Vec::Zero(x.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const auto magnitude = std::abs(x[i]);
    if (magnitude > eps) {
      result[i] = x[i] / magnitude;
    }
  }
  return result;
}

namespace adaptive_detail {

template <typename T>
T real_param(const json& params, const char* key, T fallback) {
  const T value = params.value(key, fallback);
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string(key) + " must be finite");
  }
  return value;
}

inline std::size_t size_param(const json& params, const char* key, std::size_t fallback) {
  if (!params.contains(key)) {
    return fallback;
  }
  const auto& value = params.at(key);
  if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0)) {
    throw std::invalid_argument(std::string(key) + " must be a nonnegative integer");
  }
  const auto result = value.get<std::uint64_t>();
  if (result > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max() / 2)) {
    throw std::invalid_argument(std::string(key) + " exceeds the supported dimension");
  }
  return static_cast<std::size_t>(result);
}

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

template <typename T>
json scalar_json(const T& value) {
  if constexpr (Eigen::NumTraits<T>::IsComplex) {
    return json::array({value.real(), value.imag()});
  } else {
    return value;
  }
}

template <typename T>
T scalar_value(const json& value) {
  T result;
  if constexpr (Eigen::NumTraits<T>::IsComplex) {
    using RealT = typename Eigen::NumTraits<T>::Real;
    require(value.is_array() && value.size() == 2, "invalid complex checkpoint scalar");
    result = T(value.at(0).get<RealT>(), value.at(1).get<RealT>());
  } else {
    result = value.get<T>();
  }
  require(std::isfinite(std::abs(result)), "checkpoint scalar must be finite");
  return result;
}

template <typename Derived>
json matrix_json(const Eigen::MatrixBase<Derived>& value) {
  json values = json::array();
  for (Eigen::Index row = 0; row < value.rows(); ++row) {
    for (Eigen::Index col = 0; col < value.cols(); ++col) {
      values.push_back(scalar_json(value(row, col)));
    }
  }
  return {{"rows", value.rows()}, {"cols", value.cols()}, {"values", values}};
}

template <typename Matrix>
Matrix matrix_value(const json& saved, Eigen::Index rows, Eigen::Index cols) {
  require(saved.at("rows") == rows && saved.at("cols") == cols, "checkpoint matrix dimension mismatch");
  const auto& values = saved.at("values");
  require(values.is_array() && values.size() == static_cast<std::size_t>(rows * cols),
          "checkpoint matrix data size mismatch");
  Matrix result(rows, cols);
  for (Eigen::Index row = 0; row < rows; ++row) {
    for (Eigen::Index col = 0; col < cols; ++col) {
      result(row, col) = scalar_value<typename Matrix::Scalar>(values.at(row * cols + col));
    }
  }
  return result;
}

template <typename CoeffT, typename WorkT>
CoeffT deploy_value(const WorkT& value) {
  if constexpr (Eigen::NumTraits<CoeffT>::IsComplex) {
    using RealT = typename Eigen::NumTraits<CoeffT>::Real;
    return CoeffT(deploy_value<RealT>(std::real(value)), deploy_value<RealT>(std::imag(value)));
  } else {
    if constexpr (Eigen::NumTraits<WorkT>::IsComplex) {
      using RealT = typename Eigen::NumTraits<WorkT>::Real;
      const RealT tolerance = RealT(100) * std::numeric_limits<RealT>::epsilon() * (1 + std::abs(value));
      require(std::abs(std::imag(value)) <= tolerance, "real CoeffT cannot represent a complex coefficient");
    }
    const long double real = static_cast<long double>(std::real(value));
    require(std::isfinite(real), "cannot deploy a nonfinite coefficient");
    if constexpr (std::is_integral_v<CoeffT>) {
      if (real <= static_cast<long double>(std::numeric_limits<CoeffT>::lowest())) {
        return std::numeric_limits<CoeffT>::lowest();
      }
      if (real >= static_cast<long double>(std::numeric_limits<CoeffT>::max())) {
        return std::numeric_limits<CoeffT>::max();
      }
    }
    const CoeffT result = static_cast<CoeffT>(real);
    require(std::isfinite(static_cast<long double>(result)), "coefficient conversion overflow");
    return result;
  }
}

template <typename Matrix, typename Vector>
Vector solve_projection(const Matrix& matrix, const Vector& rhs) {
  // Projection histories can be rank deficient, especially during startup and P >= tap count.
  Vector solution = matrix.completeOrthogonalDecomposition().solve(rhs);
  if (!solution.allFinite()) {
    throw std::runtime_error("adaptive projection solve produced a nonfinite result");
  }
  return solution;
}

} // namespace adaptive_detail

template <typename RealT>
class AdaptiveQuantizer {
public:
  explicit AdaptiveQuantizer(int total_bits = 16, int frac_bits = 12) : total_bits(total_bits), frac_bits(frac_bits) {
    adaptive_detail::require(total_bits >= 2 && total_bits <= 53, "total_bits must be between 2 and 53");
    adaptive_detail::require(frac_bits >= 0 && frac_bits < total_bits,
                             "frac_bits must satisfy 0 <= frac_bits < total_bits");
  }

  RealT real(RealT value) const {
    adaptive_detail::require(std::isfinite(value), "cannot quantize a nonfinite value");
    const long double scaled = std::ldexp(static_cast<long double>(value), frac_bits);
    const long double low = -std::ldexp(1.0L, total_bits - 1);
    const long double high = std::ldexp(1.0L, total_bits - 1) - 1;
    const long double clipped = std::clamp(scaled, low, high);
    const long double lower = std::floor(clipped);
    const long double fraction = clipped - lower;
    const bool up = fraction > 0.5L || (fraction == 0.5L && std::fmod(lower, 2.0L) != 0.0L);
    return static_cast<RealT>(std::ldexp(lower + (up ? 1.0L : 0.0L), -frac_bits));
  }

  template <typename T>
  T scalar(const T& value) const {
    if constexpr (Eigen::NumTraits<T>::IsComplex) {
      return T(real(value.real()), real(value.imag()));
    } else {
      return real(value);
    }
  }

  template <typename Derived>
  typename Derived::PlainObject matrix(const Eigen::MatrixBase<Derived>& value) const {
    return value
      .unaryExpr([this](const auto& item) {
        return scalar(item);
      })
      .eval();
  }

  RealT lsb() const {
    return std::ldexp(RealT(1), -frac_bits);
  }

  int bits() const {
    return total_bits;
  }

  int fractional_bits() const {
    return frac_bits;
  }

private:
  int total_bits;
  int frac_bits;
};

} // namespace adptsysc
