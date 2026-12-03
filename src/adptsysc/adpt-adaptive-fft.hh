#pragma once

#include <adptsysc/adpt-adaptive-common.hh>

#include <functional>
#include <unsupported/Eigen/FFT>

namespace adptsysc {

namespace adaptive_detail {

template <typename Backend, typename Buffer, typename = void>
struct has_complex_fft : std::false_type {};

template <typename Backend, typename Buffer>
struct has_complex_fft<
    Backend, Buffer,
    std::void_t<decltype(std::declval<Backend &>().get_cmplxfft(std::declval<Buffer &>(), std::declval<Buffer &>())),
                decltype(std::declval<Backend &>().get_cmplxifft(std::declval<Buffer &>(), std::declval<Buffer &>()))>>
    : std::true_type {};

} // namespace adaptive_detail

template <typename RealT>
class AdaptiveFFT {
public:
  using Complex = std::complex<RealT>;
  using Buffer = std::vector<Complex>;
  using RealVec = Eigen::Matrix<RealT, Eigen::Dynamic, 1>;

  AdaptiveFFT() {
    auto engine = std::make_shared<Eigen::FFT<RealT>>();
    forward_transform = [engine](const Buffer &input, Buffer &output) {
      engine->fwd(output, input);
    };
    inverse_transform = [engine](const Buffer &input, Buffer &output) {
      engine->inv(output, input);
    };
  }

  template <typename Backend>
  explicit AdaptiveFFT(std::shared_ptr<Backend> backend) {
    require_arg(static_cast<bool>(backend), "FFT backend must not be null");

    if constexpr (adaptive_detail::has_complex_fft<Backend, Buffer>::value) {
      forward_transform = [backend](const Buffer &input, Buffer &output) {
        Buffer work = input;
        backend->get_cmplxfft(work, output);
      };
      inverse_transform = [backend](const Buffer &input, Buffer &output) {
        Buffer work = input;
        backend->get_cmplxifft(work, output);
      };
    } else {
      // Compatibility with the real-input EigenFFTWrapper used by the uploaded filter.
      forward_transform = [backend](const Buffer &input, Buffer &output) {
        RealVec real_input(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
          const RealT imag_abs = std::abs(input[i].imag());
          const RealT imag_tol = RealT(100) * std::numeric_limits<RealT>::epsilon() * (RealT(1) + std::abs(input[i]));
          require_arg(imag_abs <= imag_tol, "this injected FFT backend accepts real input only");
          real_input[Eigen::Index(i)] = input[i].real();
        }
        output = backend->fft(real_input);
      };
      inverse_transform = [backend](const Buffer &input, Buffer &output) {
        const auto result = backend->ifft(input);
        output.resize(static_cast<std::size_t>(result.size()));
        for (std::size_t i = 0; i < output.size(); ++i) {
          output[i] = result[Eigen::Index(i)];
        }
      };
    }
  }

  Buffer forward(const Buffer &input) const {
    Buffer output;
    forward_transform(input, output);
    validate(input, output);
    return output;
  }

  Buffer inverse(const Buffer &input) const {
    Buffer output;
    inverse_transform(input, output);
    validate(input, output);
    return output;
  }

private:
  void validate(const Buffer &input, const Buffer &output) const {
    const bool valid_length = !input.empty() && (output.size() == input.size());
    require_arg(valid_length, "FFT backend returned the wrong length");

    for (const auto &value : output) {
      require_arg(std::isfinite(std::abs(value)), "FFT backend returned a nonfinite value");
    }
  }

  std::function<void(const Buffer &, Buffer &)> forward_transform;
  std::function<void(const Buffer &, Buffer &)> inverse_transform;
};

} // namespace adptsysc