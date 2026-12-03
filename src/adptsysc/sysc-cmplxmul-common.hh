#pragma once

#include <adptsysc/design-lib.hh>

namespace adptsysc {

template <typename T>
ComplexPlain<T> complex_multiply_plain(const ComplexPlain<T> &a, const ComplexPlain<T> &b) {
  return {T(a.re * b.re - a.im * b.im), T(a.re * b.im + a.im * b.re)};
}

// Conjugate the first operand: conj(a) * b.
template <typename T>
ComplexPlain<T> complex_conj_multiply_plain(const ComplexPlain<T> &a, const ComplexPlain<T> &b) {
  return {T(a.re * b.re + a.im * b.im), T(a.re * b.im - a.im * b.re)};
}

} // namespace adptsysc
