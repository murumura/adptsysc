#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <syncstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <complex>
#include <cmath>
#include <stdexcept>
#include <sysc/datatypes/fx/sc_fixed.h>
#include <sysc/datatypes/fx/sc_ufixed.h>

namespace adptsysc {
namespace fs = std::filesystem;
template <typename E> struct Context;
template <typename E> class OutputFile;

using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

template <typename T>
inline void 
append(std::vector<T>& x, const auto& y) {
  x.insert(x.end(), y.begin(), y.end());
}


inline std::string 
strip_space(std::string s) {
  auto is_ws = [](unsigned char c) { return std::isspace(c); };

  s.erase(s.begin(), std::find_if(s.begin(), s.end(), 
          [&](char c) {return !is_ws(static_cast<unsigned char>(c));}));

  s.erase(std::find_if(s.rbegin(), s.rend(),
          [&](char c) {return !is_ws(static_cast<unsigned char>(c));}).base(), s.end());

  return s;
}

inline std::string 
strip_point(std::string s) {
  std::string out;
  out.reserve(s.size());

  for (char c : s) {
    if (c != '.') {
      out.push_back(c);
    }
  }

  return out;
}

inline std::string 
strip_radix_prefix(std::string s) {
  if (s.size() >= 2 && s[0] == '0') {
    const char p = static_cast<char>(std::tolower(static_cast<unsigned char>(s[1])));

    if (p == 'b' || p == 'x' || p == 'o') {
      return s.substr(2);
    }
  }

  return s;
}

inline fs::path path_dirname(std::string_view path) {
  return fs::path(path).parent_path();
}

inline std::string path_filename(std::string_view path) {
  return fs::path(path).filename().string();
}

inline std::string path_clean(std::string_view path) {
  return fs::path(path).lexically_normal().string();
}

void get_random_bytes(u8* buf, const i64 size);

std::string get_self_path();

std::string errno_string();


template <typename SysCFx_T>
std::string
syscfx_to_binword(const SysCFx_T& x, bool prefix = false) {
  std::string s = x.to_bin();

  if (!prefix) {
    s = strip_radix_prefix(std::move(s));
  }

  return strip_point(std::move(s));
}

template <typename SysCFx_T>
std::string
syscfx_to_hexword(const SysCFx_T& x, bool prefix = false) {
  std::string s = x.to_hex();

  if (!prefix) {
    s = strip_radix_prefix(std::move(s));
  }

  return strip_point(std::move(s));
}

// -----------------------------------------------------------------------------
// Arch value -> arch SystemC fixed-point word
// -----------------------------------------------------------------------------
//
// Every arch defines:
//
//   using Fxpt_T = sc_dt::sc_fixed<...>;
//   static constexpr int fx_word_bits;
//   static constexpr int fx_integer_bits;
//   static constexpr int fx_frac_bits;
//   static constexpr bool fx_signed;
//
// Therefore we always cast through E::Fxpt_T.
// This makes float/int/Eval_T output follow the arch quantization policy.
// -----------------------------------------------------------------------------

template <typename E, typename T>
std::string
archval_to_syscfx_binword(const T& x) {
  typename E::Fxpt_T q = x;
  return syscfx_to_binword(q);
}

template <typename E, typename T>
std::string
archval_to_syscfx_hexword(const T& x) {
  typename E::Fxpt_T q = x;
  return syscfx_to_hexword(q);
}

// -----------------------------------------------------------------------------
// OutputFile convenience
// -----------------------------------------------------------------------------

template <typename E, typename T>
void write_syscfx_binword(OutputFile<E>& out, const T& x) {
  out.write_line(archval_to_syscfx_binword<E>(x));
}

template <typename E, typename T>
void write_syscfx_hexword(OutputFile<E>& out, const T& x) {
  out.write_line(archval_to_syscfx_hexword<E>(x));
}

// -----------------------------------------------------------------------------
// Convenience vector dump helpers
// -----------------------------------------------------------------------------

template <typename E, typename T>
void write_syscfxvec(Context<E>& ctx, const std::string& path,
                     const std::vector<T>& v, bool hex = true, 
                     i64 filesize = 1 << 20, mode_t perm = 0777) {
  auto out = OutputFile<E>::open(ctx, path, filesize, perm);

  for (const auto& x : v) {
    if (hex) {
      write_syscfx_hexword(*out, x);
    } else {
      write_syscfx_binword(*out, x);
    }
  }

  out->close(ctx);
}

template <typename E, typename T>
void write_syscfxcmplx(Context<E>& ctx, const std::string& path_re,
                       const std::string& path_im, 
                       const std::vector<std::complex<T>>& v,
                       bool hex = true, i64 filesize = 1 << 20, mode_t perm = 0777) {
  auto re = OutputFile<E>::open(ctx, path_re, filesize, perm);
  auto im = OutputFile<E>::open(ctx, path_im, filesize, perm);

  for (const auto& z : v) {
    if (hex) {
      write_syscfx_hexword(*re, z.real());
      write_syscfx_hexword(*im, z.imag());
    } else {
      write_syscfx_binword(*re, z.real());
      write_syscfx_binword(*im, z.imag());
    }
  }

  re->close(ctx);
  im->close(ctx);
}

// -----------------------------------------------------------------------------
// SV word text -> architecture fixed-point
// -----------------------------------------------------------------------------

inline std::uint64_t
parse_word_u64(const std::string& s, int base) {
  std::string t = strip_space(s);
  // A hex word such as 0b00 starts with valid hex digits; only remove a prefix for its actual base.
  if (t.size() >= 2 && t[0] == '0' &&
      ((base == 16 && (t[1] == 'x' || t[1] == 'X')) || (base == 2 && (t[1] == 'b' || t[1] == 'B')))) {
    t.erase(0, 2);
  }
  if (t.empty() || !std::all_of(t.begin(), t.end(), [base](unsigned char c) {
        return base == 16 ? std::isxdigit(c) != 0 : (base == 2 && (c == '0' || c == '1'));
      })) {
    throw std::invalid_argument("invalid fixed-point word");
  }

  std::size_t consumed = 0;
  const auto value = static_cast<std::uint64_t>(std::stoull(t, &consumed, base));
  if (consumed != t.size()) throw std::invalid_argument("invalid fixed-point word");
  return value;
}

inline std::int64_t
signext_u64(std::uint64_t raw, int width) {
  if (width <= 0 || width >= 64) {
    return static_cast<std::int64_t>(raw);
  }

  const std::uint64_t sign_bit = std::uint64_t{1} << (width - 1);
  const std::uint64_t mask = (std::uint64_t{1} << width) - 1;

  raw &= mask;

  if (raw & sign_bit) {
    raw |= ~mask;
  }

  return static_cast<std::int64_t>(raw);
}

template <typename E>
typename E::Fxpt_T
archsyscfx_from_word(const std::string& s, int base) {
  static_assert(E::fx_word_bits > 0, "fixed-point word width must be positive");
  static_assert(E::fx_word_bits <= 64, "archsyscfx_from_word currently supports width <= 64");
  static_assert(E::fx_integer_bits >= 0, "fixed-point integer width must be non-negative");
  static_assert(E::fx_frac_bits >= 0, "fixed-point fractional width must be non-negative");
  static_assert(E::fx_frac_bits == E::fx_word_bits - E::fx_integer_bits,
                "fx_frac_bits must equal fx_word_bits - fx_integer_bits");

  if (base != 2 && base != 16) {
    throw std::invalid_argument(
        "archsyscfx_from_word supports only base 2 or base 16");
  }

  const std::uint64_t raw = parse_word_u64(s, base);

  double scaled = 0.0L;

  if constexpr (E::fx_signed) {
    const std::int64_t q = signext_u64(raw, E::fx_word_bits);
    scaled = static_cast<double>(q);
  } else {
    const std::uint64_t mask = E::fx_word_bits >= 64
      ? ~std::uint64_t{0} : ((std::uint64_t{1} << E::fx_word_bits) - 1);
    scaled = static_cast<double>(raw & mask);
  }

  const double value = std::ldexp(scaled, -E::fx_frac_bits);

  typename E::Fxpt_T out = static_cast<double>(value);
  return out;
}

template <typename E>
typename E::Fxpt_T
archsyscfx_from_hexword(const std::string& s) {
  return archsyscfx_from_word<E>(s, 16);
}

template <typename E>
typename E::Fxpt_T
archsyscfx_from_binword(const std::string& s) {
  return archsyscfx_from_word<E>(s, 2);
}

// -----------------------------------------------------------------------------
// Generic arch fixed-point quantization helpers
// -----------------------------------------------------------------------------
//
// These helpers convert a value through E::Fxpt_T, then back to T.
// This means the architecture fixed-point quantization/overflow policy is used.
//
// Example:
//   float x = 1.25;
//   scalar_from_archsyscfx<MyArch>(x)
//
// does:
//   MyArch::Fxpt_T q = x;
//   return static_cast<float>(q);
// -----------------------------------------------------------------------------

template <typename E, typename T>
T scalar_from_archsyscfx(const T& x) {
  typename E::Fxpt_T q = x;
  return static_cast<T>(q);
}

template <typename E, typename T>
std::complex<T>
cmplx_from_archsyscfx(const std::complex<T>& z) {
  return std::complex<T>(
    scalar_from_archsyscfx<E, T>(z.real()),
    scalar_from_archsyscfx<E, T>(z.imag()));
}

template <typename E, typename T>
std::vector<T>
vec_from_archsyscfx(const std::vector<T>& in) {
  std::vector<T> out;
  out.reserve(in.size());

  for (const auto& x : in) {
    out.push_back(scalar_from_archsyscfx<E, T>(x));
  }

  return out;
}


template <typename E, typename T>
std::vector<std::complex<T>>
cmplxvec_from_archsyscfx(const std::vector<std::complex<T>>& in) {
  std::vector<std::complex<T>> out;
  out.reserve(in.size());

  for (const auto& z : in) {
    out.push_back(cmplx_from_archsyscfx<E, T>(z));
  }

  return out;
}


}  // namespace adptsysc
