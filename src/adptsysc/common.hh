#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cassert>
#include <cctype>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <syncstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if __has_include(<sysc/datatypes/fx/sc_fixed.h>)
#include <sysc/datatypes/fx/sc_fix.h>
#include <sysc/datatypes/fx/sc_fixed.h>
#include <sysc/datatypes/fx/sc_ufixed.h>
#define ADPT_HAS_SYSC_FX 1
#else
#define ADPT_HAS_SYSC_FX 0
#endif

namespace adptsysc {

namespace fs = std::filesystem;

template <typename E>
struct Context;

template <typename E>
class OutputFile;

using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// =============================================================================
// Shared validation & precondition utilities (unified across adaptive & SRRC)
// =============================================================================
template <typename ExceptionT = std::invalid_argument>
inline void require(bool condition, std::string_view message) {
  if (!condition) {
    throw ExceptionT(std::string(message));
  }
}

inline void require_arg(bool condition, std::string_view message) {
  require<std::invalid_argument>(condition, message);
}

inline void require_runtime(bool condition, std::string_view message) {
  require<std::runtime_error>(condition, message);
}

// =============================================================================
// Shared bit, power-of-two, and two's-complement wrapping utilities
// =============================================================================
constexpr bool is_pow2(std::size_t value) noexcept {
  return std::has_single_bit(value);
}

constexpr unsigned ceil_log2(std::size_t value) noexcept {
  if (value <= 1) {
    return 0u;
  }
  return static_cast<unsigned>(std::bit_width(value - 1));
}

#if defined(__SIZEOF_INT128__)
using WideInt = __int128_t;
using WideUInt = unsigned __int128;
#else
using WideInt = std::int64_t;
using WideUInt = std::uint64_t;
#endif

#if defined(__SIZEOF_INT128__)
template <typename UInt>
  requires std::is_same_v<UInt, WideUInt>
constexpr unsigned ceil_log2(UInt value) noexcept {
  if (value <= 1) {
    return 0;
  }
  const WideUInt remaining = value - 1;
  const auto high = static_cast<std::uint64_t>(remaining >> 64);
  if (high != 0) {
    return 64u + static_cast<unsigned>(std::bit_width(high));
  }
  return static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(remaining)));
}
#endif

// Width zero and widths at least as wide as the input leave the value unchanged.
// Use unsigned arithmetic so wrapping never shifts or overflows a signed operand.
template <typename SignedT>
  requires((std::is_integral_v<SignedT> && std::is_signed_v<SignedT>) || std::is_same_v<SignedT, WideInt>)
constexpr SignedT wrap_to_width(SignedT value, unsigned width) noexcept {
  constexpr unsigned max_bits = sizeof(SignedT) * CHAR_BIT;
  if (width == 0 || width >= max_bits) {
    return value;
  }
  const WideUInt mask = (WideUInt{1} << width) - 1;
  const WideUInt sign_bit = WideUInt{1} << (width - 1);
  WideUInt raw = static_cast<WideUInt>(value) & mask;
  if ((raw & sign_bit) != 0) {
    raw |= ~mask;
  }
  return static_cast<SignedT>(raw);
}

constexpr std::int64_t integer_wrap(std::int64_t value, unsigned width) noexcept {
  return wrap_to_width(value, width);
}

// =============================================================================
// Shared string case-conversion utilities
// =============================================================================
inline std::string to_lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value;
}

inline std::string to_upper(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::toupper(ch));
  });
  return value;
}

inline bool eq_nocase(const std::string &lhs, const std::string &rhs) {
  return to_lower(lhs) == to_lower(rhs);
}

// =============================================================================
// Container, string, and filesystem helpers
// =============================================================================
template <typename T>
inline void append(std::vector<T> &x, const auto &y) {
  x.insert(x.end(), y.begin(), y.end());
}

inline std::string strip_space(std::string s) {
  auto is_ws = [](unsigned char c) {
    return std::isspace(c) != 0;
  };

  auto first_non_ws = std::find_if(s.begin(), s.end(), [&](char c) {
    return !is_ws(static_cast<unsigned char>(c));
  });
  s.erase(s.begin(), first_non_ws);

  auto last_non_ws = std::find_if(s.rbegin(), s.rend(), [&](char c) {
                       return !is_ws(static_cast<unsigned char>(c));
                     }).base();
  s.erase(last_non_ws, s.end());

  return s;
}

inline std::string strip_point(std::string s) {
  std::string out;
  out.reserve(s.size());

  for (char c : s) {
    if (c != '.') {
      out.push_back(c);
    }
  }

  return out;
}

inline std::string strip_radix_prefix(std::string s) {
  if (s.size() >= 2 && s[0] == '0') {
    const char p = static_cast<char>(std::tolower(static_cast<unsigned char>(s[1])));
    const bool is_radix = (p == 'b') || (p == 'x') || (p == 'o');
    if (is_radix) {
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

void get_random_bytes(u8 *buf, const i64 size);
std::string get_self_path();
std::string errno_string();

// -----------------------------------------------------------------------------
// SV word text -> 64-bit integer parsing & sign extension
// -----------------------------------------------------------------------------
inline std::uint64_t parse_word_u64(const std::string &s, int base) {
  std::string t = strip_space(s);

  // A hex word such as 0b00 starts with valid hex digits; only remove a prefix for its actual base.
  if (t.size() >= 2 && t[0] == '0') {
    const bool is_hex_prefix = (base == 16) && (t[1] == 'x' || t[1] == 'X');
    const bool is_bin_prefix = (base == 2) && (t[1] == 'b' || t[1] == 'B');
    if (is_hex_prefix || is_bin_prefix) {
      t.erase(0, 2);
    }
  }

  const bool all_digits_valid = std::all_of(t.begin(), t.end(), [base](unsigned char c) {
    if (base == 16) {
      return std::isxdigit(c) != 0;
    }
    if (base == 2) {
      return (c == '0') || (c == '1');
    }
    return false;
  });

  require_arg(!t.empty() && all_digits_valid, "invalid fixed-point word");

  std::size_t consumed = 0;
  const auto value = static_cast<std::uint64_t>(std::stoull(t, &consumed, base));
  require_arg(consumed == t.size(), "invalid fixed-point word");
  return value;
}

inline std::int64_t signext_u64(std::uint64_t raw, int width) {
  if (width <= 0 || width >= 64) {
    return static_cast<std::int64_t>(raw);
  }
  return integer_wrap(static_cast<std::int64_t>(raw), static_cast<unsigned>(width));
}

#if ADPT_HAS_SYSC_FX

template <typename SysCFx_T>
std::string syscfx_to_binword(const SysCFx_T &x, bool prefix = false) {
  std::string s = x.to_bin();
  if (!prefix) {
    s = strip_radix_prefix(std::move(s));
  }
  return strip_point(std::move(s));
}

template <typename SysCFx_T>
std::string syscfx_to_hexword(const SysCFx_T &x, bool prefix = false) {
  std::string s = x.to_hex();
  if (!prefix) {
    s = strip_radix_prefix(std::move(s));
  }
  return strip_point(std::move(s));
}

// -----------------------------------------------------------------------------
// Arch value -> arch SystemC fixed-point word
// -----------------------------------------------------------------------------
template <typename E, typename T>
std::string archval_to_syscfx_binword(const T &x) {
  typename E::Fxpt_T q = x;
  std::string word = syscfx_to_binword(q);
  if constexpr (requires {
                  E::fx_signed;
                  E::fx_word_bits;
                }) {
    if constexpr (!E::fx_signed) {
      // Native unsigned formatting includes an extra positive sign bit.
      const auto width = static_cast<std::size_t>(E::fx_word_bits);
      if (word.size() > width) {
        word.erase(0, word.size() - width);
      }
    }
  }
  return word;
}

template <typename E, typename T>
std::string archval_to_syscfx_hexword(const T &x) {
  if constexpr (requires {
                  E::fx_signed;
                  E::fx_word_bits;
                }) {
    if constexpr (!E::fx_signed) {
      // Group stored bits, so fractional bits need not be nibble aligned.
      std::string binary = archval_to_syscfx_binword<E>(x);
      binary.insert(0, (4 - binary.size() % 4) % 4, '0');
      constexpr std::string_view digits = "0123456789abcdef";
      std::string word;
      word.reserve(binary.size() / 4);
      for (std::size_t offset = 0; offset < binary.size(); offset += 4) {
        unsigned value = 0;
        for (std::size_t bit = 0; bit < 4; ++bit) {
          value = (value << 1) | static_cast<unsigned>(binary[offset + bit] - '0');
        }
        word.push_back(digits[value]);
      }
      return word;
    }
  }
  typename E::Fxpt_T q = x;
  return syscfx_to_hexword(q);
}

// -----------------------------------------------------------------------------
// OutputFile convenience
// -----------------------------------------------------------------------------
template <typename E, typename T>
void write_syscfx_binword(OutputFile<E> &out, const T &x) {
  out.write_line(archval_to_syscfx_binword<E>(x));
}

template <typename E, typename T>
void write_syscfx_hexword(OutputFile<E> &out, const T &x) {
  out.write_line(archval_to_syscfx_hexword<E>(x));
}

// -----------------------------------------------------------------------------
// Convenience vector dump & per-signal .mem trace helpers
// -----------------------------------------------------------------------------
template <typename E, typename T>
void write_syscfxvec(Context<E> &ctx, const std::string &path, const std::vector<T> &v, bool hex = true,
                     i64 filesize = 1 << 20, mode_t perm = 0777) {
  auto out = OutputFile<E>::open(ctx, path, filesize, perm);

  for (const auto &x : v) {
    if (hex) {
      write_syscfx_hexword(*out, x);
    } else {
      write_syscfx_binword(*out, x);
    }
  }

  out->close(ctx);
}

template <typename E, typename T>
void write_syscfxcmplx(Context<E> &ctx, const std::string &path_re, const std::string &path_im,
                       const std::vector<std::complex<T>> &v, bool hex = true, i64 filesize = 1 << 20,
                       mode_t perm = 0777) {
  auto re = OutputFile<E>::open(ctx, path_re, filesize, perm);
  auto im = OutputFile<E>::open(ctx, path_im, filesize, perm);

  for (const auto &z : v) {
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

template <typename E, typename T>
void write_signal_mem(Context<E> &ctx, const fs::path &case_dir,
                      std::map<std::string, std::unique_ptr<OutputFile<E>>> &files, std::string_view model_name,
                      std::string_view signal, const T &value, unsigned bit_width = 0) {
  const std::string filename = std::string(model_name) + "." + std::string(signal) + ".mem";
  auto &out = files[filename];
  if (!out) {
    out = OutputFile<E>::open(ctx, case_dir / filename);
  }

  if (bit_width > 0) {
    const sc_dt::sc_fix fix_val(sc_dt::int64(value), bit_width, bit_width, sc_dt::SC_TRN, sc_dt::SC_WRAP);
    out->write_line(syscfx_to_hexword(fix_val));
  } else if constexpr (std::is_integral_v<T>) {
    unsigned width = E::input_word_bits;
    if constexpr (requires {
                    E::output_word_bits;
                    E::accum_word_bits;
                  }) {
      if (signal == "output" || signal == "dout") {
        width = (E::output_word_bits > 0) ? E::output_word_bits : E::accum_word_bits;
      } else if (signal == "accumulator" || signal == "acc") {
        width = E::accum_word_bits;
      }
    }
    if (width == 0) {
      width = 64;
    }

    const sc_dt::sc_fix fix_val(sc_dt::int64(value), width, width, sc_dt::SC_TRN, sc_dt::SC_WRAP);
    out->write_line(syscfx_to_hexword(fix_val));
  } else if constexpr (requires { value.to_hex(); }) {
    out->write_line(syscfx_to_hexword(value));
  } else {
    write_syscfx_hexword<E>(*out, value);
  }
}

template <typename E>
void write_valid_mem(Context<E> &ctx, const fs::path &case_dir,
                     std::map<std::string, std::unique_ptr<OutputFile<E>>> &files, std::string_view model_name,
                     bool valid) {
  const std::string filename = std::string(model_name) + ".output_valid.mem";
  auto &out = files[filename];
  if (!out) {
    out = OutputFile<E>::open(ctx, case_dir / filename);
  }
  out->write_line(valid ? "1" : "0");
}

template <typename E>
void close_signal_mem(Context<E> &ctx, std::map<std::string, std::unique_ptr<OutputFile<E>>> &files) {
  for (auto &[name, out] : files) {
    if (out) {
      out->close(ctx);
    }
  }
}

// -----------------------------------------------------------------------------
// SV word text -> architecture fixed-point
// -----------------------------------------------------------------------------
template <typename E>
typename E::Fxpt_T archsyscfx_from_word(const std::string &s, int base) {
  static_assert(E::fx_word_bits > 0, "fixed-point word width must be positive");
  static_assert(E::fx_word_bits <= 64, "archsyscfx_from_word currently supports width <= 64");
  static_assert(E::fx_integer_bits >= 0, "fixed-point integer width must be non-negative");
  static_assert(E::fx_frac_bits >= 0, "fixed-point fractional width must be non-negative");
  static_assert(E::fx_frac_bits == E::fx_word_bits - E::fx_integer_bits,
                "fx_frac_bits must equal fx_word_bits - fx_integer_bits");

  require_arg(base == 2 || base == 16, "archsyscfx_from_word supports only base 2 or base 16");

  const std::uint64_t raw = parse_word_u64(s, base);
  double scaled = 0.0;

  if constexpr (E::fx_signed) {
    const std::int64_t q = signext_u64(raw, E::fx_word_bits);
    scaled = static_cast<double>(q);
  } else {
    const std::uint64_t mask =
        (E::fx_word_bits >= 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << E::fx_word_bits) - 1);
    scaled = static_cast<double>(raw & mask);
  }

  const double value = std::ldexp(scaled, -E::fx_frac_bits);
  typename E::Fxpt_T out = static_cast<double>(value);
  return out;
}

template <typename E>
typename E::Fxpt_T archsyscfx_from_hexword(const std::string &s) {
  return archsyscfx_from_word<E>(s, 16);
}

template <typename E>
typename E::Fxpt_T archsyscfx_from_binword(const std::string &s) {
  return archsyscfx_from_word<E>(s, 2);
}

// -----------------------------------------------------------------------------
// Generic arch fixed-point quantization helpers
// -----------------------------------------------------------------------------
template <typename E, typename T>
T scalar_from_archsyscfx(const T &x) {
  typename E::Fxpt_T q = x;
  return static_cast<T>(q);
}

template <typename E, typename T>
std::complex<T> cmplx_from_archsyscfx(const std::complex<T> &z) {
  return std::complex<T>(scalar_from_archsyscfx<E, T>(z.real()), scalar_from_archsyscfx<E, T>(z.imag()));
}

template <typename E, typename T>
std::vector<T> vec_from_archsyscfx(const std::vector<T> &in) {
  std::vector<T> out;
  out.reserve(in.size());

  for (const auto &x : in) {
    out.push_back(scalar_from_archsyscfx<E, T>(x));
  }

  return out;
}

template <typename E, typename T>
std::vector<std::complex<T>> cmplxvec_from_archsyscfx(const std::vector<std::complex<T>> &in) {
  std::vector<std::complex<T>> out;
  out.reserve(in.size());

  for (const auto &z : in) {
    out.push_back(cmplx_from_archsyscfx<E, T>(z));
  }

  return out;
}

#endif // ADPT_HAS_SYSC_FX

} // namespace adptsysc
