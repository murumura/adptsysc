#include <gtest/gtest.h>
#include <limits>
#include <sysc/datatypes/fx/sc_fixed.h>
#include <sysc/datatypes/fx/sc_ufixed.h>

#include <adptsysc/common.hh>

namespace adptsysc {
namespace {

struct TestArch {
  using Fxpt_T = sc_dt::sc_fixed<16, 12>;

  static constexpr int fx_word_bits = 16;
  static constexpr int fx_integer_bits = 12;
  static constexpr int fx_frac_bits = 4;
  static constexpr bool fx_signed = true;
};

struct TestUnsignedArch {
  using Fxpt_T = sc_dt::sc_ufixed<8, 4>;

  static constexpr int fx_word_bits = 8;
  static constexpr int fx_integer_bits = 4;
  static constexpr int fx_frac_bits = 4;
  static constexpr bool fx_signed = false;
};

struct TestUnsignedFractionArch {
  using Fxpt_T = sc_dt::sc_ufixed<8, 3>;
  static constexpr int fx_word_bits = 8;
  static constexpr int fx_integer_bits = 3;
  static constexpr int fx_frac_bits = 5;
  static constexpr bool fx_signed = false;
};

struct TestSmallArch {
  using Fxpt_T = sc_dt::sc_fixed<8, 4>;

  static constexpr int fx_word_bits = 8;
  static constexpr int fx_integer_bits = 4;
  static constexpr int fx_frac_bits = 4;
  static constexpr bool fx_signed = true;
};

// -----------------------------------------------------------------------------
// Existing basic tests
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, FixedToBinaryWord) {
  sc_dt::sc_fixed<16, 12> x = -1.5;
  EXPECT_EQ(syscfx_to_binword(x), "1111111111101000");
}

TEST(SyscFxUtils, FixedToHexWord) {
  sc_dt::sc_fixed<16, 12> x = -1.5;
  EXPECT_EQ(syscfx_to_hexword(x), "ffe8");
}

TEST(SyscFxUtils, ArchValToHexWord) {
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(1.25f), "0014");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(-1.25f), "ffec");
}

TEST(SyscFxUtils, HexWordToArchFx) {
  auto x = archsyscfx_from_hexword<TestArch>("0014");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_hexword<TestArch>("ffec");
  EXPECT_NEAR(static_cast<double>(y), -1.25, 1e-9);
}

TEST(SyscFxUtils, BinWordToArchFx) {
  auto x = archsyscfx_from_binword<TestArch>("0000000000010100");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_binword<TestArch>("1111111111101100");
  EXPECT_NEAR(static_cast<double>(y), -1.25, 1e-9);
}

TEST(SyscFxUtils, KeepsPrefixWhenRequested) {
  sc_dt::sc_fixed<8, 4> x = 1.5;

  const std::string bin = syscfx_to_binword(x, true);
  const std::string hex = syscfx_to_hexword(x, true);

  EXPECT_NE(bin.find("0b"), std::string::npos);
  EXPECT_NE(hex.find("0x"), std::string::npos);
}

// -----------------------------------------------------------------------------
// More signed fixed-point word conversion
// Q12.4: fixed integer = value * 16
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, SignedFixedHexWordMoreValues) {
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(0.0f), "0000");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(1.0f), "0010");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(2.0f), "0020");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(7.5f), "0078");

  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(-1.0f), "fff0");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(-2.0f), "ffe0");
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(-7.5f), "ff88");
}

TEST(SyscFxUtils, SignedFixedBinWordMoreValues) {
  EXPECT_EQ(archval_to_syscfx_binword<TestArch>(0.0f), "0000000000000000");

  EXPECT_EQ(archval_to_syscfx_binword<TestArch>(1.0f), "0000000000010000");

  EXPECT_EQ(archval_to_syscfx_binword<TestArch>(-1.0f), "1111111111110000");

  EXPECT_EQ(archval_to_syscfx_binword<TestArch>(-1.5f), "1111111111101000");
}

// -----------------------------------------------------------------------------
// Round-trip conversion
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, HexRoundTripSigned) {
  const std::vector<double> values = {
      0.0, 0.25, 1.0, 1.25, 7.5, -0.25, -1.0, -1.25, -7.5,
  };

  for (double v : values) {
    const std::string word = archval_to_syscfx_hexword<TestArch>(v);
    auto q = archsyscfx_from_hexword<TestArch>(word);

    EXPECT_NEAR(static_cast<double>(q), v, 1e-9) << "word=" << word << " value=" << v;
  }
}

TEST(SyscFxUtils, BinRoundTripSigned) {
  const std::vector<double> values = {
      0.0, 0.25, 1.0, 1.25, 7.5, -0.25, -1.0, -1.25, -7.5,
  };

  for (double v : values) {
    const std::string word = archval_to_syscfx_binword<TestArch>(v);
    auto q = archsyscfx_from_binword<TestArch>(word);

    EXPECT_NEAR(static_cast<double>(q), v, 1e-9) << "word=" << word << " value=" << v;
  }
}

TEST(SyscFxUtils, HexInputAcceptsPrefix) {
  auto x = archsyscfx_from_hexword<TestArch>("0x0014");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_hexword<TestArch>("0xffec");
  EXPECT_NEAR(static_cast<double>(y), -1.25, 1e-9);
}

TEST(SyscFxUtils, HexWordBeginningWithZeroBIsNotABinaryPrefix) {
  // 0x0b00 / 2^4 = 176 in Q12.4; the digits 0b are part of the hex word.
  EXPECT_NEAR(static_cast<double>(archsyscfx_from_hexword<TestArch>("0b00")), 176.0, 1e-9);
  EXPECT_EQ(parse_word_u64("0b00", 16), 0x0b00u);
  EXPECT_THROW(parse_word_u64("0b0z", 16), std::invalid_argument);
}

TEST(SyscFxUtils, BinInputAcceptsPrefix) {
  auto x = archsyscfx_from_binword<TestArch>("0b0000000000010100");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_binword<TestArch>("0b1111111111101100");
  EXPECT_NEAR(static_cast<double>(y), -1.25, 1e-9);
}

// -----------------------------------------------------------------------------
// Unsigned fixed-point behavior
// TestUnsignedArch is Q4.4 unsigned.
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, UnsignedFixedHexWord) {
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedArch>(0.0f), "00");
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedArch>(1.0f), "10");
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedArch>(1.25f), "14");
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedArch>(15.5f), "f8");
}

TEST(SyscFxUtils, UnsignedStoredWordsPreserveNonNibbleFractionalBits) {
  EXPECT_EQ(archval_to_syscfx_binword<TestUnsignedFractionArch>(1.25), "00101000");
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedFractionArch>(1.25), "28");
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedFractionArch>(7.96875), "ff");
  const auto restored = archsyscfx_from_hexword<TestUnsignedFractionArch>("28");
  EXPECT_DOUBLE_EQ(restored.to_double(), 1.25);
}

TEST(SyscFxUtils, UnsignedHexWordToArchFx) {
  auto x = archsyscfx_from_hexword<TestUnsignedArch>("14");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_hexword<TestUnsignedArch>("f8");
  EXPECT_NEAR(static_cast<double>(y), 15.5, 1e-9);
}

TEST(SyscFxUtils, UnsignedBinWordToArchFx) {
  auto x = archsyscfx_from_binword<TestUnsignedArch>("00010100");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_binword<TestUnsignedArch>("11111000");
  EXPECT_NEAR(static_cast<double>(y), 15.5, 1e-9);
}

// -----------------------------------------------------------------------------
// Smaller signed format
// TestSmallArch is Q4.4 signed.
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, SmallSignedHexWord) {
  EXPECT_EQ(archval_to_syscfx_hexword<TestSmallArch>(1.25f), "14");
  EXPECT_EQ(archval_to_syscfx_hexword<TestSmallArch>(-1.25f), "ec");
  EXPECT_EQ(archval_to_syscfx_hexword<TestSmallArch>(-1.5f), "e8");
}

TEST(SyscFxUtils, SmallSignedRoundTrip) {
  auto x = archsyscfx_from_hexword<TestSmallArch>("14");
  EXPECT_NEAR(static_cast<double>(x), 1.25, 1e-9);

  auto y = archsyscfx_from_hexword<TestSmallArch>("ec");
  EXPECT_NEAR(static_cast<double>(y), -1.25, 1e-9);

  auto z = archsyscfx_from_binword<TestSmallArch>("11101000");
  EXPECT_NEAR(static_cast<double>(z), -1.5, 1e-9);
}

// -----------------------------------------------------------------------------
// Generic arch fixed-point quantization helpers
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, ScalarFromArchSyscFx) {
  EXPECT_NEAR(scalar_from_archsyscfx<TestArch>(1.25f), 1.25f, 1e-6f);
  EXPECT_NEAR(scalar_from_archsyscfx<TestArch>(-1.25f), -1.25f, 1e-6f);

  // Q12.4 resolution is 1/16 = 0.0625.
  // Default sc_fixed quantization truncates toward zero unless your Fxpt_T
  // specifies a different quantization mode.
  EXPECT_NEAR(scalar_from_archsyscfx<TestArch>(1.20f), 1.1875f, 1e-6f);
}

TEST(SyscFxUtils, ComplexFromArchSyscFx) {
  std::complex<float> z(1.25f, -1.25f);
  auto q = cmplx_from_archsyscfx<TestArch>(z);

  EXPECT_NEAR(q.real(), 1.25f, 1e-6f);
  EXPECT_NEAR(q.imag(), -1.25f, 1e-6f);
}

TEST(SyscFxUtils, VectorFromArchSyscFx) {
  std::vector<float> in = {
      0.0f,
      1.25f,
      -1.25f,
      1.20f,
  };

  auto q = vec_from_archsyscfx<TestArch>(in);

  ASSERT_EQ(q.size(), in.size());
  EXPECT_NEAR(q[0], 0.0f, 1e-6f);
  EXPECT_NEAR(q[1], 1.25f, 1e-6f);
  EXPECT_NEAR(q[2], -1.25f, 1e-6f);
  EXPECT_NEAR(q[3], 1.1875f, 1e-6f);
}

TEST(SyscFxUtils, ComplexVectorFromArchSyscFx) {
  std::vector<std::complex<float>> in = {
      {1.25f, -1.25f},
      {0.50f, -0.50f},
      {1.20f, -1.20f},
  };

  auto q = cmplxvec_from_archsyscfx<TestArch>(in);

  ASSERT_EQ(q.size(), in.size());

  EXPECT_NEAR(q[0].real(), 1.25f, 1e-6f);
  EXPECT_NEAR(q[0].imag(), -1.25f, 1e-6f);

  EXPECT_NEAR(q[1].real(), 0.50f, 1e-6f);
  EXPECT_NEAR(q[1].imag(), -0.50f, 1e-6f);

  EXPECT_NEAR(q[2].real(), 1.1875f, 1e-6f);
  // SC_TRN rounds toward negative infinity: floor(-1.20 * 16) / 16 = -1.25.
  EXPECT_NEAR(q[2].imag(), -1.25f, 1e-6f);
}

// -----------------------------------------------------------------------------
// Width sanity
// -----------------------------------------------------------------------------

TEST(SyscFxUtils, WordLengthsMatchArchWidth) {
  EXPECT_EQ(archval_to_syscfx_binword<TestArch>(1.25f).size(), static_cast<std::size_t>(TestArch::fx_word_bits));

  EXPECT_EQ(archval_to_syscfx_binword<TestUnsignedArch>(1.25f).size(),
            static_cast<std::size_t>(TestUnsignedArch::fx_word_bits));

  EXPECT_EQ(archval_to_syscfx_binword<TestSmallArch>(1.25f).size(),
            static_cast<std::size_t>(TestSmallArch::fx_word_bits));
}

TEST(SyscFxUtils, HexWordLengthsMatchArchWidthRoundedUp) {
  EXPECT_EQ(archval_to_syscfx_hexword<TestArch>(1.25f).size(), 4u);
  EXPECT_EQ(archval_to_syscfx_hexword<TestUnsignedArch>(1.25f).size(), 2u);
  EXPECT_EQ(archval_to_syscfx_hexword<TestSmallArch>(1.25f).size(), 2u);
}

TEST(SyscFxUtils, RejectsUnsupportedInputBase) {
  EXPECT_THROW((void)archsyscfx_from_word<TestArch>("10", 10), std::invalid_argument);
}

} // namespace

TEST(SharedBitUtils, HandlesZeroPowersAndMaximumSize) {
  EXPECT_EQ(ceil_log2(0), 0u);
  EXPECT_EQ(ceil_log2(1), 0u);
  EXPECT_FALSE(is_pow2(0));
  EXPECT_TRUE(is_pow2(1));
  constexpr unsigned bits = std::numeric_limits<std::size_t>::digits;
  for (unsigned bit = 1; bit < bits; ++bit) {
    const std::size_t power = std::size_t{1} << bit;
    EXPECT_EQ(ceil_log2(power), bit);
    EXPECT_EQ(ceil_log2(power + 1), bit + 1);
    EXPECT_TRUE(is_pow2(power));
    EXPECT_FALSE(is_pow2(power + 1));
  }
  EXPECT_EQ(ceil_log2(std::numeric_limits<std::size_t>::max()), bits);
}

TEST(SharedBitUtils, WrappingPreservesSignedRangeAndResidue) {
  static_assert(std::is_same_v<decltype(wrap_to_width(std::int64_t{}, 8)), std::int64_t>);
  for (unsigned width = 1; width <= 12; ++width) {
    const std::int64_t modulus = std::int64_t{1} << width;
    const std::int64_t half = modulus / 2;
    for (std::int64_t value = -4097; value <= 4097; ++value) {
      const auto wrapped = integer_wrap(value, width);
      ASSERT_GE(wrapped, -half);
      ASSERT_LT(wrapped, half);
      ASSERT_EQ((value - wrapped) % modulus, 0);
      ASSERT_EQ(signext_u64(static_cast<std::uint64_t>(value), width), wrapped);
    }
  }
  const auto minimum = std::numeric_limits<std::int64_t>::min();
  EXPECT_EQ(wrap_to_width(minimum, 0), minimum);
  EXPECT_EQ(wrap_to_width(minimum, 64), minimum);
  EXPECT_EQ(wrap_to_width(minimum, 128), minimum);
  EXPECT_EQ(integer_wrap(minimum, 63), 0);
  EXPECT_EQ(signext_u64(std::uint64_t{1} << 63, 64), minimum);
}

#if defined(__SIZEOF_INT128__)
TEST(SharedBitUtils, RetainsWideAccumulatorsAndExactGrowth) {
  static_assert(std::is_same_v<decltype(wrap_to_width(WideInt{}, 8)), WideInt>);
  constexpr WideUInt high = WideUInt{1} << 100;
  static_assert(ceil_log2(high) == 100);
  static_assert(ceil_log2(high + 1) == 101);
  constexpr WideInt value = static_cast<WideInt>(high) + 255;
  static_assert(wrap_to_width(value, 102) == value);
  EXPECT_EQ(static_cast<std::int64_t>(wrap_to_width(value, 8)), -1);
  EXPECT_EQ(static_cast<std::int64_t>(wrap_to_width(-value, 8)), 1);
}
#endif

TEST(SharedValidation, PreservesExceptionCategories) {
  EXPECT_NO_THROW(require_arg(true, "valid"));
  EXPECT_THROW(require_arg(false, "invalid argument"), std::invalid_argument);
  EXPECT_THROW(require_runtime(false, "runtime failure"), std::runtime_error);
  EXPECT_THROW(require<std::logic_error>(false, "invalid state"), std::logic_error);
}

TEST(SharedStrings, ConvertsAndComparesCase) {
  EXPECT_EQ(to_lower("AbC_12"), "abc_12");
  EXPECT_EQ(to_upper("AbC_12"), "ABC_12");
  EXPECT_TRUE(eq_nocase("HanN", "hann"));
  EXPECT_FALSE(eq_nocase("hann", "hanning"));
  EXPECT_EQ(to_lower(""), "");
}

} // namespace adptsysc
