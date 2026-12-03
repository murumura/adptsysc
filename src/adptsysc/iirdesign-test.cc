#include <adptsysc/dsplib.hh>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>

namespace dsp_test {
using Json = nlohmann::json;

const Json &reference(); // Defined with the embedded oracle in dsplib-test.cc.

inline adptsysc::FilterType shape(const std::string &name) {
  if (name == "lowpass")
    return adptsysc::FilterType::Lowpass;
  if (name == "highpass")
    return adptsysc::FilterType::Highpass;
  if (name == "bandpass")
    return adptsysc::FilterType::Bandpass;
  if (name == "bandstop")
    return adptsysc::FilterType::Bandstop;
  throw std::invalid_argument("Unknown fixture shape");
}

inline std::vector<adptsysc::cdouble> complex_vector(const Json &values) {
  std::vector<adptsysc::cdouble> output;
  for (const auto &v : values)
    output.emplace_back(v[0].get<double>(), v[1].get<double>());
  return output;
}

template <typename T>
void expect_vector(const std::vector<T> &actual, const std::vector<T> &expected, double tolerance) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    ASSERT_LE(std::abs(actual[i] - expected[i]), tolerance) << "sample " << i;
}

inline std::string case_name(const testing::TestParamInfo<Json> &info) {
  return info.param["id"].get<std::string>();
}
} // namespace dsp_test

using namespace adptsysc;
using namespace dsp_test;
using Filter = IirFilter<double>;

class IirReference : public testing::TestWithParam<Json> {};

TEST_P(IirReference, RootsComplexResponseImpulseAndStream) {
  const auto &c = GetParam();
  const auto prototype = c["family"] == "butter" ? Filter::Prototype::Butterworth : Filter::Prototype::Chebyshev1;
  auto filter = Filter::design(prototype, shape(c["shape"]), c["n"], c["f1"], c["f2"], c["fs"], c["rp"]);
  EXPECT_TRUE(filter.is_stable());
  for (const auto *key : {"zeros", "poles"}) {
    const auto expected = complex_vector(c[key]);
    auto actual = std::string(key) == "zeros" ? filter.get_zeros() : filter.get_poles();
    ASSERT_EQ(actual.size(), expected.size());
    for (auto root : expected) {
      const auto closest = std::min_element(actual.begin(), actual.end(), [&](auto a, auto b) {
        return std::abs(a - root) < std::abs(b - root);
      });
      ASSERT_NE(closest, actual.end());
      ASSERT_LT(std::abs(*closest - root), 4e-12);
      actual.erase(closest);
    }
  }
  EXPECT_LE(std::abs(filter.get_gain() - c["gain"].get<double>()), 1e-12 * std::abs(c["gain"].get<double>()) + 1e-30);
  const auto frequencies =
      (c.contains("frequencies") ? c["frequencies"] : reference()["frequencies"]).get<std::vector<double>>();
  const auto expected = complex_vector(c["response"]);
  for (std::size_t i = 0; i < frequencies.size(); ++i)
    ASSERT_LT(std::abs(filter.response(frequencies[i], c["fs"]) - expected[i]), 3e-10) << "bin " << i;
  std::vector<double> impulse(c["impulse"].size(), 0.0);
  impulse[0] = 1.;
  filter.process(impulse);
  expect_vector(impulse, c["impulse"].get<std::vector<double>>(), 3e-11);
  filter.reset();
  auto input = reference()["input"].get<std::vector<double>>();
  input.resize(c["output"].size());
  filter.process(input);
  expect_vector(input, c["output"].get<std::vector<double>>(), 1e-10);
  auto complex = IirFilter<cdouble>::design(static_cast<IirFilter<cdouble>::Prototype>(prototype), shape(c["shape"]),
                                            c["n"], c["f1"], c["f2"], c["fs"], c["rp"]);
  auto data = complex_vector(reference()["complex_input"]);
  data.resize(c["complex_output"].size());
  complex.process(data);
  expect_vector(data, complex_vector(c["complex_output"]), 2e-10);
}

INSTANTIATE_TEST_SUITE_P(SciPy, IirReference, testing::ValuesIn(reference()["iir"]), case_name);

class AnalogReference : public testing::TestWithParam<Json> {};

TEST_P(AnalogReference, FullTransferFunctionIncludingFiniteZeros) {
  const auto &c = GetParam();
  const auto source =
      Filter::from_roots(complex_vector(c["zeros"]), complex_vector(c["poles"]), c["gain"], Filter::Domain::Analog);
  const auto kind = shape(c["shape"]);
  const auto output = kind == FilterType::Lowpass    ? source.lowpass(1.7)
                      : kind == FilterType::Highpass ? source.highpass(1.7)
                      : kind == FilterType::Bandpass ? source.bandpass(1.7, .8)
                                                     : source.bandstop(1.7, .8);
  const auto expected = complex_vector(c["response"]);
  const auto omega = c["omega"].get<std::vector<double>>();
  for (std::size_t i = 0; i < omega.size(); ++i)
    ASSERT_LT(std::abs(output.evaluate(cdouble(0., omega[i])) - expected[i]), 2e-11) << "bin " << i;
}

INSTANTIATE_TEST_SUITE_P(SciPy, AnalogReference, testing::ValuesIn(reference()["analog"]), case_name);

class RetuneReference : public testing::TestWithParam<Json> {};

TEST_P(RetuneReference, MatchesDirectDigitalDesignWithDifferentSampleRates) {
  const auto &c = GetParam();
  const auto prototype = c["family"] == "butter" ? Filter::Prototype::Butterworth : Filter::Prototype::Chebyshev1;
  auto source = Filter::design(prototype, FilterType::Lowpass, 5, 170., 0., 1000., .8);
  const auto original_sos = source.get_sos();
  source.process(1.0);
  const auto original_state = source.get_state();
  const auto output = source.retune(shape(c["shape"]), 170., 1000., c["f1"], c["f2"], 1.0);
  const auto expected = complex_vector(c["response"]);
  const auto frequencies = c["frequencies"].get<std::vector<double>>();
  for (std::size_t i = 0; i < frequencies.size(); ++i)
    ASSERT_LT(std::abs(output.response(frequencies[i]) - expected[i]), 3e-12) << "bin " << i;
  EXPECT_EQ(source.get_sos(), original_sos);
  EXPECT_EQ(source.get_state(), original_state);
}

INSTANTIATE_TEST_SUITE_P(SciPy, RetuneReference, testing::ValuesIn(reference()["retune"]), case_name);

TEST(IirFilter, ChebyshevParityAndButterworthHalfPower) {
  for (std::size_t n = 1; n <= 12; ++n) {
    const auto cheb = Filter::chebyshev1(n, .8);
    EXPECT_NEAR(std::abs(cheb.evaluate(0.)), n % 2 ? 1.0 : std::pow(10., -.8 / 20.), 2e-14);
    EXPECT_NEAR(std::abs(cheb.evaluate(cdouble(0., 1.))), std::pow(10., -.8 / 20.), 2e-13);
    const auto butter = Filter::butterworth(n);
    EXPECT_TRUE(butter.is_stable());
    EXPECT_NEAR(std::norm(butter.evaluate(cdouble(0., 1.))), .5, 1e-14);
  }
  EXPECT_NEAR(Filter::prewarp(100., 1000.), 2000. * std::tan(.1 * kPiDouble), 1e-12);
}

TEST(IirFilter, Df2tNormalizationDelayAndReset) {
  Filter filter({Filter::Sos{2., 1., 0., 4., -2., 0.}});
  EXPECT_EQ(filter.get_sos()[0], (Filter::Sos{.5, .25, 0., 1., -.5, 0.}));
  EXPECT_DOUBLE_EQ(filter.process(1.), .5);
  EXPECT_DOUBLE_EQ(filter.process(0.), .5);
  EXPECT_DOUBLE_EQ(filter.process(0.), .25);
  EXPECT_DOUBLE_EQ(filter.get_state()[0][0], .125);
  filter.reset();
  EXPECT_DOUBLE_EQ(filter.process(1.), .5);
  Filter delay({Filter::Sos{0., 0., 1., 1., 0., 0.}});
  EXPECT_EQ(delay.get_delay(), 2u);
  EXPECT_DOUBLE_EQ(delay.process(1.), 0.);
  EXPECT_DOUBLE_EQ(delay.process(0.), 0.);
  EXPECT_DOUBLE_EQ(delay.process(0.), 1.);
  EXPECT_LT(std::abs(delay.response(.13) - std::polar(1., -4. * kPiDouble * .13)), 1e-15);
  auto gain = Filter::from_roots({}, {}, -.25);
  EXPECT_DOUBLE_EQ(gain.process(2.), -.5);
  auto zero = Filter::from_roots({}, {{.8, .1}, {.8, -.1}}, 0.);
  EXPECT_DOUBLE_EQ(zero.process(3.), 0.);
}

TEST(IirFilter, ValidationAndAtomicUpdates) {
  Filter filter({Filter::Sos{1., .5, 0., 1., -.5, 0.}});
  filter.process(2.);
  const auto state = filter.get_state();
  const auto sos = filter.get_sos();
  EXPECT_THROW(filter.set_sos({Filter::Sos{1., 0., 0., 0., 1., 0.}}), std::invalid_argument);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(filter.get_sos(), sos);
  EXPECT_THROW(filter.set_sos({}), std::invalid_argument);
  EXPECT_THROW(Filter::from_roots({}, {{.5, .2}}, 1.), std::invalid_argument);
  EXPECT_THROW(Filter::butterworth(0), std::invalid_argument);
  EXPECT_THROW(Filter::chebyshev1(3, 0.), std::invalid_argument);
  EXPECT_THROW((void)Filter::prewarp(.5, 1.), std::invalid_argument);
  EXPECT_THROW((void)Filter::prewarp(.1, -1.), std::invalid_argument);
  auto analog = Filter::butterworth(3);
  EXPECT_THROW(analog.process(1.), std::logic_error);
  EXPECT_THROW((void)filter.lowpass(1.), std::logic_error);
  EXPECT_FALSE(Filter::from_roots({}, {{1.01, 0.}}, 1.).is_stable());
  // Small nonzero a0 is valid when normalization stays finite.
  Filter small({Filter::Sos{1e-100, 0., 0., 1e-100, 0., 0.}});
  EXPECT_DOUBLE_EQ(small.process(1.), 1.);
  Filter large({Filter::Sos{1e200, 5e199, 0., 1., -.5, 0.}});
  for (auto root : large.get_zeros())
    EXPECT_TRUE(std::isfinite(std::abs(root)));
  EXPECT_NEAR(large.process(1e-200), 1., 1e-15);
  EXPECT_NEAR(large.get_zeros()[0].real(), -.5, 1e-15);
}

TEST(IirFilter, ChunkingCopyAndFloatPrecision) {
  auto filter = Filter::design(Filter::Prototype::Butterworth, FilterType::Bandpass, 7, .1, .3);
  auto data = reference()["input"].get<std::vector<double>>();
  auto expected = data;
  auto copy = filter;
  filter.process(expected);
  copy.process(std::span<double>(data).first(17));
  copy.process(std::span<double>(data).subspan(17));
  expect_vector(data, expected, 0.);
  auto single = IirFilter<float>::design(IirFilter<float>::Prototype::Butterworth, FilterType::Bandpass, 7, .1, .3);
  auto csingle = IirFilter<cfloat>::design(IirFilter<cfloat>::Prototype::Butterworth, FilterType::Bandpass, 7, .1, .3);
  const auto source = reference()["input"].get<std::vector<double>>();
  for (std::size_t i = 0; i < source.size(); ++i) {
    EXPECT_NEAR(single.process(static_cast<float>(source[i])), expected[i], 2e-6);
    EXPECT_NEAR(csingle.process(cfloat(source[i], 0.)).real(), expected[i], 2e-6);
  }
}

TEST(IirFilter, ArbitraryRootCountsNegativeGainAndAllpass) {
  for (std::size_t count = 1; count <= 15; ++count) {
    Filter::Roots poles;
    Filter::Roots zeros;
    for (std::size_t i = 0; i < count / 2; ++i) {
      const auto pole = std::polar(.5 + .02 * i, .2 + .12 * i);
      poles.push_back(pole);
      poles.push_back(std::conj(pole));
      if (i % 2 == 0) {
        zeros.emplace_back(-.5 + .04 * i, .2);
        zeros.emplace_back(-.5 + .04 * i, -.2);
      }
    }
    if (count % 2)
      poles.emplace_back(.3);
    zeros.emplace_back(-.2);
    const auto filter = Filter::from_roots(zeros, poles, -.7);
    for (int bin = 0; bin <= 64; ++bin) {
      const auto z = std::polar(1., kPiDouble * bin / 64.);
      const auto q = 1. / z;
      cdouble expected(-.7);
      for (auto r : zeros)
        expected *= 1. - r * q;
      for (auto r : poles)
        expected /= 1. - r * q;
      ASSERT_LT(std::abs(filter.evaluate(z) - expected), 5e-13 * std::max(1.0, std::abs(expected)));
    }
  }
  const cdouble pole(.6, .2);
  const auto allpass = Filter::from_roots({1. / std::conj(pole), 1. / pole}, {pole, std::conj(pole)}, std::norm(pole));
  for (int bin = 0; bin <= 64; ++bin)
    EXPECT_NEAR(std::abs(allpass.response(.5 * bin / 64.)), 1., 1e-14);
}

template <typename T>
class IirParametricTest : public testing::Test {};

using IirSampleTypes = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(IirParametricTest, IirSampleTypes);

TYPED_TEST(IirParametricTest, DigitalJsonRoundTripAndAtomicLoad) {
  using T = TypeParam;
  using F = IirFilter<T>;
  static_assert(std::derived_from<F, ParametricObject<T>>);
  auto filter = F::design(F::Prototype::Chebyshev1, FilterType::Bandpass, 3, .1, .3);
  ParametricObject<T> &object = filter;
  EXPECT_EQ(object.objname(), "iir_filter");
  EXPECT_EQ(object.n_params(), 6u * filter.get_num_sections());
  const json snapshot = json::parse(object.get_hyperparams().dump());
  const F restored(snapshot);
  EXPECT_EQ(restored.get_sos(), filter.get_sos());
  EXPECT_EQ(F::from_json(snapshot).get_hyperparams(), snapshot);
  for (double frequency : {0., .07, .15, .25, .5})
    EXPECT_LT(std::abs(restored.response(frequency) - filter.response(frequency)), 2e-14);

  filter.process(T(1));
  const auto state = filter.get_state();
  auto invalid = snapshot;
  invalid["sos"][0][3] = 0.;
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  invalid = snapshot;
  invalid["n_sections"] = 99;
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  invalid = snapshot;
  invalid["sos_order"] = "a0,a1,a2,b0,b1,b2";
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  invalid = snapshot;
  invalid["sos"][0][0] = "bad";
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(filter.get_hyperparams(), snapshot);

  filter.update_hyperparams(snapshot);
  for (const auto &section : filter.get_state())
    EXPECT_EQ(section, (std::array<T, 2>{T{}, T{}}));
}

TYPED_TEST(IirParametricTest, SosBuffersNormalizeAndFailedBindingRollsBack) {
  using T = TypeParam;
  using F = IirFilter<T>;
  F filter;
  std::vector<T> parameters{T(2), T(1), T(0), T(4), T(-2), T(0)};
  std::vector<T> inference(6, T(9));
  std::vector<T> gradients(6, T(7));
  ParametricObject<T> &object = filter;
  object.set_params(parameters.data(), inference.data(), gradients.data());
  const std::vector<T> normalized{T(.5), T(.25), T(0), T(1), T(-.5), T(0)};
  EXPECT_EQ(parameters, normalized);
  EXPECT_EQ(inference, normalized);
  EXPECT_EQ(gradients, std::vector<T>(6, T(7)));
  EXPECT_EQ(filter.process(T(1)), T(.5));

  const auto snapshot = filter.get_hyperparams();
  const auto state = filter.get_state();
  std::vector<T> invalid = normalized;
  invalid[3] = T(0);
  EXPECT_THROW(object.set_params(invalid.data()), std::invalid_argument);
  EXPECT_EQ(object.parameters(), parameters.data());
  EXPECT_EQ(object.inference_params(), inference.data());
  EXPECT_EQ(object.gradients(), gradients.data());
  EXPECT_EQ(filter.get_hyperparams(), snapshot);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(parameters, normalized);
  EXPECT_EQ(inference, normalized);
  if constexpr (is_complex_v<T>) {
    invalid = normalized;
    invalid[0] = T(.5, .1);
    EXPECT_THROW(object.set_params(invalid.data()), std::invalid_argument);
    EXPECT_EQ(object.parameters(), parameters.data());
  }
  std::vector<float> initial(6, 99.f);
  object.init_params(initial.data());
  EXPECT_EQ(initial, (std::vector<float>{.5f, .25f, 0.f, 1.f, -.5f, 0.f}));

  auto copy = filter;
  EXPECT_EQ(copy.get_state(), state);
  EXPECT_EQ(copy.parameters(), nullptr);
  EXPECT_EQ(copy.inference_params(), nullptr);
  F assigned;
  assigned = filter;
  EXPECT_EQ(assigned.get_state(), state);
  EXPECT_EQ(assigned.parameters(), nullptr);

  filter.set_sos({typename F::Sos{.25, 0., 0., 1., 0., 0.}});
  EXPECT_EQ(parameters[0], T(.25));
  EXPECT_EQ(inference[0], T(.25));
  filter.set_sos({typename F::Sos{1., 0., 0., 1., 0., 0.}, typename F::Sos{1., 0., 0., 1., 0., 0.}});
  EXPECT_EQ(object.n_params(), 12u);
  EXPECT_EQ(object.parameters(), nullptr);
  EXPECT_EQ(object.inference_params(), nullptr);
  EXPECT_EQ(object.gradients(), nullptr);
}

TYPED_TEST(IirParametricTest, AnalogSnapshotAndExplicitDelay) {
  using T = TypeParam;
  using F = IirFilter<T>;
  const auto analog = F::butterworth(5);
  const auto restored = F::from_json(json::parse(analog.get_hyperparams().dump()));
  EXPECT_EQ(restored.get_domain(), F::Domain::Analog);
  EXPECT_EQ(restored.n_params(), 0u);
  EXPECT_EQ(restored.get_zeros(), analog.get_zeros());
  EXPECT_EQ(restored.get_poles(), analog.get_poles());
  EXPECT_EQ(restored.get_gain(), analog.get_gain());
  F mutable_analog = restored;
  ParametricObject<T> &object = mutable_analog;
  float buffer = 0.f;
  EXPECT_THROW(object.init_params(&buffer), std::logic_error);

  const F delay({typename F::Sos{0., 0., 1., 1., 0., 0.}});
  auto loaded_delay = F::from_json(delay.get_hyperparams());
  EXPECT_EQ(loaded_delay.get_delay(), 2u);
  EXPECT_EQ(loaded_delay.process(T(1)), T(0));
  EXPECT_EQ(loaded_delay.process(T(0)), T(0));
  EXPECT_EQ(loaded_delay.process(T(0)), T(1));
}
