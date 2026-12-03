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

class FirReference : public testing::TestWithParam<Json> {};

TEST_P(FirReference, CoefficientsResponseAndConvolution) {
  const auto &c = GetParam();
  const Window window = Window::named(c["window"].get<std::string>(), c["n"], c["window"] == "kaiser" ? 6.0 : -1.0);
  auto filter = FirFilter<double>::design(shape(c["shape"]), c["f1"], c["f2"], window, c["fs"], c["scale"]);
  expect_vector(filter.get_taps(), c["taps"].get<std::vector<double>>(), 2e-13);
  const auto golden_taps = c["taps"].get<std::vector<double>>();
  const auto frequencies = reference()["frequencies"].get<std::vector<double>>();
  for (double frequency : frequencies) {
    cdouble expected{};
    for (std::size_t tap = 0; tap < golden_taps.size(); ++tap) {
      const double phase = -2.0 * kPiDouble * frequency * static_cast<double>(tap);
      expected += golden_taps[tap] * std::polar(1.0, phase);
    }
    ASSERT_LE(std::abs(filter.response(frequency) - expected), 3e-13);
  }
  const auto input = reference()["input"].get<std::vector<double>>();
  auto output = input;
  filter.process(output);
  for (std::size_t sample = 0; sample < input.size(); ++sample) {
    double expected = 0.0;
    for (std::size_t tap = 0; tap < golden_taps.size() && tap <= sample; ++tap)
      expected += golden_taps[tap] * input[sample - tap];
    ASSERT_NEAR(output[sample], expected, 3e-13);
  }
}

INSTANTIATE_TEST_SUITE_P(SciPy, FirReference, testing::ValuesIn(reference()["fir"]), case_name);

TEST(FirFilter, BlockChunkResetCopyAndComplexSamples) {
  FirFilter<cdouble> filter({{1., .5}, {.25, -.1}, {-.2, .3}});
  auto input = complex_vector(reference()["complex_input"]);
  auto block = input;
  auto copy = filter;
  filter.process(block);
  std::vector<cdouble> stream;
  for (auto sample : input)
    stream.push_back(copy.process(sample));
  expect_vector(stream, block, 0.0);
  copy.reset();
  auto chunked = input;
  copy.process(std::span<cdouble>(chunked).first(37));
  copy.process(std::span<cdouble>(chunked).subspan(37));
  expect_vector(chunked, block, 0.0);
  for (std::size_t i = 0; i < input.size(); ++i) {
    cdouble expected{};
    for (std::size_t k = 0; k < filter.get_taps().size() && k <= i; ++k)
      expected += filter.get_taps()[k] * input[i - k];
    EXPECT_LE(std::abs(block[i] - expected), 1e-14);
  }
  const auto state = filter.get_state();
  EXPECT_EQ(state[0], input.back());
  EXPECT_EQ(state[1], input[input.size() - 2]);
}

TEST(FirFilter, ValidationAndFailedUpdatePreserveState) {
  EXPECT_THROW(FirFilter<double>({}), std::invalid_argument);
  FirFilter<double> filter({1., 2., 3.});
  filter.process(2.0);
  const auto state = filter.get_state();
  EXPECT_THROW(filter.set_taps({1., std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(filter.get_taps(), (std::vector<double>{1., 2., 3.}));
  for (auto type : {FilterType::Highpass, FilterType::Bandstop})
    EXPECT_THROW(FirFilter<double>::design(type, 32, .1, .2), std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::design(FilterType::Lowpass, 0, .1), std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::design(FilterType::Lowpass, 17, .5), std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::design(FilterType::Bandpass, 17, .3, .2), std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::design(FilterType::Lowpass, .1, 0., Window(std::vector<double>{0., 0., 0.})),
               std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::design(FilterType::Lowpass, .1, 0., Window(std::vector<double>{1., 2., 3.})),
               std::invalid_argument);
}

TEST(FirFilter, TypeTwoNyquistZeroAndTypeOneDelay) {
  const auto even = FirFilter<double>::design(FilterType::Lowpass, 32, .2);
  EXPECT_LT(std::abs(even.response(.5)), 1e-14);
  const auto odd = FirFilter<double>::design(FilterType::Highpass, 63, .2);
  // A delay of 31 samples has phase -31*pi at Nyquist, hence H(pi)=-1.
  EXPECT_NEAR(odd.response(.5).real(), -1., 1e-13);
  for (double f : {.25, .3, .4}) {
    const auto zero_phase = odd.response(f) * std::polar(1., 2. * kPiDouble * f * 31.);
    EXPECT_NEAR(zero_phase.imag(), 0., 2e-14);
  }
}

TEST(FirFilter, FloatAndComplexFloatInstantiation) {
  auto real = FirFilter<float>::design(FilterType::Lowpass, 31, .2);
  auto complex = FirFilter<cfloat>::design(FilterType::Lowpass, 31, .2);
  EXPECT_NEAR(real.process(1.f), complex.process(cfloat(1.f)).real(), 1e-7);
}

// Exercise the actual Object/ParametricObject interfaces for every sample type.
template <typename T>
class FirParametricTest : public testing::Test {};

using FirSampleTypes = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(FirParametricTest, FirSampleTypes);

TYPED_TEST(FirParametricTest, JsonRoundTripAndAtomicLoad) {
  using T = TypeParam;
  using Filter = FirFilter<T>;
  static_assert(std::derived_from<Filter, ParametricObject<T>>);
  std::vector<T> taps{T(.5), T(-.25), T(.125)};
  if constexpr (is_complex_v<T>)
    taps[1] = T(-.25, .125);
  Filter filter(taps);
  ParametricObject<T> &object = filter;
  EXPECT_EQ(object.objname(), "fir_filter");
  EXPECT_EQ(object.n_params(), taps.size());
  const json snapshot = json::parse(object.get_hyperparams().dump());
  const Filter loaded(snapshot);
  const auto from_factory = Filter::from_json(snapshot);
  EXPECT_EQ(loaded.get_taps(), taps);
  EXPECT_EQ(from_factory.get_hyperparams(), snapshot);

  filter.process(T(1));
  const auto state = filter.get_state();
  json invalid = snapshot;
  invalid["n_taps"] = 7;
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  invalid = snapshot;
  invalid["taps"][0] = "bad";
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  invalid["taps"][0] = nullptr;
  EXPECT_THROW(filter.update_hyperparams(invalid), std::invalid_argument);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(filter.get_hyperparams(), snapshot);

  filter.update_hyperparams(snapshot);
  EXPECT_EQ(filter.get_state(), std::vector<T>(taps.size(), T{}));
}

TYPED_TEST(FirParametricTest, BuffersRollbackResizeAndCopy) {
  using T = TypeParam;
  FirFilter<T> filter(std::vector<T>{T(1), T(0), T(0)});
  std::vector<T> parameters{T(.5), T(.25), T(-.125)};
  std::vector<T> inference(3, T(9));
  std::vector<T> gradients(3, T(7));
  ParametricObject<T> &object = filter;
  object.set_params(parameters.data(), inference.data(), gradients.data());
  EXPECT_EQ(filter.get_taps(), parameters);
  EXPECT_EQ(inference, parameters);
  EXPECT_EQ(object.parameters(), parameters.data());
  EXPECT_EQ(object.inference_params(), inference.data());
  EXPECT_EQ(object.gradients(), gradients.data());
  EXPECT_EQ(gradients, std::vector<T>(3, T(7)));
  filter.process(T(1));

  const auto before = filter.get_hyperparams();
  const auto state = filter.get_state();
  const auto old_parameters = parameters;
  std::vector<T> invalid(3, T(0));
  invalid[1] = T(std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROW(object.set_params(invalid.data()), std::invalid_argument);
  EXPECT_EQ(object.parameters(), parameters.data());
  EXPECT_EQ(object.inference_params(), inference.data());
  EXPECT_EQ(object.gradients(), gradients.data());
  EXPECT_EQ(filter.get_hyperparams(), before);
  EXPECT_EQ(filter.get_state(), state);
  EXPECT_EQ(parameters, old_parameters);
  EXPECT_EQ(inference, old_parameters);

  auto copy = filter;
  EXPECT_EQ(copy.get_state(), state);
  EXPECT_EQ(copy.parameters(), nullptr);
  EXPECT_EQ(copy.inference_params(), nullptr);
  copy.update_hyperparams({{"taps", {1., 0., 0.}}});
  EXPECT_EQ(parameters, old_parameters);
  FirFilter<T> assigned(std::vector<T>{T(2)});
  assigned = filter;
  EXPECT_EQ(assigned.get_state(), state);
  EXPECT_EQ(assigned.parameters(), nullptr);

  filter.update_hyperparams({{"taps", {.25, .5, .75}}});
  EXPECT_EQ(parameters, (std::vector<T>{T(.25), T(.5), T(.75)}));
  EXPECT_EQ(inference, parameters);
  filter.update_hyperparams({{"taps", {1., 0., 0., 0.}}});
  EXPECT_EQ(object.n_params(), 4u);
  EXPECT_EQ(object.parameters(), nullptr);
  EXPECT_EQ(object.inference_params(), nullptr);
  EXPECT_EQ(object.gradients(), nullptr);
}

TYPED_TEST(FirParametricTest, FloatInitializationAndExplicitUnbind) {
  using T = TypeParam;
  FirFilter<T> filter(std::vector<T>{T(.5), T(-.25), T(.125)});
  ParametricObject<T> &object = filter;
  std::vector<float> initial(object.n_params(), 99.f);
  object.init_params(initial.data());
  EXPECT_EQ(initial, (std::vector<float>{.5f, -.25f, .125f}));
  EXPECT_THROW(object.init_params(nullptr), std::invalid_argument);
  std::vector<T> parameters{T(.25), T(.5), T(.75)};
  object.set_params(parameters.data());
  object.set_params(nullptr);
  EXPECT_EQ(object.parameters(), nullptr);
  EXPECT_EQ(filter.get_taps(), parameters);
  if constexpr (is_complex_v<T>) {
    filter.set_taps({T(.5), T(.25, .125), T(.125)});
    std::fill(initial.begin(), initial.end(), 99.f);
    EXPECT_THROW(object.init_params(initial.data()), std::invalid_argument);
    EXPECT_EQ(initial, std::vector<float>(3, 99.f));
  }
}

TEST(FirFilter, RejectsNonRealJsonForRealSamples) {
  const json non_real = {{"taps", json::array({json::array({1., .5})})}};
  EXPECT_THROW(FirFilter<double>::from_json(non_real), std::invalid_argument);
  EXPECT_THROW(FirFilter<double>::from_json({{"otype", "iir_filter"}, {"taps", {1.}}}), std::invalid_argument);
}
