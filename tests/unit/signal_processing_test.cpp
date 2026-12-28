#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/signal_processing/signal_processing.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::signal_processing::Complex;
using atlas::signal_processing::Spectrum;

constexpr double pi = 3.141592653589793238462643383279502884;

TEST(SignalProcessing, DftAndInverseRecoverSignal) {
    const std::vector<double> impulse{1.0, 0.0, 0.0, 0.0};
    const Spectrum transformed = atlas::signal_processing::dft(impulse);
    ASSERT_EQ(transformed.size(), 4U);
    for (const Complex& value : transformed) {
        EXPECT_NEAR(value.real(), 1.0, 1e-12);
        EXPECT_NEAR(value.imag(), 0.0, 1e-12);
    }
    const auto recovered = atlas::signal_processing::idft(transformed);
    ASSERT_EQ(recovered.size(), 4U);
    for (std::size_t i = 0; i < impulse.size(); ++i) {
        EXPECT_NEAR(recovered[i].real(), impulse[i], 1e-12);
        EXPECT_NEAR(recovered[i].imag(), 0.0, 1e-12);
    }

    const std::vector<double> ramp{1.0, 2.0, 3.0, 4.0};
    const Spectrum ramp_spectrum = atlas::signal_processing::dft(ramp);
    const auto ramp_recovered = atlas::signal_processing::idft(ramp_spectrum);
    for (std::size_t i = 0; i < ramp.size(); ++i) {
        EXPECT_NEAR(ramp_recovered[i].real(), ramp[i], 1e-11);
    }
}

TEST(SignalProcessing, FftMatchesDftAndHandlesSinusoid) {
    std::vector<double> signal(8, 0.0);
    for (std::size_t n = 0; n < signal.size(); ++n) {
        signal[n] = std::sin(2.0 * pi * static_cast<double>(n) / 8.0) +
                    0.5 * std::cos(2.0 * pi * 2.0 * static_cast<double>(n) / 8.0);
    }
    const Spectrum via_dft = atlas::signal_processing::dft(signal);
    const Spectrum via_fft = atlas::signal_processing::fft(signal);
    ASSERT_EQ(via_dft.size(), via_fft.size());
    for (std::size_t i = 0; i < via_dft.size(); ++i) {
        EXPECT_NEAR(via_dft[i].real(), via_fft[i].real(), 1e-11);
        EXPECT_NEAR(via_dft[i].imag(), via_fft[i].imag(), 1e-11);
    }
    EXPECT_NEAR(std::abs(via_fft[1]), 4.0, 1e-10);
    EXPECT_NEAR(std::abs(via_fft[7]), 4.0, 1e-10);
    EXPECT_NEAR(std::abs(via_fft[2]), 2.0, 1e-10);
    EXPECT_NEAR(std::abs(via_fft[6]), 2.0, 1e-10);

    const auto recovered = atlas::signal_processing::ifft(via_fft);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        EXPECT_NEAR(recovered[i].real(), signal[i], 1e-11);
        EXPECT_NEAR(recovered[i].imag(), 0.0, 1e-11);
    }

    const Spectrum constant = atlas::signal_processing::fft(
        std::vector<double>{1.0, 1.0, 1.0, 1.0});
    EXPECT_NEAR(constant[0].real(), 4.0, 1e-12);
    for (std::size_t i = 1; i < constant.size(); ++i) {
        EXPECT_NEAR(std::abs(constant[i]), 0.0, 1e-12);
    }

    const auto frequencies = atlas::signal_processing::rfft_frequencies(8, 16.0);
    ASSERT_EQ(frequencies.size(), 5U);
    EXPECT_DOUBLE_EQ(frequencies[0], 0.0);
    EXPECT_DOUBLE_EQ(frequencies[1], 2.0);
    EXPECT_DOUBLE_EQ(frequencies[2], 4.0);
    EXPECT_DOUBLE_EQ(frequencies[3], 6.0);
    EXPECT_DOUBLE_EQ(frequencies[4], 8.0);
}

TEST(SignalProcessing, ConvolutionMatchesDirectAndFftImplementations) {
    const std::vector<double> first{1.0, 2.0, 3.0};
    const std::vector<double> second{4.0, 5.0};
    const std::vector<double> expected{4.0, 13.0, 22.0, 15.0};
    const auto direct = atlas::signal_processing::convolve(first, second);
    const auto via_fft = atlas::signal_processing::fft_convolve(first, second);
    ASSERT_EQ(direct.size(), expected.size());
    ASSERT_EQ(via_fft.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(direct[i], expected[i], 1e-12);
        EXPECT_NEAR(via_fft[i], expected[i], 1e-10);
    }

    const std::vector<double> long_first(17, 1.0);
    const std::vector<double> long_second(9, 0.5);
    const auto long_direct = atlas::signal_processing::convolve(long_first, long_second);
    const auto long_fft = atlas::signal_processing::fft_convolve(long_first, long_second);
    ASSERT_EQ(long_direct.size(), long_fft.size());
    for (std::size_t i = 0; i < long_direct.size(); ++i) {
        EXPECT_NEAR(long_direct[i], long_fft[i], 1e-9);
    }
}

TEST(SignalProcessing, WindowsAndFirDesignHaveExpectedProperties) {
    const auto hann = atlas::signal_processing::window_values(
        5, atlas::signal_processing::WindowType::hann);
    ASSERT_EQ(hann.size(), 5U);
    EXPECT_NEAR(hann[0], 0.0, 1e-12);
    EXPECT_NEAR(hann[1], 0.5, 1e-12);
    EXPECT_NEAR(hann[2], 1.0, 1e-12);
    EXPECT_NEAR(hann[3], 0.5, 1e-12);
    EXPECT_NEAR(hann[4], 0.0, 1e-12);

    const auto hamming = atlas::signal_processing::window_values(
        5, atlas::signal_processing::WindowType::hamming);
    EXPECT_NEAR(hamming[0], 0.08, 1e-12);
    EXPECT_NEAR(hamming[2], 1.0, 1e-12);
    const auto blackman = atlas::signal_processing::window_values(
        5, atlas::signal_processing::WindowType::blackman);
    EXPECT_NEAR(blackman[0], 0.0, 1e-12);
    EXPECT_NEAR(blackman[2], 1.0, 1e-12);
    const auto single = atlas::signal_processing::window_values(
        1, atlas::signal_processing::WindowType::hann);
    ASSERT_EQ(single.size(), 1U);
    EXPECT_DOUBLE_EQ(single[0], 1.0);

    const std::vector<double> signal{1.0, 2.0, 3.0, 4.0, 5.0};
    const auto windowed = atlas::signal_processing::apply_window(
        signal, atlas::signal_processing::WindowType::hann);
    ASSERT_EQ(windowed.size(), signal.size());
    EXPECT_NEAR(windowed[0], 0.0, 1e-12);
    EXPECT_NEAR(windowed[2], 3.0, 1e-12);
    EXPECT_NEAR(windowed[4], 0.0, 1e-12);

    const auto coefficients = atlas::signal_processing::fir_low_pass(7, 0.25);
    ASSERT_EQ(coefficients.size(), 7U);
    double total = 0.0;
    for (double coefficient : coefficients) {
        total += coefficient;
    }
    EXPECT_NEAR(total, 1.0, 1e-12);
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        EXPECT_NEAR(coefficients[i], coefficients[coefficients.size() - 1 - i], 1e-12);
    }
    EXPECT_GT(coefficients[3], coefficients[0]);
}

TEST(SignalProcessing, MovingAverageAndValidation) {
    const std::vector<double> signal{1.0, 2.0, 3.0, 4.0, 5.0};
    const auto averaged = atlas::signal_processing::moving_average(signal, 3);
    ASSERT_EQ(averaged.size(), 3U);
    EXPECT_DOUBLE_EQ(averaged[0], 2.0);
    EXPECT_DOUBLE_EQ(averaged[1], 3.0);
    EXPECT_DOUBLE_EQ(averaged[2], 4.0);
    EXPECT_EQ(atlas::signal_processing::moving_average(signal, 1).size(), 5U);

    EXPECT_THROW(atlas::signal_processing::dft({}), AtlasError);
    EXPECT_THROW(
        atlas::signal_processing::dft({1.0, std::numeric_limits<double>::quiet_NaN()}),
        AtlasError);
    EXPECT_THROW(atlas::signal_processing::idft({}), AtlasError);
    EXPECT_THROW(atlas::signal_processing::fft(std::vector<double>{1.0, 2.0, 3.0}),
                 AtlasError);
    EXPECT_THROW(atlas::signal_processing::fft(std::vector<double>{}), AtlasError);
    EXPECT_THROW(atlas::signal_processing::ifft(
                     Spectrum{Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(3.0, 0.0)}),
                 AtlasError);
    EXPECT_THROW(atlas::signal_processing::convolve({}, {1.0}), AtlasError);
    EXPECT_THROW(atlas::signal_processing::fft_convolve({1.0}, {}), AtlasError);
    EXPECT_THROW(atlas::signal_processing::moving_average(signal, 0), AtlasError);
    EXPECT_THROW(atlas::signal_processing::moving_average(signal, 6), AtlasError);
    EXPECT_THROW(atlas::signal_processing::window_values(0,
                                                         atlas::signal_processing::WindowType::hann),
                 AtlasError);
    EXPECT_THROW(atlas::signal_processing::apply_window({}, atlas::signal_processing::WindowType::hann),
                 AtlasError);
    EXPECT_THROW(atlas::signal_processing::fir_low_pass(0, 0.25), AtlasError);
    EXPECT_THROW(atlas::signal_processing::fir_low_pass(5, 0.0), AtlasError);
    EXPECT_THROW(atlas::signal_processing::fir_low_pass(5, 0.5), AtlasError);
    EXPECT_THROW(atlas::signal_processing::rfft_frequencies(6, 8.0), AtlasError);
    EXPECT_THROW(atlas::signal_processing::rfft_frequencies(8, 0.0), AtlasError);
}

}  // namespace
