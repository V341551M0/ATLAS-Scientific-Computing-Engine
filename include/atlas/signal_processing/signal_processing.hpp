#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace atlas::signal_processing {

using Complex = std::complex<double>;
using Spectrum = std::vector<Complex>;

enum class WindowType { rectangular, hann, hamming, blackman };

Spectrum dft(const std::vector<double>& signal);
std::vector<Complex> idft(const Spectrum& spectrum);
Spectrum fft(const Spectrum& input);
Spectrum fft(const std::vector<double>& input);
Spectrum ifft(const Spectrum& spectrum);

std::vector<double> rfft_frequencies(int length, double sample_rate);

std::vector<double> convolve(const std::vector<double>& first,
                             const std::vector<double>& second);
std::vector<double> fft_convolve(const std::vector<double>& first,
                                 const std::vector<double>& second);
std::vector<double> moving_average(const std::vector<double>& signal, int window);

std::vector<double> window_values(int length, WindowType type);
std::vector<double> apply_window(const std::vector<double>& signal, WindowType type);

std::vector<double> fir_low_pass(int taps, double cutoff);

}  // namespace atlas::signal_processing
