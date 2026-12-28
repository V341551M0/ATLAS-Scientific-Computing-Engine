#include "atlas/signal_processing/signal_processing.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::signal_processing {

namespace {

void require_signal(const std::vector<double>& signal, const char* context) {
    if (signal.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "signal must not be empty", context);
    }
    for (double value : signal) {
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "signal samples must be finite", context);
        }
    }
}

void require_spectrum(const Spectrum& spectrum, const char* context) {
    if (spectrum.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "spectrum must not be empty", context);
    }
    for (const Complex& value : spectrum) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "spectrum entries must be finite", context);
        }
    }
}

void require_power_of_two(std::size_t length, const char* context) {
    if (length == 0 || (length & (length - 1)) != 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "FFT length must be a power of two", context);
    }
}

std::size_t next_power_of_two(std::size_t value) {
    std::size_t result = 1;
    while (result < value) {
        result <<= 1;
    }
    return result;
}

Spectrum fft_in_place(Spectrum& values) {
    const std::size_t length = values.size();
    for (std::size_t i = 1, j = 0; i < length; ++i) {
        std::size_t bit = length >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }
    const double pi = std::numbers::pi_v<double>;
    for (std::size_t block = 2; block <= length; block <<= 1) {
        const double angle = -2.0 * pi / static_cast<double>(block);
        const Complex root(std::cos(angle), std::sin(angle));
        for (std::size_t start = 0; start < length; start += block) {
            Complex factor(1.0, 0.0);
            for (std::size_t offset = 0; offset < block / 2; ++offset) {
                const Complex even = values[start + offset];
                const Complex odd = values[start + offset + block / 2] * factor;
                values[start + offset] = even + odd;
                values[start + offset + block / 2] = even - odd;
                factor *= root;
            }
        }
    }
    return values;
}

double sinc(double value) {
    if (value == 0.0) {
        return 1.0;
    }
    const double pi = std::numbers::pi_v<double>;
    return std::sin(pi * value) / (pi * value);
}

}  // namespace

Spectrum dft(const std::vector<double>& signal) {
    require_signal(signal, "dft");
    const std::size_t length = signal.size();
    Spectrum result(length, Complex(0.0, 0.0));
    const double pi = std::numbers::pi_v<double>;
    for (std::size_t k = 0; k < length; ++k) {
        Complex total(0.0, 0.0);
        for (std::size_t n = 0; n < length; ++n) {
            const double angle =
                -2.0 * pi * static_cast<double>(k) * static_cast<double>(n) /
                static_cast<double>(length);
            total += Complex(std::cos(angle), std::sin(angle)) * signal[n];
        }
        result[k] = total;
    }
    return result;
}

std::vector<Complex> idft(const Spectrum& spectrum) {
    require_spectrum(spectrum, "idft");
    const std::size_t length = spectrum.size();
    Spectrum result(length, Complex(0.0, 0.0));
    const double pi = std::numbers::pi_v<double>;
    for (std::size_t n = 0; n < length; ++n) {
        Complex total(0.0, 0.0);
        for (std::size_t k = 0; k < length; ++k) {
            const double angle =
                2.0 * pi * static_cast<double>(k) * static_cast<double>(n) /
                static_cast<double>(length);
            total += Complex(std::cos(angle), std::sin(angle)) * spectrum[k];
        }
        result[n] = total / static_cast<double>(length);
    }
    return result;
}

Spectrum fft(const Spectrum& input) {
    require_spectrum(input, "fft");
    require_power_of_two(input.size(), "fft");
    Spectrum copy = input;
    return fft_in_place(copy);
}

Spectrum fft(const std::vector<double>& input) {
    require_signal(input, "fft");
    require_power_of_two(input.size(), "fft");
    Spectrum values;
    values.reserve(input.size());
    for (double sample : input) {
        values.emplace_back(sample, 0.0);
    }
    return fft_in_place(values);
}

Spectrum ifft(const Spectrum& spectrum) {
    require_spectrum(spectrum, "ifft");
    require_power_of_two(spectrum.size(), "ifft");
    Spectrum values = spectrum;
    for (Complex& value : values) {
        value = std::conj(value);
    }
    fft_in_place(values);
    const double scale = static_cast<double>(values.size());
    for (Complex& value : values) {
        value = std::conj(value) / scale;
    }
    return values;
}

std::vector<double> rfft_frequencies(int length, double sample_rate) {
    require_power_of_two(static_cast<std::size_t>(length), "rfft_frequencies");
    if (!std::isfinite(sample_rate) || !(sample_rate > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sample rate must be finite and positive", "rfft_frequencies");
    }
    const auto bins = static_cast<std::size_t>(length / 2 + 1);
    std::vector<double> frequencies(bins, 0.0);
    const double spacing = sample_rate / static_cast<double>(length);
    for (std::size_t i = 0; i < bins; ++i) {
        frequencies[i] = static_cast<double>(i) * spacing;
    }
    return frequencies;
}

std::vector<double> convolve(const std::vector<double>& first,
                             const std::vector<double>& second) {
    require_signal(first, "convolve");
    require_signal(second, "convolve");
    std::vector<double> result(first.size() + second.size() - 1, 0.0);
    for (std::size_t i = 0; i < first.size(); ++i) {
        for (std::size_t j = 0; j < second.size(); ++j) {
            result[i + j] += first[i] * second[j];
        }
    }
    for (double value : result) {
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "convolution produced a non-finite value", "convolve");
        }
    }
    return result;
}

std::vector<double> fft_convolve(const std::vector<double>& first,
                                 const std::vector<double>& second) {
    require_signal(first, "fft_convolve");
    require_signal(second, "fft_convolve");
    const std::size_t result_length = first.size() + second.size() - 1;
    const std::size_t transform_length = next_power_of_two(result_length);
    Spectrum first_padded(transform_length, Complex(0.0, 0.0));
    Spectrum second_padded(transform_length, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < first.size(); ++i) {
        first_padded[i] = Complex(first[i], 0.0);
    }
    for (std::size_t i = 0; i < second.size(); ++i) {
        second_padded[i] = Complex(second[i], 0.0);
    }
    const Spectrum first_spectrum = fft(first_padded);
    const Spectrum second_spectrum = fft(second_padded);
    Spectrum product(transform_length, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < transform_length; ++i) {
        product[i] = first_spectrum[i] * second_spectrum[i];
    }
    const Spectrum transformed = ifft(product);
    std::vector<double> result(result_length, 0.0);
    for (std::size_t i = 0; i < result_length; ++i) {
        result[i] = transformed[i].real();
        if (!std::isfinite(result[i])) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "FFT convolution produced a non-finite value",
                                   "fft_convolve");
        }
    }
    return result;
}

std::vector<double> moving_average(const std::vector<double>& signal, int window) {
    require_signal(signal, "moving_average");
    if (window <= 0 || static_cast<std::size_t>(window) > signal.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "window must be positive and no larger than the signal",
                               "moving_average");
    }
    const auto width = static_cast<std::size_t>(window);
    std::vector<double> result(signal.size() - width + 1, 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
        sum += signal[i];
    }
    result[0] = sum / static_cast<double>(width);
    for (std::size_t start = 1; start < result.size(); ++start) {
        sum += signal[start + width - 1] - signal[start - 1];
        result[start] = sum / static_cast<double>(width);
    }
    return result;
}

std::vector<double> window_values(int length, WindowType type) {
    if (length <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "window length must be positive", "window_values");
    }
    std::vector<double> window(static_cast<std::size_t>(length), 1.0);
    if (length == 1 || type == WindowType::rectangular) {
        return window;
    }
    const double pi = std::numbers::pi_v<double>;
    const double denominator = static_cast<double>(length - 1);
    for (int i = 0; i < length; ++i) {
        const double normalized = 2.0 * pi * static_cast<double>(i) / denominator;
        const auto index = static_cast<std::size_t>(i);
        switch (type) {
            case WindowType::rectangular:
                window[index] = 1.0;
                break;
            case WindowType::hann:
                window[index] = 0.5 * (1.0 - std::cos(normalized));
                break;
            case WindowType::hamming:
                window[index] = 0.54 - 0.46 * std::cos(normalized);
                break;
            case WindowType::blackman:
                window[index] = 0.42 - 0.5 * std::cos(normalized) +
                                0.08 * std::cos(2.0 * normalized);
                break;
        }
    }
    return window;
}

std::vector<double> apply_window(const std::vector<double>& signal, WindowType type) {
    require_signal(signal, "apply_window");
    const std::vector<double> window = window_values(static_cast<int>(signal.size()), type);
    std::vector<double> result(signal.size(), 0.0);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        result[i] = signal[i] * window[i];
    }
    return result;
}

std::vector<double> fir_low_pass(int taps, double cutoff) {
    if (taps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "number of taps must be positive", "fir_low_pass");
    }
    if (!std::isfinite(cutoff) || !(cutoff > 0.0 && cutoff < 0.5)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "normalized cutoff must lie strictly in (0, 0.5)",
                               "fir_low_pass");
    }
    const double center = 0.5 * static_cast<double>(taps - 1);
    const double pi = std::numbers::pi_v<double>;
    std::vector<double> coefficients(static_cast<std::size_t>(taps), 0.0);
    double total = 0.0;
    for (int i = 0; i < taps; ++i) {
        const double position = static_cast<double>(i) - center;
        double coefficient = 2.0 * cutoff * sinc(2.0 * cutoff * position);
        if (taps > 1) {
            const double window =
                0.54 - 0.46 * std::cos(2.0 * pi * static_cast<double>(i) /
                                       static_cast<double>(taps - 1));
            coefficient *= window;
        }
        coefficients[static_cast<std::size_t>(i)] = coefficient;
        total += coefficient;
    }
    if (total == 0.0 || !std::isfinite(total)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "FIR coefficient sum is numerically invalid", "fir_low_pass");
    }
    for (double& coefficient : coefficients) {
        coefficient /= total;
    }
    return coefficients;
}

}  // namespace atlas::signal_processing
