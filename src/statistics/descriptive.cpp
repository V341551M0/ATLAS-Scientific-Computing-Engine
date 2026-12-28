#include "atlas/statistics/descriptive.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "atlas/core/error.hpp"

namespace atlas::statistics {

namespace {

std::vector<double> validated_sorted(const linear_algebra::Vector& data, const char* context) {
    if (data.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data must not be empty", context);
    }
    std::vector<double> values = data.storage();
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "data values must be finite", context);
        }
    }
    std::sort(values.begin(), values.end());
    return values;
}

void require_nonempty(const linear_algebra::Vector& data, const char* context) {
    if (data.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data must not be empty", context);
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(data[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "data values must be finite", context);
        }
    }
}

void require_paired_data(const linear_algebra::Vector& x, const linear_algebra::Vector& y,
                         const char* context) {
    if (x.empty() || y.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data vectors must not be empty", context);
    }
    if (x.size() != y.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data vectors must have equal size", context);
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "data values must be finite", context);
        }
    }
}

std::vector<double> average_ranks(const linear_algebra::Vector& data) {
    std::vector<std::size_t> order(data.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(),
              [&](std::size_t lhs, std::size_t rhs) { return data[lhs] < data[rhs]; });
    std::vector<double> ranks(data.size(), 0.0);
    std::size_t start = 0;
    while (start < order.size()) {
        std::size_t end = start + 1;
        while (end < order.size() && data[order[end]] == data[order[start]]) {
            ++end;
        }
        const double average = 0.5 * (static_cast<double>(start + 1) + static_cast<double>(end));
        for (std::size_t position = start; position < end; ++position) {
            ranks[order[position]] = average;
        }
        start = end;
    }
    return ranks;
}

}  // namespace

double mean(const linear_algebra::Vector& data) {
    require_nonempty(data, "mean");
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        total += data[i];
    }
    return total / static_cast<double>(data.size());
}

double weighted_mean(const linear_algebra::Vector& data, const linear_algebra::Vector& weights) {
    if (data.empty() || weights.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data and weights must not be empty", "weighted_mean");
    }
    if (data.size() != weights.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data and weights must have equal size", "weighted_mean");
    }
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(data[i]) || !std::isfinite(weights[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "data and weights must be finite", "weighted_mean");
        }
        if (weights[i] < 0.0) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "weights must be non-negative", "weighted_mean");
        }
        numerator += data[i] * weights[i];
        denominator += weights[i];
    }
    if (!(denominator > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sum of weights must be positive", "weighted_mean");
    }
    return numerator / denominator;
}

double median(const linear_algebra::Vector& data) {
    const std::vector<double> sorted = validated_sorted(data, "median");
    const std::size_t count = sorted.size();
    if (count % 2 == 1) {
        return sorted[count / 2];
    }
    return 0.5 * (sorted[count / 2 - 1] + sorted[count / 2]);
}

std::vector<double> modes(const linear_algebra::Vector& data) {
    const std::vector<double> sorted = validated_sorted(data, "modes");
    std::map<double, std::size_t> frequencies;
    for (double value : sorted) {
        ++frequencies[value];
    }
    std::size_t highest = 0;
    for (const auto& entry : frequencies) {
        highest = std::max(highest, entry.second);
    }
    std::vector<double> result;
    for (const auto& entry : frequencies) {
        if (entry.second == highest) {
            result.push_back(entry.first);
        }
    }
    return result;
}

double minimum(const linear_algebra::Vector& data) {
    return validated_sorted(data, "minimum").front();
}

double maximum(const linear_algebra::Vector& data) {
    return validated_sorted(data, "maximum").back();
}

double range(const linear_algebra::Vector& data) {
    const std::vector<double> sorted = validated_sorted(data, "range");
    return sorted.back() - sorted.front();
}

double quantile(const linear_algebra::Vector& data, double probability) {
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "quantile probability must lie in [0, 1]", "quantile");
    }
    const std::vector<double> sorted = validated_sorted(data, "quantile");
    if (sorted.size() == 1) {
        return sorted[0];
    }
    const double position = probability * static_cast<double>(sorted.size() - 1);
    const auto lower_index = static_cast<std::size_t>(std::floor(position));
    const auto upper_index = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower_index);
    return sorted[lower_index] +
           fraction * (sorted[upper_index] - sorted[lower_index]);
}

std::pair<double, double> quartiles(const linear_algebra::Vector& data) {
    return {quantile(data, 0.25), quantile(data, 0.75)};
}

double interquartile_range(const linear_algebra::Vector& data) {
    const auto [first, third] = quartiles(data);
    return third - first;
}

double population_variance(const linear_algebra::Vector& data) {
    require_nonempty(data, "population_variance");
    const double average = mean(data);
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double deviation = data[i] - average;
        total += deviation * deviation;
    }
    return total / static_cast<double>(data.size());
}

double sample_variance(const linear_algebra::Vector& data) {
    require_nonempty(data, "sample_variance");
    if (data.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sample variance requires at least two observations",
                               "sample_variance");
    }
    const double average = mean(data);
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double deviation = data[i] - average;
        total += deviation * deviation;
    }
    return total / static_cast<double>(data.size() - 1);
}

double population_standard_deviation(const linear_algebra::Vector& data) {
    return std::sqrt(population_variance(data));
}

double sample_standard_deviation(const linear_algebra::Vector& data) {
    return std::sqrt(sample_variance(data));
}

double mean_absolute_deviation(const linear_algebra::Vector& data) {
    require_nonempty(data, "mean_absolute_deviation");
    const double average = mean(data);
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        total += std::abs(data[i] - average);
    }
    return total / static_cast<double>(data.size());
}

double root_mean_square(const linear_algebra::Vector& data) {
    require_nonempty(data, "root_mean_square");
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        total += data[i] * data[i];
    }
    return std::sqrt(total / static_cast<double>(data.size()));
}

double skewness(const linear_algebra::Vector& data) {
    require_nonempty(data, "skewness");
    const double average = mean(data);
    double second = 0.0;
    double third = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double deviation = data[i] - average;
        second += deviation * deviation;
        third += deviation * deviation * deviation;
    }
    second /= static_cast<double>(data.size());
    third /= static_cast<double>(data.size());
    if (second == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "skewness is undefined for constant data", "skewness");
    }
    return third / std::pow(second, 1.5);
}

double excess_kurtosis(const linear_algebra::Vector& data) {
    require_nonempty(data, "excess_kurtosis");
    const double average = mean(data);
    double second = 0.0;
    double fourth = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double deviation = data[i] - average;
        const double squared = deviation * deviation;
        second += squared;
        fourth += squared * squared;
    }
    second /= static_cast<double>(data.size());
    fourth /= static_cast<double>(data.size());
    if (second == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "kurtosis is undefined for constant data", "excess_kurtosis");
    }
    return fourth / (second * second) - 3.0;
}

linear_algebra::Vector z_scores(const linear_algebra::Vector& data, bool sample) {
    require_nonempty(data, "z_scores");
    const double average = mean(data);
    const double deviation = sample ? sample_standard_deviation(data)
                                    : population_standard_deviation(data);
    if (deviation == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "z-scores are undefined for constant data", "z_scores");
    }
    linear_algebra::Vector result(data.size(), 0.0);
    for (std::size_t i = 0; i < data.size(); ++i) {
        result[i] = (data[i] - average) / deviation;
    }
    return result;
}

double population_covariance(const linear_algebra::Vector& x, const linear_algebra::Vector& y) {
    require_paired_data(x, y, "population_covariance");
    const double mean_x = mean(x);
    const double mean_y = mean(y);
    double total = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        total += (x[i] - mean_x) * (y[i] - mean_y);
    }
    return total / static_cast<double>(x.size());
}

double sample_covariance(const linear_algebra::Vector& x, const linear_algebra::Vector& y) {
    require_paired_data(x, y, "sample_covariance");
    if (x.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sample covariance requires at least two observations",
                               "sample_covariance");
    }
    const double mean_x = mean(x);
    const double mean_y = mean(y);
    double total = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        total += (x[i] - mean_x) * (y[i] - mean_y);
    }
    return total / static_cast<double>(x.size() - 1);
}

double pearson_correlation(const linear_algebra::Vector& x, const linear_algebra::Vector& y) {
    require_paired_data(x, y, "pearson_correlation");
    if (x.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "correlation requires at least two observations",
                               "pearson_correlation");
    }
    const double covariance = sample_covariance(x, y);
    const double denominator = sample_standard_deviation(x) * sample_standard_deviation(y);
    if (!(denominator > 0.0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "correlation is undefined when either series is constant",
                               "pearson_correlation");
    }
    return std::clamp(covariance / denominator, -1.0, 1.0);
}

double spearman_correlation(const linear_algebra::Vector& x, const linear_algebra::Vector& y) {
    require_paired_data(x, y, "spearman_correlation");
    if (x.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "correlation requires at least two observations",
                               "spearman_correlation");
    }
    const std::vector<double> rank_x = average_ranks(x);
    const std::vector<double> rank_y = average_ranks(y);
    return pearson_correlation(linear_algebra::Vector(rank_x), linear_algebra::Vector(rank_y));
}

DescriptiveSummary summarize(const linear_algebra::Vector& data) {
    const std::vector<double> sorted = validated_sorted(data, "summarize");
    const double q1 = quantile(data, 0.25);
    const double q3 = quantile(data, 0.75);
    DescriptiveSummary summary;
    summary.count = data.size();
    summary.mean = mean(data);
    summary.median = median(data);
    summary.minimum = sorted.front();
    summary.maximum = sorted.back();
    summary.range = summary.maximum - summary.minimum;
    if (data.size() >= 2) {
        summary.sample_variance = sample_variance(data);
        summary.sample_standard_deviation = std::sqrt(summary.sample_variance);
    }
    summary.q1 = q1;
    summary.q3 = q3;
    summary.iqr = q3 - q1;
    if (data.size() >= 2 && summary.sample_variance > 0.0) {
        summary.skewness = skewness(data);
        summary.excess_kurtosis = excess_kurtosis(data);
    }
    return summary;
}

}  // namespace atlas::statistics
